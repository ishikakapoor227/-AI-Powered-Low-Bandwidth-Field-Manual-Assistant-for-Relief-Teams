"""Hard limits enforced in CODE (not only in the prompt).

  * at most 8 steps
  * at most 100 words (counted conservatively: numbering and citation ids included)
  * every step cites a chunk that was actually retrieved, and is grounded in that chunk
  * numbers in a step must appear in the cited chunk
  * warnings-first mode: no start-up steps
  * spoken text at most 65 words (audio duration is measured later, in pipeline.py)
"""
import re

from . import config, safety
from .textutil import content_tokens, count_words

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def render_steps(steps):
    return "\n".join("%d. %s [%s]" % (i, s["text"], s["cite"]) for i, s in enumerate(steps, 1))


def answer_words(steps):
    return count_words(render_steps(steps))


def grounding(step_text, chunk_text):
    tokens = set(content_tokens(step_text))
    if not tokens:
        return 1.0
    return len(tokens & set(content_tokens(chunk_text))) / len(tokens)


def numbers_supported(step_text, chunk_text):
    return set(_NUM_RE.findall(step_text)) <= set(_NUM_RE.findall(chunk_text))


def validate_steps(steps, allowed, mode):
    """steps: list of {"text", "cite"}; allowed: {chunk_id: chunk_text} of the retrieved set.
    Returns (clean_steps, violations). clean_steps always respects every hard limit."""
    violations, clean = [], []
    if len(steps) > config.MAX_STEPS:
        violations.append("too_many_steps")
    for s in steps:
        text, cite = s.get("text", "").strip(), s.get("cite", "").strip()
        if not text:
            violations.append("empty_step")
        elif cite not in allowed:
            violations.append("bad_citation")
        elif grounding(text, allowed[cite]) < config.GROUND_MIN:
            violations.append("ungrounded")
        elif not numbers_supported(text, allowed[cite]):
            violations.append("unsupported_number")
        elif mode == "warnings_first" and safety.violates_warnings_first(text):
            violations.append("start_in_warnings_mode")
        else:
            clean.append({"text": text, "cite": cite})
    clean = clean[:config.MAX_STEPS]
    if answer_words(clean) > config.MAX_WORDS:
        violations.append("too_many_words")
        while clean and answer_words(clean) > config.MAX_WORDS:
            clean.pop()
    return clean, violations


def fix_note_for(violations):
    notes = {
        "too_many_steps": "Use at most %d steps." % config.MAX_STEPS,
        "too_many_words": "Be shorter: under %d words in total." % config.TARGET_WORDS,
        "bad_citation": "Cite only chunk_ids that appear in CONTEXT.",
        "ungrounded": "Use only words and facts found in the cited chunk.",
        "unsupported_number": "Use only numbers that appear in the cited chunk.",
        "start_in_warnings_mode": "Do not include any start-up or operating step.",
        "empty_step": "Every step needs text.",
    }
    return " ".join(sorted({notes[v] for v in violations if v in notes}))


def valid_clarify(question):
    """One short question only. Returns the cleaned question or '' if unusable."""
    q = " ".join((question or "").split())
    if "?" in q:
        q = q[: q.index("?") + 1]
    if not q.endswith("?") or count_words(q) > 25:
        return ""
    return q


def choose_spoken(spoken, steps):
    """Spoken audio text. Uses the model's short version only if it adds nothing beyond the steps;
    otherwise reads the validated steps themselves. Always at most SPOKEN_MAX_WORDS words."""
    step_text = " ".join(s["text"] for s in steps)
    step_tokens = set(content_tokens(step_text))
    ok = False
    if spoken:
        tokens = set(content_tokens(spoken))
        ok = (bool(tokens) and len(tokens & step_tokens) / len(tokens) >= 0.8
              and set(_NUM_RE.findall(spoken)) <= set(_NUM_RE.findall(step_text))
              and count_words(spoken) <= config.SPOKEN_MAX_WORDS)
    if ok:
        return spoken
    return shorten_words(". ".join(s["text"].rstrip(".") for s in steps) + ".", config.SPOKEN_MAX_WORDS)


def shorten_words(text, max_words):
    """Cuts at a sentence boundary when possible, never above max_words."""
    if count_words(text) <= max_words:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in sentences:
        if count_words(" ".join(out + [s])) > max_words:
            break
        out.append(s)
    if out:
        return " ".join(out)
    return " ".join(text.split()[:max_words])
