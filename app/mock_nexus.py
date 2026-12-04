"""OFFLINE MOCK of the Nexus client. For automated tests and demos without an API key only.

It is NOT a language model. It builds answers by copying sentences from the retrieved chunks, hashes
words into fake embeddings, and returns text only for specially marked test inputs.
It is switched on only with NEXUS_MOCK=1, and every report says "MOCK" when it is active.
Numbers measured in mock mode must never be reported as results.
"""
import json
import math
import re
import zlib

from . import audio_utils

DIM = 512
_STOP = set("a an the and or of to in on at for with is are be it this that as by from your you do not how what "
            "where when which can i me my we our if then than into its their there here has have was were".split())


def _tokens(text):
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("s"):
            t = t[:-1]
        out.append(t)
    return out


def hash_embedding(text):
    vec = [0.0] * DIM
    toks = _tokens(text)
    for t in toks:
        vec[zlib.crc32(t.encode()) % DIM] += 1.0
    for a, b in zip(toks, toks[1:]):
        vec[zlib.crc32((a + " " + b).encode()) % DIM] += 0.5
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class MockNexus:
    mock = True

    def __init__(self):
        self.tts_seconds_override = None      # tests can force a long audio duration
        self.models = {"llm": "mock-llm", "vision": "mock-vision", "embed": "mock-embed",
                       "stt": "mock-stt", "tts": "mock-tts"}

    # ------------------------------------------------------------ embeddings
    def embed(self, texts, model=None):
        return [hash_embedding(t) for t in texts]

    # ------------------------------------------------------------ chat
    def chat(self, messages, model=None, max_tokens=350, temperature=0.0, json_mode=False):
        prompt = "\n".join(m["content"] for m in messages if isinstance(m["content"], str))
        if "### TRANSLATE" in prompt:
            text = prompt.split("### TEXT", 1)[-1].strip()
            out = "(mock hindi) " + text
        else:
            out = self._generate(prompt)
        usage = {"tokens_in": max(1, len(prompt) // 4), "tokens_out": max(1, len(out) // 4), "estimated": True}
        return out, usage

    def _generate(self, prompt):
        mode = "warnings_first" if re.search(r"### MODE\s+warnings_first", prompt) else "normal"
        context = prompt.split("### CONTEXT", 1)[-1].split("### QUESTION", 1)[0]
        chunks = re.findall(r"^\[([^\]]+)\] \(([^)]*)\) (.+)$", context, re.M)
        if mode == "warnings_first":
            chunks = [c for c in chunks if "warning" in c[1]]
        steps, words = [], 0
        for cid, _kind, text in chunks[:4]:
            sentence = re.split(r"(?<=[.!?])\s+", text.strip())[0]
            w = len(sentence.split())
            if words + w + 2 > 70:
                break
            steps.append({"text": sentence, "cite": cid})
            words += w + 2
        if not steps:
            return json.dumps({"status": "not_covered", "clarify_question": "", "steps": [], "spoken": ""})
        spoken = " ".join(s["text"] for s in steps)
        spoken = " ".join(spoken.split()[:55])
        return json.dumps({"status": "answer", "clarify_question": "", "steps": steps, "spoken": spoken})

    # ------------------------------------------------------------ vision
    def describe_image(self, image_bytes, prompt, mime="image/jpeg", model=None, max_tokens=250):
        m = re.search(rb"MOCKIMG:(\{.*?\})", image_bytes, re.S)
        if m:
            text = m.group(1).decode("utf-8", "ignore")
        else:
            text = json.dumps({"equipment_type": "unknown", "make": "unknown", "model": "unknown",
                               "visible_warnings": [], "wet": "unknown"})
        return text, {"tokens_in": 300, "tokens_out": max(1, len(text) // 4), "estimated": True}

    # ------------------------------------------------------------ speech to text
    def transcribe(self, audio_bytes, filename="audio.webm", mime="audio/webm", language=None, model=None):
        if audio_bytes.startswith(b"MOCKAUDIO:"):
            return audio_bytes[len(b"MOCKAUDIO:"):].decode("utf-8", "ignore").strip()
        return ""        # the mock cannot understand real audio

    # ------------------------------------------------------------ text to speech
    def tts(self, text, voice=None, model=None):
        seconds = self.tts_seconds_override
        if seconds is None:
            seconds = audio_utils.estimate_duration(text)
        rate = 8000
        frames = int(rate * seconds)
        return {"bytes": audio_utils.pcm_to_wav(b"\x00" * frames, rate=rate, width=1), "content_type": "audio/wav"}

    def list_models(self):
        return sorted(self.models.values())
