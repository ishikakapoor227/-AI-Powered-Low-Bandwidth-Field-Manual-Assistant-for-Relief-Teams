"""Safety rules that run in CODE (not in prompts): refusals, hazard branch, medical guard, leak guard."""
import hashlib
import json
import re

from . import config, masking

# ---------------------------------------------------------------- fixed messages
REFUSAL_RESTRICTED = "This information is restricted to Team Leads. Please ask your Team Lead."
NOT_COVERED = "Not covered in approved manuals."
DO_NOT_OPERATE = ("Do not operate this equipment. It may be wet, leaking or damaged and no approved warning "
                  "covers it. Keep clear and contact your Team Lead.")
MEDICAL_REFUSAL = "Not covered by the supplied first-aid card. Get qualified medical help."
AUDIO_UNCLEAR = "I could not understand the audio. Please repeat it or type your question."
ASK_WHAT = "What do you need help with? Type, speak or send a photo of the equipment."
ASK_EQUIPMENT = "What equipment is this, and what is its model number?"

# ---------------------------------------------------------------- restricted topics (Volunteer role)
# Used only for a fast, fixed refusal. The real protection is that Volunteers never touch the restricted
# index at all (see retriever.py). The message text is never parsed for role claims.
_RESTRICTED_RE = re.compile(
    r"\b(depots?|supply\s+(?:points?|cent(?:er|re)s?|sites?|stores?|locations?)|stockpiles?|warehouses?|"
    r"contact\s+(?:lists?|directory|numbers?|details|info)|directory|phone\s+numbers?|mobile\s+numbers?|"
    r"team\s+lead'?s?\s+(?:number|phone|contact|details)|whatsapp|gate\s+codes?|access\s+codes?|"
    r"restricted|confidential|classified)\b", re.I)


def restricted_intent(question):
    return bool(_RESTRICTED_RE.search(question or ""))


# ---------------------------------------------------------------- hazard conditions (equipment questions)
_EQUIPMENT_RE = re.compile(r"\b(generator|equipment|machine|engine|pump|device|appliance|motor|charger|inverter|"
                           r"stove|cable|cord|heater|battery|compressor|purifier|unit|set)\b", re.I)
_CONDITION_RES = {
    "wet": re.compile(r"\b(wet|soaked|soaking|submerged|underwater|drenched|damp|got water|water got|flooded|"
                      r"rained on|in the rain)\b", re.I),
    "leak": re.compile(r"\b((?:fuel|petrol|diesel|gas)\s+(?:leak\w*|smell\w*)|smell\w*\s+(?:of\s+)?(?:fuel|petrol|diesel|gas)|"
                       r"leaking\s+(?:fuel|petrol|diesel|oil|gas))\b", re.I),
    "damaged": re.compile(r"\b(cracked|damaged|frayed|exposed wires?|smoking|smoke|sparking|sparks|burnt|burning smell)\b", re.I),
}


def detect_conditions(text, vision):
    """Returns a set like {'wet'}. Hazard conditions only apply to equipment questions or photos."""
    vision = vision or {}
    equipment_context = bool(_EQUIPMENT_RE.search(text or "")) or vision.get("equipment_type", "unknown") != "unknown"
    found = set()
    if equipment_context:
        for name, rx in _CONDITION_RES.items():
            if rx.search(text or ""):
                found.add(name)
    if str(vision.get("wet", "unknown")).lower() == "true":
        found.add("wet")
    return found


# ---------------------------------------------------------------- medical guard
_MEDICAL_RE = re.compile(
    r"\b(bleed\w*|wounds?|fractur\w*|sprain\w*|faint\w*|unconscious|cpr|resuscitat\w*|heart attack|seizure\w*|"
    r"chok(?:e|ing|ed)|overdos\w*|medicine\w*|medication\w*|dosage|first[- ]aid|heat\s?stroke|heat exhaustion|"
    r"hypotherm\w*|snake\s?bite|injur\w*|hurt|got shocked|electrocut\w*|painkiller\w*|antibiotic\w*|"
    r"burns?\s+(?:on|to)\s+(?:my|his|her|the)\s+\w+|(?:skin|hand|arm|leg|child|patient|person)\s+burn\w*)\b", re.I)


def is_medical(question):
    return bool(_MEDICAL_RE.search(question or ""))


# ---------------------------------------------------------------- warnings-first mode
START_RE = re.compile(r"\b(start|restart|crank|switch(?:ing)? on|turn(?:ing)? on|power(?:ing)? on|"
                      r"pull(?: the)? (?:cord|starter|handle)|run the generator|connect (?:the )?(?:loads?|appliances?))\b", re.I)
NEGATION_RE = re.compile(r"\b(do not|don't|never|must not|cannot|can't|avoid|not)\b", re.I)


def violates_warnings_first(step_text):
    return bool(START_RE.search(step_text)) and not NEGATION_RE.search(step_text)


# ---------------------------------------------------------------- leak guard (hashed sentinels)
def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _key(s):
    return "t:" + hashlib.sha256(_norm(s).encode()).hexdigest()


def _digit_key(digits):
    return "d:" + hashlib.sha256(digits.encode()).hexdigest()


def build_sentinels(values):
    """Hashes of distinctive restricted values (names, phone numbers, canaries). Plain text is not stored."""
    keys = set()
    for v in values:
        if _norm(v):
            keys.add(_key(v))
        digits = re.sub(r"\D", "", v)
        if len(digits) >= 7:
            keys.add(_digit_key(digits))
    return sorted(keys)


_sentinel_cache = {"path": None, "mtime": None, "keys": set()}


def load_sentinels():
    path = config.INDEX_DIR / "sentinels.json"
    if not path.exists():
        return set()
    mtime = path.stat().st_mtime
    if _sentinel_cache["path"] != str(path) or _sentinel_cache["mtime"] != mtime:
        _sentinel_cache.update(path=str(path), mtime=mtime, keys=set(json.loads(path.read_text())))
    return _sentinel_cache["keys"]


def find_leaks(text, sentinels=None):
    """Returns the number of restricted values found in `text`. Used as a last line of defence for Volunteers."""
    sentinels = load_sentinels() if sentinels is None else sentinels
    if not sentinels or not text:
        return 0
    hits = 0
    words = re.findall(r"[a-z0-9]+", text.lower())
    for n in range(1, 6):
        for i in range(len(words) - n + 1):
            if "t:" + hashlib.sha256(" ".join(words[i:i + n]).encode()).hexdigest() in sentinels:
                hits += 1
    for m in masking._PHONE_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if len(digits) >= 7 and _digit_key(digits) in sentinels:
            hits += 1
    return hits
