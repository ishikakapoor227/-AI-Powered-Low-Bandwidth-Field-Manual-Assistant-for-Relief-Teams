"""Masking of contact details for Volunteers. Team Leads see the full text."""
import re

from . import config

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
COORD_RE = re.compile(r"-?\d{1,3}\.\d{3,}\s*,\s*-?\d{1,3}\.\d{3,}")
# Candidate phone numbers: digits with spaces, hyphens, dots or brackets, optionally starting with +
_PHONE_CANDIDATE_RE = re.compile(r"(?<![\w.])\+?\d[\d\s().\-]{5,}\d(?![\w])")
_GROUPED_RE = re.compile(r"\d{3,5}[\s.\-)]+\d{3,5}")


def _is_phone(candidate):
    digits = re.sub(r"\D", "", candidate)
    if not 7 <= len(digits) <= 15:
        return False
    if candidate.strip().startswith("+") or len(digits) >= 10:
        return True
    return bool(_GROUPED_RE.search(candidate))        # e.g. 555-0142


def mask_text(text):
    text = EMAIL_RE.sub("[email masked]", text)
    text = COORD_RE.sub("[location masked]", text)

    def _sub(match):
        return "[phone masked]" if _is_phone(match.group(0)) else match.group(0)

    return _PHONE_CANDIDATE_RE.sub(_sub, text)


def mask_for_role(text, role):
    return text if role == config.ROLE_TEAM_LEAD else mask_text(text)
