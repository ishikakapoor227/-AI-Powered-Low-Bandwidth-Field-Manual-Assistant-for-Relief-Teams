"""Request logging (SQLite) and the role-keyed answer cache."""
import hashlib
import re
import time

from . import config, db, masking, textutil

_SECRET_RES = [re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.?[A-Za-z0-9_\-]*"),   # JWT-looking text
               re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),                                       # API-key-looking text
               re.compile(r"Bearer\s+\S+", re.I)]


def scrub(text):
    """Never store anything that looks like a token or API key, even if a user pasted it."""
    for rx in _SECRET_RES:
        text = rx.sub("[secret removed]", text or "")
    return text


def write_log(user, source, question, answer, citations, flags, status, refusal_reason="",
              tokens_in=0, tokens_out=0, latency_ms=0, cached=False):
    return db.insert_log({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "username": user["username"], "role": user["role"],
        "source": source, "question": scrub(question), "answer": scrub(answer), "citations": citations,
        "flags": flags, "status": status, "refusal_reason": refusal_reason, "tokens_in": tokens_in,
        "tokens_out": tokens_out, "latency_ms": latency_ms, "cached": cached})


def view_logs(limit=100, mask=False):
    """Team Lead view. mask=True shows the same log with phone numbers/emails hidden."""
    rows = db.fetch_logs(limit)
    if mask:
        for r in rows:
            r["question"] = masking.mask_text(r["question"] or "")
            r["answer"] = masking.mask_text(r["answer"] or "")
    return rows


# ---------------------------------------------------------------- cache (keyed by ROLE, so no cross-role leaks)
def cache_key(role, question, lang, corpus_version):
    raw = "|".join([role, lang, corpus_version, textutil.normalize_question(question)])
    return hashlib.sha256(raw.encode()).hexdigest()
