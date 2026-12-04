"""Small shared text helpers (word counting, light stemming, content words)."""
import re

STOPWORDS = set("""a an the and or of to in on at for with is are be it this that as by from your you do does not how what
where when which can i me my we our if then than into its their there here has have was were will should must may
any all each also so up out use using used before after only more most per""".split())


def count_words(text):
    return len(text.split())


def stem(token):
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def content_tokens(text):
    """Lower-case content words (stopwords removed, lightly stemmed)."""
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def normalize_question(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))
