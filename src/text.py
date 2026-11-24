"""Text construction for catalog items and review queries."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")


def tokenize(text):
    """Lowercase, keep alphanumeric tokens, drop stopwords and 1-char tokens."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in ENGLISH_STOP_WORDS]


def item_text(item):
    """Concatenate the catalog fields (empty fields are skipped)."""
    fields = [item.get("title"), item.get("store"), item.get("features"), item.get("description")]
    return " ".join(f for f in fields if f)


def review_texts(instance):
    """List of the five review texts, with video placeholders removed."""
    return [_VIDEO_RE.sub(" ", r["text"]) for r in instance["reviews"]]


def query_text(instance):
    """All five reviews joined into a single query string."""
    return " ".join(review_texts(instance))
