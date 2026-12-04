"""Builds the two separate indexes (public, restricted) from the Markdown documents in /data.

Run once after adding your API key:   python -m app.ingest
Each chunk gets a stable ID that citations point to, e.g. gen_manual_p2_s1.

Document format (see data/public/*.md):
    ---
    doc: Document title
    slug: short_id
    access: public | restricted
    kind: procedure | warning | first_aid | reference      (default kind for sections)
    sensitive:                                              (restricted docs only: values that must never leak)
      - "Some Name"
    ---
    <!-- page 1 -->
    ## Section title [warning,hazard,wet]
    Body text...
"""
import hashlib
import json
import re
import sys
import time

import numpy as np

from . import config, safety
from .nexus_client import get_client

SECTION_RE = re.compile(r"^##\s+(.*?)\s*(?:\[([^\]]*)\])?\s*$")
PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->")
MAX_CHUNK_WORDS = 90


def parse_front_matter(text):
    meta, body = {}, text
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        key = None
        for line in fm.strip().splitlines():
            if line.startswith("  - ") or line.startswith("- "):
                meta.setdefault(key, []).append(line.split("-", 1)[1].strip().strip('"').strip("'"))
            elif ":" in line:
                key, value = line.split(":", 1)
                key, value = key.strip(), value.strip()
                meta[key] = value if value else []
    return meta, body


def split_long(text, max_words=MAX_CHUNK_WORDS):
    words = text.split()
    if len(words) <= max_words:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts, current = [], []
    for s in sentences:
        if current and len(" ".join(current + [s]).split()) > max_words:
            parts.append(" ".join(current))
            current = []
        current.append(s)
    if current:
        parts.append(" ".join(current))
    return parts


def parse_document(path):
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    slug, doc, access = meta["slug"], meta["doc"], meta["access"]
    default_kind = meta.get("kind", "procedure")
    page, counters = 1, {}
    chunks, current_title, current_tags, buf = [], None, [], []

    def flush():
        if current_title is None:
            return
        text = " ".join(" ".join(buf).split())
        if not text:
            return
        counters[page] = counters.get(page, 0) + 1
        base_id = "%s_p%d_s%d" % (slug, page, counters[page])
        kind = next((t for t in current_tags if t in ("procedure", "warning", "first_aid", "reference")), default_kind)
        tags = [t for t in current_tags if t not in ("procedure", "warning", "first_aid", "reference")]
        for i, part in enumerate(split_long(text)):
            cid = base_id if i == 0 else base_id + chr(ord("a") + i)
            chunks.append({"chunk_id": cid, "doc": doc, "slug": slug, "page": page, "section": current_title,
                           "access": access, "kind": kind, "tags": tags, "text": part})

    for line in body.splitlines():
        m_page = PAGE_RE.search(line)
        if m_page:
            flush()
            current_title, buf = None, []
            page = int(m_page.group(1))
            continue
        m_sec = SECTION_RE.match(line)
        if m_sec:
            flush()
            current_title = m_sec.group(1).strip()
            current_tags = [t.strip() for t in (m_sec.group(2) or "").split(",") if t.strip()]
            buf = []
            continue
        if current_title is not None and line.strip():
            buf.append(line.strip())
    flush()
    return meta, chunks


def load_corpus():
    """Returns (chunks_by_access, sensitive_values, corpus_version)."""
    by_access = {"public": [], "restricted": []}
    sensitive, hasher = [], hashlib.sha256()
    for access in ("public", "restricted"):
        folder = config.DATA_DIR / access
        for path in sorted(folder.glob("*.md")):
            hasher.update(path.read_bytes())
            meta, chunks = parse_document(path)
            if meta["access"] != access:
                raise ValueError("%s is in /%s but declares access: %s" % (path.name, access, meta["access"]))
            by_access[access].extend(chunks)
            if access == "restricted":
                sensitive.extend(meta.get("sensitive", []))
    return by_access, sensitive, hasher.hexdigest()[:16]


def embedding_text(chunk):
    return "%s - %s: %s" % (chunk["doc"], chunk["section"], chunk["text"])


def build_index(force=False):
    by_access, sensitive, version = load_corpus()
    meta_path = config.INDEX_DIR / "meta.json"
    mode = "mock" if config.MOCK else "live"
    if not force and index_is_current(version):
        print("Index is up to date (%s, version %s)." % (mode, version))
        return json.loads(meta_path.read_text())
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    client = get_client()
    counts = {}
    for access, chunks in by_access.items():
        if not chunks:
            raise ValueError("No documents found in data/%s" % access)
        vectors = np.array(client.embed([embedding_text(c) for c in chunks]), dtype="float32")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
        np.save(config.INDEX_DIR / (access + ".npy"), vectors)
        (config.INDEX_DIR / (access + ".json")).write_text(json.dumps(chunks, indent=1), encoding="utf-8")
        counts[access] = len(chunks)
    (config.INDEX_DIR / "sentinels.json").write_text(json.dumps(safety.build_sentinels(sensitive)))
    meta = {"mode": mode, "embed_model": client.models["embed"], "corpus_version": version,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "counts": counts}
    meta_path.write_text(json.dumps(meta, indent=1))
    print("Built index (%s): %s chunks, version %s" % (mode, counts, version))
    return meta


def index_is_current(version=None):
    meta_path = config.INDEX_DIR / "meta.json"
    needed = [config.INDEX_DIR / n for n in ("public.npy", "public.json", "restricted.npy",
                                              "restricted.json", "sentinels.json", "meta.json")]
    if not all(p.exists() for p in needed):
        return False
    meta = json.loads(meta_path.read_text())
    if meta.get("mode") != ("mock" if config.MOCK else "live"):
        return False
    if version is None:
        version = load_corpus()[2]
    return meta.get("corpus_version") == version


def ensure_index():
    """Called at startup. Rebuilds only if missing, outdated or built in a different mode."""
    if index_is_current():
        return json.loads((config.INDEX_DIR / "meta.json").read_text())
    return build_index(force=True)


if __name__ == "__main__":
    build_index(force="--force" in sys.argv)
