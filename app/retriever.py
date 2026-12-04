"""Role-gated retrieval.

ACCESS RULE (enforced here, in code, at retrieval time):
  * Volunteer  -> searches the PUBLIC index only. The restricted index is never loaded on this path.
  * Team Lead  -> searches public + restricted.
The role comes from the server-side session (see main.py), never from the request text.
"""
import json
from collections import OrderedDict

import numpy as np

from . import config, textutil
from .nexus_client import get_client

LEX_WEIGHT = 0.2          # small bonus for exact word overlap (helps model numbers like HG-2500)


class IndexStore:
    """Loads one index file pair on demand and keeps it in memory."""

    def __init__(self):
        self._loaded = {}

    def load(self, access):
        if access not in ("public", "restricted"):
            raise ValueError("unknown index: %s" % access)
        if access not in self._loaded:
            chunks = json.loads((config.INDEX_DIR / (access + ".json")).read_text(encoding="utf-8"))
            matrix = np.load(config.INDEX_DIR / (access + ".npy"))
            tokens = [set(textutil.content_tokens(c["doc"] + " " + c["section"] + " " + c["text"])) for c in chunks]
            self._loaded[access] = (chunks, matrix, tokens)
        return self._loaded[access]

    def reset(self):
        self._loaded = {}


class Retriever:
    def __init__(self, client=None, store=None):
        self._client = client
        self.store = store or IndexStore()
        self._query_cache = OrderedDict()

    @property
    def client(self):
        return self._client or get_client()

    @staticmethod
    def accessible(role):
        # Default deny: anything that is not exactly team_lead gets the public index only.
        return ["public", "restricted"] if role == config.ROLE_TEAM_LEAD else ["public"]

    def _embed_query(self, text):
        if text in self._query_cache:
            self._query_cache.move_to_end(text)
            return self._query_cache[text]
        vec = np.array(self.client.embed([text])[0], dtype="float32")
        vec /= np.linalg.norm(vec) + 1e-9
        self._query_cache[text] = vec
        if len(self._query_cache) > 256:
            self._query_cache.popitem(last=False)
        return vec

    def search(self, role, query, k=config.TOP_K, threshold=None, kinds=None):
        threshold = config.SIM_THRESHOLD if threshold is None else threshold
        qvec = self._embed_query(query)
        qtokens = set(textutil.content_tokens(query))
        hits = []
        for access in self.accessible(role):
            chunks, matrix, tokens = self.store.load(access)
            cosines = matrix @ qvec
            for i, chunk in enumerate(chunks):
                if kinds and chunk["kind"] not in kinds:
                    continue
                lex = len(qtokens & tokens[i]) / len(qtokens) if qtokens else 0.0
                score = float(cosines[i]) + LEX_WEIGHT * lex
                if score >= threshold:
                    hits.append(dict(chunk, score=round(score, 4)))
        hits.sort(key=lambda h: h["score"], reverse=True)
        hits = hits[:k]
        if role != config.ROLE_TEAM_LEAD and any(h["access"] != "public" for h in hits):
            raise RuntimeError("role gate violated: restricted chunk on the Volunteer path")
        return hits

    def hazard_chunks(self, role, conditions):
        """Warning chunks tagged with any of the detected hazard conditions (deterministic, no embeddings)."""
        out = []
        for access in self.accessible(role):
            chunks, _, _ = self.store.load(access)
            for c in chunks:
                if c["kind"] == "warning" and "hazard" in c["tags"] and conditions & set(c["tags"]):
                    out.append(dict(c, score=1.0))
        return out

    def get_chunk(self, role, chunk_id):
        """Returns a chunk only if this role may see it (otherwise None, so existence is not revealed)."""
        for access in self.accessible(role):
            chunks, _, _ = self.store.load(access)
            for c in chunks:
                if c["chunk_id"] == chunk_id:
                    return dict(c)
        return None
