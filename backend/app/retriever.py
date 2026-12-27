"""Step 6: hybrid retrieval = keyword search (BM25) + vector search, merged with RRF."""
import json
import re

from rank_bm25 import BM25Okapi

from . import config

STOPWORDS = set("a an the is are was be do does can i my me you your of on in to for and or "
                "what which how when if it with at from there any".split())


def tokenize(text):
    text = text.lower().replace(",", "")
    words = re.findall(r"[a-z0-9]+(?:\.\d+)?", text)
    # Very light plural handling: "charges" and "charge" should match.
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


class Retriever:
    def __init__(self):
        path = config.STORE_DIR / "chunks.json"
        if not path.exists():
            raise RuntimeError("Index not found. Run: python -m app.ingest")
        self.chunks = {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))}
        self.ids = list(self.chunks)
        # Category is added so that "personal loan" matches every loan chunk.
        self.bm25 = BM25Okapi([tokenize(c["category"] + " " + c["text"])
                               for c in self.chunks.values()])

    def _keyword(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.ids, scores), key=lambda x: -x[1])[:k]
        return [(i, float(s)) for i, s in ranked if s > 0]

    def search(self, query, k=None, mode=None):
        """Return (chunks, best_vector_similarity or None)."""
        k, mode = k or config.TOP_K, mode or config.RETRIEVAL_MODE
        rankings, similarity = [], {}
        if mode in ("dense", "hybrid"):
            from .store import dense_search
            dense = dense_search(query, 20)
            similarity = dict(dense)
            rankings.append(dense)
        if mode in ("bm25", "hybrid"):
            rankings.append(self._keyword(query, 20))
        # Reciprocal Rank Fusion: uses positions only, so the two score scales never clash.
        fused = {}
        for ranking in rankings:
            for rank, (chunk_id, _) in enumerate(ranking, start=1):
                fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        results = [{**self.chunks[i], "similarity": similarity.get(i)} for i in best]
        return results, max(similarity.values(), default=None)
