"""Dense plus BM25 retrieval, fused with reciprocal rank fusion.

The constants are the usual published defaults. They are not fit on the
evaluation questions: BM25 uses k1=1.5 and b=0.75, and RRF uses 60.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from src.ranking import SAME_PAPER_MARGIN, promote_same_paper

# Okapi BM25. k1 saturates term frequency; b is the document-length penalty.
BM25_K1 = 1.5
BM25_B = 0.75

# Cormack, Clarke, and Buettcher, "Reciprocal Rank Fusion Outperforms
# Condorcet and Individual Rank Learning Methods" (2009). The constant is 60.
RRF_K = 60

# Keeps technical tokens whole: "GPT-3", "28.4", "CIFAR-100", "ResNet-152".
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*")

_BM25_CACHE: dict[tuple, "BM25Index"] = {}


def tokenize(text: str) -> list[str]:
    """Keep hyphenated and dotted forms, and also index their pieces.

    "GPT-3" and "28.4" stay whole, so an exact technical token still matches.
    "second-moment" also yields "second" and "moment", so a query that writes
    the phrase with a space still finds the hyphenated passage.
    """
    tokens = []
    for match in _TOKEN.finditer(text or ""):
        whole = match.group(0).lower()
        tokens.append(whole)
        if "." in whole or "-" in whole:
            tokens.extend(part for part in re.split(r"[.\-]", whole) if part and part != whole)
    return tokens


class BM25Index:
    """Okapi BM25 over a fixed list of texts.

    Query terms contribute once each. A query that shares no token with the
    corpus scores every document at zero, and `rank` then returns no hits so
    fusion does not invent an order from document position.
    """

    def __init__(self, texts, k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = float(k1)
        self.b = float(b)
        self.docs = [tokenize(text) for text in texts]
        self.n = len(self.docs)
        total = sum(len(doc) for doc in self.docs)
        self.avgdl = (total / self.n) if self.n else 0.0
        document_frequency: dict[str, int] = defaultdict(int)
        for doc in self.docs:
            for term in set(doc):
                document_frequency[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }
        self.tfs = [Counter(doc) for doc in self.docs]
        self.lengths = [len(doc) for doc in self.docs]

    def scores(self, query: str) -> np.ndarray:
        scored = np.zeros(self.n, dtype=float)
        if self.n == 0 or self.avgdl <= 0:
            return scored
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, frequencies in enumerate(self.tfs):
                tf = frequencies.get(term, 0)
                if tf == 0:
                    continue
                norm = 1.0 - self.b + self.b * self.lengths[index] / self.avgdl
                scored[index] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return scored

    def rank(self, query: str, payloads: list) -> list[tuple]:
        if len(payloads) != self.n:
            raise ValueError("BM25 payloads must match the indexed texts.")
        scored = self.scores(query)
        if self.n == 0 or float(scored.max()) <= 0.0:
            return []
        order = np.argsort(-scored, kind="stable")
        return [
            (payloads[int(index)], float(scored[int(index)]))
            for index in order
            if scored[int(index)] > 0.0
        ]


def bm25_index_for(chunks: list[dict]) -> BM25Index:
    """Reuse one index for the chunk list the app queries repeatedly."""
    if not chunks:
        return BM25Index([])
    key = (id(chunks), len(chunks), chunks[0].get("text", ""), chunks[-1].get("text", ""))
    cached = _BM25_CACHE.get(key)
    if cached is None:
        cached = BM25Index(chunk.get("text", "") for chunk in chunks)
        _BM25_CACHE.clear()
        _BM25_CACHE[key] = cached
    return cached


def reciprocal_rank_fusion(rankings: list[list[tuple]], rrf_k: int = RRF_K) -> list[tuple]:
    """Fuse ranked lists of (chunk, score). Score is sum 1 / (rrf_k + rank).

    Rank is 1-based. A chunk missing from a list gets no contribution from
    that list. Ties break toward the better rank, then toward the earlier list.
    """
    scores: dict[int, float] = {}
    payload: dict[int, dict] = {}
    best_rank: dict[int, int] = {}
    first_seen: dict[int, int] = {}
    seen = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            chunk = item[0]
            key = id(chunk)
            if key not in scores:
                scores[key] = 0.0
                payload[key] = chunk
                best_rank[key] = rank
                first_seen[key] = seen
                seen += 1
            scores[key] += 1.0 / (rrf_k + rank)
            if rank < best_rank[key]:
                best_rank[key] = rank
    order = sorted(scores, key=lambda key: (-scores[key], best_rank[key], first_seen[key]))
    return [(payload[key], scores[key]) for key in order]


def fuse_rankings(
    dense_ranked: list[tuple],
    lexical_ranked: list[tuple],
    k: int = 5,
    rrf_k: int = RRF_K,
    margin: float = SAME_PAPER_MARGIN,
) -> list[tuple]:
    """Promote on the dense scores, then fuse that order with BM25.

    The promotion margin is in cosine units, so it runs before fusion.
    Applying it to reciprocal-rank scores would pull in every nearby section
    of whichever paper happened to land first. An empty lexical list leaves
    the promoted dense order unchanged. Chunks with no paper_id are not promoted.
    """
    promoted = promote_same_paper(dense_ranked, k=k, margin=margin)
    rankings = [promoted]
    if lexical_ranked:
        rankings.append(list(lexical_ranked))
    return reciprocal_rank_fusion(rankings, rrf_k=rrf_k)


def rank_candidates(query: str, chunks: list[dict], dense_ranked: list[tuple], k: int = 5, bm25: BM25Index | None = None) -> list[tuple]:
    """Fuse one dense ranking with BM25 over the same chunk objects."""
    if not dense_ranked:
        return []
    if bm25 is None:
        bm25 = bm25_index_for(chunks)
    return fuse_rankings(dense_ranked, bm25.rank(query, chunks), k=k)
