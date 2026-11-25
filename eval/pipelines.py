"""Retrieval systems scored by the evaluation.

Original is TF-IDF cosine search with equal weights. Semantic-equal is the
sentence-transformer index with equal weights and no promotion.
Rank-reweighted promotes nearby sections of the top dense hit and applies
score-aware rank decay. Hybrid is the app path: that promoted dense list,
fused with BM25 by reciprocal rank fusion. Cross-encoder reranking takes the
top 30 of the rank-reweighted list and reorders them with a cross-encoder,
so a difference from rank reweighting is the reranker. Hierarchical indexes
sentences, then answers from the subsection around the matched sentence.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ANSWER_K = 5

SYSTEMS = (
    {
        "id": "original",
        "label": "Original (TF-IDF, equal weights)",
        "retriever": "tfidf",
        "weighting": "equal",
    },
    {
        "id": "semantic_equal",
        "label": "Semantic retrieval, equal weights",
        "retriever": "semantic",
        "weighting": "equal",
    },
    {
        "id": "rank_reweighted",
        "label": "Semantic retrieval, rank reweighting",
        "retriever": "semantic_promoted",
        "weighting": "rank",
    },
    {
        "id": "hybrid",
        "label": "Hybrid (dense + BM25, RRF)",
        "retriever": "hybrid",
        "weighting": "rank",
    },
    {
        "id": "cross_encoder",
        "label": "Cross-encoder rerank",
        "retriever": "cross_encoder",
        "weighting": "rank",
    },
    {
        "id": "hierarchical",
        "label": "Hierarchical (chunk + subsection)",
        "retriever": "hierarchical",
        "weighting": "rank",
    },
)


def to_chunks(passages: list[dict]) -> list[dict]:
    return [
        {
            "text": passage["text"],
            "section": passage["section"],
            "section_start": 0,
            "passage_id": passage["passage_id"],
            "paper_id": passage["paper_id"],
            "title": passage["title"],
        }
        for passage in passages
    ]


class TfidfRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([chunk["text"] for chunk in chunks])

    def rank(self, query: str) -> list[tuple[dict, float]]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        order = np.argsort(-scores, kind="stable")
        return [(self.chunks[int(index)], float(scores[int(index)])) for index in order]


class SemanticRetriever:
    """Uses the app's embedding model, FAISS index, and top-k helper."""

    def __init__(self, chunks: list[dict]):
        import faiss
        from src.embedding_utils import embed_chunks, embedding_model, get_top_k_chunks

        self.chunks = chunks
        self._faiss = faiss
        self._model = embedding_model
        self._get_top_k_chunks = get_top_k_chunks
        self.index, _ = embed_chunks(chunks)

    def rank(self, query: str) -> list[tuple[dict, float]]:
        query_vector = self._model.encode([query], convert_to_numpy=True).astype("float32")
        self._faiss.normalize_L2(query_vector)
        scores, indices = self.index.search(query_vector, len(self.chunks))
        ranked = []
        for score, index in zip(scores[0], indices[0]):
            ranked.append((self.chunks[int(index)], float(score)))
        return ranked

    def app_top_k_ids(self, query: str, k: int = ANSWER_K) -> list[str]:
        chunks, _, _ = self._get_top_k_chunks(query, self.chunks, self.index, k=k)
        return [chunk["passage_id"] for chunk in chunks]


class HybridRetriever:
    """Dense ranking from the app index, fused with BM25 on the same chunks."""

    def __init__(self, semantic: SemanticRetriever):
        from src.retrieval import BM25Index, rank_candidates

        self.semantic = semantic
        self.chunks = semantic.chunks
        self._rank_candidates = rank_candidates
        self.bm25 = BM25Index(chunk["text"] for chunk in self.chunks)

    def rank(self, query: str) -> list[tuple[dict, float]]:
        return self._rank_candidates(
            query,
            self.chunks,
            self.semantic.rank(query),
            k=ANSWER_K,
            bm25=self.bm25,
        )


def equal_weights(k: int) -> np.ndarray:
    return np.ones(k, dtype=float) / k


def weights_for(weighting: str, k: int, scores=None) -> np.ndarray:
    if weighting == "equal":
        return equal_weights(k)
    if weighting == "rank":
        from src.ranking import apply_rank_based_weighting

        if scores is None:
            return apply_rank_based_weighting(np.ones(k, dtype=float), k=k)
        return apply_rank_based_weighting(scores, k=k)
    raise ValueError(f"Unknown weighting: {weighting}")
