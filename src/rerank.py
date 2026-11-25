"""Cross-encoder reranking of a first-stage candidate pool.

The pool size is fixed at 30, inside the 20-30 range, and the model is the
public MS MARCO MiniLM cross-encoder. Neither was chosen by sweeping this
question set.
"""

from __future__ import annotations

import numpy as np

RERANK_POOL = 30
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None


def cross_encoder():
    """Load the reranker once. The bi-encoder in the app is a different model."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(CROSS_ENCODER_MODEL)
    return _model


def rerank_head(ranked: list[tuple], scores) -> list[tuple]:
    """Reorder `ranked[:len(scores)]` by score, highest first.

    The unscored tail keeps its original order and its original scores, so a
    passage outside the candidate pool is not treated as if the cross-encoder
    had seen it.
    """
    scored = np.asarray(scores, dtype=float).reshape(-1)
    head = list(ranked[: len(scored)])
    tail = list(ranked[len(scored) :])
    if len(head) != len(scored):
        raise ValueError("Cross-encoder scores must align with the candidate head.")
    order = np.argsort(-scored, kind="stable")
    reranked = [(head[int(index)][0], float(scored[int(index)])) for index in order]
    return reranked + tail


def rerank(query: str, ranked: list[tuple], pool: int = RERANK_POOL) -> list[tuple]:
    """Score the first `pool` chunks against the question and rerank that head."""
    if not ranked:
        return []
    head = ranked[:pool]
    pairs = [(query, chunk.get("text", "")) for chunk, _score in head]
    scores = cross_encoder().predict(pairs, show_progress_bar=False)
    return rerank_head(ranked, scores)
