"""Rank reweighting and same-paper promotion.

Pure functions so the app and the evaluation share one implementation, and so
tests do not load the embedding model.
"""

from __future__ import annotations

import numpy as np

# A same-paper chunk just outside the top k is pulled in when it sits within
# this margin of the current k-th score. Chunks farther away stay put, so a
# wrong top hit does not drag in unrelated sections of that paper.
SAME_PAPER_MARGIN = 0.08


def apply_rank_based_weighting(distances, k=5, decay=0.3):
    """Combine rank decay with the retrieval score.

    Rank still dominates: weight is `exp(-decay * (rank - 1))` times the
    similarity. A large gap between rank 1 and the rest therefore puts more
    mass on the first chunk than rank alone would. Flat or missing scores
    fall back to rank decay, which is the original behavior.
    """
    scores = np.asarray(distances, dtype=float).reshape(-1)[:k]
    count = int(scores.shape[0])
    if count == 0:
        return scores
    prior = np.exp(-decay * np.arange(count))
    scores = np.maximum(scores, 0.0)
    if float(scores.max() - scores.min()) < 1e-8:
        weights = prior
    else:
        weights = prior * (scores + 1e-6)
    total = float(weights.sum())
    if total <= 0:
        weights = prior
        total = float(weights.sum())
    return weights / total


def promote_same_paper(ranked, k=5, margin=SAME_PAPER_MARGIN):
    """Move nearby sections of the top hit's paper up into the top k.

    `ranked` is a list of (chunk, score), best first. Chunks without a
    paper_id are left unchanged, which is the single-document app path when
    section chunks were not tagged with a paper.
    """
    if not ranked:
        return []
    paper_id = ranked[0][0].get("paper_id")
    if not paper_id:
        return list(ranked)
    cutoff_index = min(k, len(ranked)) - 1
    cutoff = float(ranked[cutoff_index][1])
    boosted = []
    for chunk, score in ranked:
        score = float(score)
        if chunk.get("paper_id") == paper_id and score >= cutoff - margin:
            score += margin
        boosted.append((chunk, score))
    boosted.sort(key=lambda item: -item[1])
    return boosted
