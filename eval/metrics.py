"""Retrieval metrics.

Precision@K, Recall@K, and MRR are computed from a ranked list of passage ids
and a set of relevant passage ids. Questions with an empty relevant set
(unanswerable items) are undefined and return None so they stay out of the
retrieval averages.
"""

from __future__ import annotations


def _relevant(relevant_ids) -> set:
    return set(relevant_ids)


def precision_at_k(retrieved_ids, relevant_ids, k: int) -> float | None:
    """Fraction of the top-k hits that are relevant. Denominator is k."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = _relevant(relevant_ids)
    if not relevant:
        return None
    top = list(retrieved_ids)[:k]
    hits = sum(1 for passage_id in top if passage_id in relevant)
    return hits / k


def recall_at_k(retrieved_ids, relevant_ids, k: int) -> float | None:
    """Fraction of relevant passages that appear in the top k."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = _relevant(relevant_ids)
    if not relevant:
        return None
    top = set(list(retrieved_ids)[:k])
    return len(top & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids, k: int | None = None) -> float | None:
    """1 / rank of the first relevant hit, or 0 if none occurs before the cutoff.

    k=None searches the full ranked list. A cutoff matches a system that only
    returns k chunks: a hit past that cutoff counts as a miss.
    """
    relevant = _relevant(relevant_ids)
    if not relevant:
        return None
    ranked = list(retrieved_ids)
    if k is not None:
        ranked = ranked[:k]
    for rank, passage_id in enumerate(ranked, start=1):
        if passage_id in relevant:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(retrieved_ids, relevant_ids) -> int | None:
    """1-based rank of the first relevant passage, or None if it never appears."""
    relevant = _relevant(relevant_ids)
    for rank, passage_id in enumerate(retrieved_ids, start=1):
        if passage_id in relevant:
            return rank
    return None


def mean(values) -> float | None:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)
