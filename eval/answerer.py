"""Deterministic extractive answers, and an optional LLM answer path.

The extractive reader is the offline stand-in for the generator. It assigns a
fixed sentence budget across the retrieved chunks in proportion to their
weights, then keeps the query-overlapping sentences from each chunk. Equal
weights therefore spread the answer across the whole top-k list. Rank weights
spend more of the budget on the first chunks and can drop the tail.

This is a model of the product prompt, which tells the LLM to attend more to
higher-ranked chunks. It is not itself a language model.
"""

from __future__ import annotations

import os

import numpy as np

from eval.checks import content_tokens, is_abstention, split_sentences
from src.abstention import ABSTENTION, OVERLAP_FLOOR, refusal_reason
from src.citations import classify_claim, render_claim

SENTENCE_BUDGET = 5
ANSWER_K = 5
MIN_SENTENCE_OVERLAP = OVERLAP_FLOOR


def allocate_sentences(weights, budget: int = SENTENCE_BUDGET) -> list[int]:
    """Largest-remainder apportionment. Counts sum to `budget`."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) == 0:
        raise ValueError("weights must be a non-empty vector")
    if budget < 0:
        raise ValueError("budget must be non-negative")
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    shares = weights / total * budget
    counts = np.floor(shares).astype(int)
    leftover = budget - int(counts.sum())
    remainders = shares - counts
    order = np.argsort(-remainders, kind="stable")
    for index in order[:leftover]:
        counts[index] += 1
    return counts.tolist()


def select_sentences(text: str, query: str, count: int) -> list[str]:
    """Return up to `count` sentences, preferring overlap with the query."""
    sentences = split_sentences(text)
    if count <= 0 or not sentences:
        return []
    query_tokens = set(content_tokens(query))
    scored = []
    for index, sentence in enumerate(sentences):
        tokens = set(content_tokens(sentence))
        overlap = (len(tokens & query_tokens) / len(query_tokens)) if query_tokens else 0.0
        scored.append((overlap, index, sentence))
    chosen = [
        item for item in sorted(scored, key=lambda item: (-item[0], item[1]))
        if item[0] >= MIN_SENTENCE_OVERLAP
    ][:count]
    chosen.sort(key=lambda item: item[1])
    return [sentence for _, _, sentence in chosen]


def extractive_answer(chunks: list[dict], weights, query: str, budget: int = SENTENCE_BUDGET) -> dict:
    if refusal_reason(query, chunks):
        return {
            "answer": ABSTENTION,
            "sentences": [],
            "cited_sections": [],
            "abstained": True,
        }
    counts = allocate_sentences(weights, budget)
    sentences = []
    cited_sections = []
    parts = []
    for chunk, count in zip(chunks, counts):
        picked = select_sentences(chunk["text"], query, count)
        if not picked:
            continue
        section = chunk["section"]
        citation = f"{section} | {chunk['title']}"
        if citation not in cited_sections:
            cited_sections.append(citation)
        for sentence in picked:
            sentences.append({
                "text": sentence,
                "section": citation,
                "passage_id": chunk["passage_id"],
            })
            parts.append(render_claim(sentence, classify_claim(sentence, chunks)))
    if not parts:
        return {
            "answer": ABSTENTION,
            "sentences": [],
            "cited_sections": [],
            "abstained": True,
        }
    answer = "\n\n".join(parts)
    return {
        "answer": answer,
        "sentences": sentences,
        "cited_sections": cited_sections,
        "abstained": is_abstention(answer),
    }


def llm_answer(chunks: list[dict], weights, query: str, *, weighting: str, model: str = "gpt-4o-mini") -> dict:
    """Call the chat model with either equal-weight or rank-weighted instructions."""
    if refusal_reason(query, chunks):
        return {
            "answer": ABSTENTION,
            "sentences": [],
            "cited_sections": [],
            "abstained": True,
        }

    import openai

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    openai.api_key = api_key

    blocks = []
    for index, (chunk, weight) in enumerate(zip(chunks, weights)):
        if weighting == "rank":
            importance = "PRIMARY" if index == 0 else "SECONDARY" if index < 3 else "SUPPORTING"
            label = f"{importance} CONTEXT - Relevance: {weight:.2%}"
        else:
            label = f"CONTEXT - Relevance: {weight:.2%}"
        blocks.append(
            f"[{label}]\nSection: {chunk['section']}\nContent: {chunk['text']}"
        )
    if weighting == "rank":
        attention = "Pay MORE attention to PRIMARY context than to SECONDARY or SUPPORTING context."
    else:
        attention = "Treat every context block as equally relevant."

    prompt = f"""
You are an expert research assistant. Use ONLY the provided context to answer the question.

{attention}
- Write each factual claim as its own plain sentence. Do not add a citation list.
- If the context does not state the answer, reply exactly: "{ABSTENTION}"
- Do not fill gaps with outside knowledge, and do not state a fact the context only suggests.
- If two passages give different numbers for the same setting, state both. If a number belongs to another model, dataset, or split, say so.

CONTEXT:
{chr(10).join(blocks)}

QUESTION:
{query}
"""
    response = openai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You answer only from the supplied scientific-paper context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=500,
    )
    text = (response.choices[0].message.content or "").strip()
    from eval.checks import cited_sections_from_text
    from src.citations import any_claim_supported, attach_evidence

    abstained = is_abstention(text) or not any_claim_supported(text, chunks)
    if abstained:
        text = ABSTENTION
    else:
        text = attach_evidence(text, chunks)
    return {
        "answer": text,
        "sentences": [{"text": text, "section": None, "passage_id": None}],
        "cited_sections": cited_sections_from_text(text),
        "abstained": abstained,
    }
