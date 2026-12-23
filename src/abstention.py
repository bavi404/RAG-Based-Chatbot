"""Decide when the paper does not state an answer.

The same sentence is returned for every refusal. A missing name or number in a
related passage is treated as absent. A question whose words never appear in
the retrieved text needs knowledge from outside the paper. A passage that only
shares a stray word is irrelevant. A quantity or attribute that can be guessed
from what the paper does say, but is never written down, is only implied.
"""

from __future__ import annotations

import re

from eval.checks import content_tokens, split_sentences

ABSTENTION = "The paper does not provide sufficient information to answer this question."

# Same sentence floor the extractive reader already uses. Not fit on the benchmark.
OVERLAP_FLOOR = 0.08

_NEGATION = re.compile(r"\b(not|no|cannot|n't)\b", re.IGNORECASE)
_YES_NO = re.compile(
    r"^(do|does|did|is|are|was|were|can|could|has|have|had)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_HOW_MANY = re.compile(
    r"\bhow many\s+(.+?)(?=(?:,| and how| and on| does| did| do| is| are| was| were|\?|$))",
    re.IGNORECASE,
)
_HOW_OTHER = re.compile(
    r"\b(how long|how often|how much|what percentage|what percent|what share)\b",
    re.IGNORECASE,
)
_WHAT_MEASURE = re.compile(
    r"\bwhat\s+(?:(?:the|a|an|its|their|single-model)\s+)?((?:[\w./-]+\s+){0,6})(score|rate|accuracy|error|size|percentage|percent|share|bleu|f1)\b",
    re.IGNORECASE,
)
_IMPLIED_ATTRIBUTE = ("cost", "price", "dollar", "dollars", "capital")


def question_constraints(query: str) -> list[str]:
    """Proper nouns and number-like tokens, skipping the first word."""
    constraints = []
    for index, word in enumerate(_WORD.findall(query)):
        if index == 0 or len(word) < 2:
            continue
        if word[0].isupper() or any(character.isdigit() for character in word):
            constraints.append(word.lower())
    return list(dict.fromkeys(constraints))


def _negated(sentence: str) -> bool:
    return _NEGATION.search(sentence) is not None


def constraints_supported(query: str, chunks: list[dict]) -> bool:
    """True when every named constraint appears in a retrieved passage.

    A what/how question ignores a constraint that shows up only inside a
    negation. A yes/no question can be answered by that negation.
    """
    constraints = question_constraints(query)
    if not constraints:
        return True
    yes_no = _YES_NO.match(query.strip()) is not None
    sentences = []
    for chunk in chunks:
        sentences.extend(split_sentences(chunk.get("text") or ""))
    for constraint in constraints:
        hits = [sentence for sentence in sentences if constraint in set(content_tokens(sentence))]
        if not hits:
            return False
        if not yes_no and all(_negated(sentence) for sentence in hits):
            return False
    return True


def _overlap(query: str, text: str) -> float:
    query_tokens = set(content_tokens(query))
    if not query_tokens:
        return 0.0
    return len(set(content_tokens(text)) & query_tokens) / len(query_tokens)


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def _measurement_heads(query: str) -> list[list[str]] | None:
    """Content words of each quantity the question asks for.

    None means the question is not asking for a measurement. An empty head
    means any stated number is enough, as with "how long".
    """
    heads: list[list[str]] = []
    found = False
    for match in _HOW_MANY.finditer(query):
        found = True
        for part in re.split(r"\band\b|,", match.group(1)):
            tokens = content_tokens(part)
            if tokens:
                heads.append(tokens)
    if _HOW_OTHER.search(query):
        found = True
        heads.append([])
    for match in _WHAT_MEASURE.finditer(query):
        found = True
        tokens = content_tokens(match.group(1))
        heads.append(tokens)
    if not found:
        return None
    if not heads:
        heads.append([])
    return heads


def _head_is_stated(query: str, sentences: list[str], head: list[str]) -> bool:
    question_numbers = _numbers(query)
    for sentence in sentences:
        if _overlap(query, sentence) < OVERLAP_FLOOR:
            continue
        stated = _numbers(sentence) - question_numbers
        if not stated:
            continue
        if not head or any(token in set(content_tokens(sentence)) for token in head):
            return True
    return False


def _measurement_stated(query: str, sentences: list[str]) -> bool:
    heads = _measurement_heads(query)
    if heads is None:
        return True
    return all(_head_is_stated(query, sentences, head) for head in heads)


def _attribute_stated(query: str, text: str) -> bool:
    lowered = text.lower()
    for term in _IMPLIED_ATTRIBUTE:
        if re.search(rf"\b{term}\b", query, re.IGNORECASE) and term not in lowered:
            return False
    return True


def refusal_reason(query: str, chunks: list[dict]) -> str | None:
    """Why the paper cannot answer, or None when a retrieved sentence states it.

    Reasons are `absent`, `external`, `irrelevant`, and `implied`.
    """
    texts = [chunk.get("text") or "" for chunk in chunks]
    if not any(text.strip() for text in texts):
        return "absent"
    if not constraints_supported(query, chunks):
        if _overlap(query, " ".join(texts)) == 0.0:
            return "external"
        return "absent"
    sentences = [sentence for text in texts for sentence in split_sentences(text)]
    if _overlap(query, " ".join(texts)) == 0.0:
        return "external"
    if not sentences or max(_overlap(query, sentence) for sentence in sentences) < OVERLAP_FLOOR:
        return "irrelevant"
    if not _measurement_stated(query, sentences):
        return "implied"
    if not _attribute_stated(query, " ".join(texts)):
        return "implied"
    return None
