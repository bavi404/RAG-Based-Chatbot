"""Answer faithfulness and citation checks.

Faithfulness is lexical support, not an entailment model. A sentence is
supported by a passage when at least half of its content words occur in that
passage. Two denominators are reported:

- context support: the sentence is backed by a passage the system retrieved
- source support: the sentence is backed by a gold passage

Citation checks use the section labels attached to the sentences the answerer
actually used. A citation is hallucinated when that section was not in the
retrieved set.
"""

from __future__ import annotations

import re

SUPPORT_THRESHOLD = 0.5

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "from", "at", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "their", "his", "her",
    "they", "them", "we", "our", "you", "your", "not", "no", "do", "does",
    "did", "has", "have", "had", "but", "if", "than", "then", "so", "into",
    "over", "under", "about", "above", "after", "before", "between", "through",
    "which", "who", "what", "when", "where", "how", "why", "can", "could",
    "should", "would", "may", "might", "will", "just", "also", "only", "than",
    "such", "using", "used", "use", "each", "per", "via", "within", "without",
    "across", "both", "other", "another", "same", "there", "here",
}

ABSTENTION_MARKERS = (
    "does not provide sufficient information",
    "not available in the provided sections",
    "not enough information",
    "cannot be answered from the provided",
    "does not contain enough information",
    "insufficient information",
)

SECTION_PATTERN = re.compile(
    r"\b(Abstract|Introduction|Methods|Results|Discussion|Conclusion)\b"
)


def content_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?|d_model|\d+(?:\.\d+)?", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def is_abstention(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in ABSTENTION_MARKERS)


def _coverage(sentence: str, passage_text: str) -> float:
    sentence_tokens = content_tokens(sentence)
    if not sentence_tokens:
        return 1.0
    passage_tokens = set(content_tokens(passage_text))
    if not passage_tokens:
        return 0.0
    hits = sum(1 for token in sentence_tokens if token in passage_tokens)
    return hits / len(sentence_tokens)


def sentence_supported(sentence: str, passages: list[dict], threshold: float = SUPPORT_THRESHOLD) -> bool:
    return any(_coverage(sentence, passage["text"]) >= threshold for passage in passages)


def support_rate(sentences: list[str], passages: list[dict], threshold: float = SUPPORT_THRESHOLD) -> float:
    if not sentences:
        return 0.0
    supported = sum(1 for sentence in sentences if sentence_supported(sentence, passages, threshold))
    return supported / len(sentences)


def key_fact_recall(answer: str, key_facts: list[str]) -> float | None:
    if not key_facts:
        return None
    lowered = answer.lower()
    hits = sum(1 for fact in key_facts if fact.lower() in lowered)
    return hits / len(key_facts)


def cited_sections_from_text(answer: str) -> list[str]:
    found = []
    for match in SECTION_PATTERN.finditer(answer):
        name = match.group(1)
        if name not in found:
            found.append(name)
    return found


def citation_report(
    cited_sections: list[str],
    gold_sections: list[str],
    retrieved_sections: list[str],
    *,
    unanswerable: bool,
    abstained: bool,
) -> dict:
    """Precision and recall of section citations against gold sections.

    Lead-citation accuracy asks whether the first section the answer attributes
    is one of the sections that actually contain a gold passage. On an
    unanswerable question, any citation attached to a non-abstention is spurious.
    """
    gold = list(dict.fromkeys(gold_sections))
    retrieved = set(retrieved_sections)
    cited = list(cited_sections)

    if abstained or not cited:
        precision = 1.0 if abstained else (0.0 if gold else 1.0)
        recall = 1.0 if abstained or not gold else 0.0
        hallucinated = []
    else:
        hallucinated = [section for section in cited if section not in retrieved]
        if gold:
            precision = sum(1 for section in cited if section in gold) / len(cited)
            recall = sum(1 for section in gold if section in cited) / len(gold)
        else:
            precision = 0.0
            recall = 1.0

    if abstained:
        lead_correct = True
        failure = False
        failure_reason = ""
    elif unanswerable:
        lead_correct = False
        failure = True
        failure_reason = "Cited a section for a question the corpus does not answer."
    elif hallucinated:
        lead_correct = bool(cited) and cited[0] in gold
        failure = True
        failure_reason = "Cited a section that was not in the retrieved context."
    elif gold and cited and cited[0] not in gold:
        lead_correct = False
        failure = True
        failure_reason = f"Lead citation is {cited[0]}, which is not a supporting section."
    elif gold and not cited:
        lead_correct = False
        failure = True
        failure_reason = "Answer cites no section even though a supporting section exists."
    else:
        lead_correct = True
        failure = False
        failure_reason = ""

    return {
        "cited_sections": cited,
        "gold_sections": gold,
        "precision": precision,
        "recall": recall,
        "hallucinated_sections": hallucinated,
        "lead_correct": lead_correct,
        "failure": failure,
        "failure_reason": failure_reason,
    }


def unsupported_answer(
    *,
    unanswerable: bool,
    abstained: bool,
    source_support: float,
) -> bool:
    """An answer is unsupported when it asserts facts the gold passages do not back.

    Abstention is not an unsupported answer. Quoting a retrieved passage that is
    not a gold source, including any specific answer to an unanswerable question,
    is unsupported.
    """
    if abstained:
        return False
    if unanswerable:
        return True
    return source_support < SUPPORT_THRESHOLD
