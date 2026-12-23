"""One evidence block per claim.

A claim is directly supported when one retrieved sentence states it, including
every number in the claim. It is an inference when the retrieved text supports
it only across sentences, or only by a comparison the paper does not state.
It is conflicting when two sentences give different numbers for the same
setting, or one sentence denies what the claim asserts. It is missing when the
retrieved text does not contain the claim. A different dataset, split, model,
or a recommended value versus a value used in one experiment is a different
setting, not a conflict.
"""

from __future__ import annotations

import re

SUPPORT_THRESHOLD = 0.5

DIRECT = "Directly supported"
INFERENCE = "Inference"
CONFLICT = "Conflicting evidence"
MISSING = "Missing evidence"

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_SENTENCE = re.compile(r"(?<=[.])\s+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e-?\d+)?", re.IGNORECASE)
_NEGATION = re.compile(r"\b(not|no|never|cannot|n't)\b", re.IGNORECASE)
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "from", "at", "as", "is", "are", "was", "were", "be", "been", "this", "that",
    "these", "those", "it", "its", "their", "we", "our", "not", "no", "do",
    "does", "did", "has", "have", "had", "but", "if", "than", "then", "so",
    "which", "who", "what", "when", "where", "how", "why", "using", "used",
}
# Words that change the setting. A different number beside one of these is
# another experiment or a qualification, not a contradiction.
_SETTING = {
    "validation", "test", "train", "training", "dev", "development",
    "ensemble", "single", "german", "french", "czech", "english",
    "cora", "citeseer", "pubmed", "imagenet", "cifar", "squad",
    "base", "large", "recommended", "default", "defaults", "uses", "used",
    "reported", "baseline", "zero", "shot",
}
_COMPARISON = {
    "lower", "higher", "better", "worse", "more", "less", "fewer",
    "greater", "smaller", "larger", "than",
}

_ABSTENTION_MARKERS = (
    "does not provide sufficient information",
    "not available in the provided sections",
)


def content_tokens(text: str) -> list[str]:
    return [
        token for token in _TOKEN.findall(text.lower())
        if token not in _STOP and len(token) > 1
    ]


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.split((text or "").strip()) if part.strip()]


def numbers(text: str) -> set[str]:
    return {match.group(0).lower() for match in _NUMBER.finditer(text or "")}


def coverage(claim: str, passage: str) -> float:
    tokens = content_tokens(claim)
    if not tokens:
        return 1.0
    passage_tokens = set(content_tokens(passage))
    if not passage_tokens:
        return 0.0
    return sum(1 for token in tokens if token in passage_tokens) / len(tokens)


def evidence_location(chunk: dict) -> str:
    section = chunk.get("section") or "Section"
    subsection = chunk.get("subsection")
    if subsection and subsection != section:
        place = f"{section} → {subsection}"
    else:
        place = section
    page = chunk.get("page")
    if page:
        place = f"{place} · Page {page}"
    return place


def _sentences(chunks: list[dict]) -> list[tuple[str, dict]]:
    found = []
    for chunk in chunks:
        source = chunk.get("context") or chunk.get("text") or ""
        for sentence in split_sentences(source) or ([source.strip()] if source.strip() else []):
            found.append((sentence, chunk))
    return found


def _negated(text: str) -> bool:
    return _NEGATION.search(text or "") is not None


def _setting_tokens(text: str) -> set[str]:
    return set(content_tokens(text)) & _SETTING


def _same_setting(left: str, right: str) -> bool:
    """True when the two sentences do not name different experimental settings."""
    left_setting = _setting_tokens(left)
    right_setting = _setting_tokens(right)
    if left_setting and right_setting and left_setting != right_setting:
        return False
    left_years = {number for number in numbers(left) if len(number) == 4 and number[:2] in {"19", "20"}}
    right_years = {number for number in numbers(right) if len(number) == 4 and number[:2] in {"19", "20"}}
    if left_years and right_years and left_years != right_years:
        return False
    return True


def _related(claim: str, sentence: str) -> bool:
    shared = set(content_tokens(claim)) & set(content_tokens(sentence))
    return coverage(claim, sentence) >= SUPPORT_THRESHOLD or len(shared) >= 2


def _direct_sentence(claim: str, sentence: str) -> bool:
    if coverage(claim, sentence) < SUPPORT_THRESHOLD:
        return False
    if not numbers(claim) <= numbers(sentence):
        return False
    if _negated(claim) != _negated(sentence):
        return False
    # "training" in a claim often paraphrases "trained", so it is not required
    # to appear in the sentence. Splits, datasets, and model variants are.
    required = _setting_tokens(claim) - {"train", "training", "used", "uses", "reported"}
    if required and not required <= set(content_tokens(sentence)):
        return False
    missing_comparison = (_COMPARISON & set(content_tokens(claim))) - set(content_tokens(sentence))
    return not missing_comparison


def _conflicts(claim: str, sentences: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    related = [(sentence, chunk) for sentence, chunk in sentences if _related(claim, sentence)]
    hits = []
    for index, (left, left_chunk) in enumerate(related):
        for right, right_chunk in related[index + 1:]:
            if not _same_setting(left, right):
                continue
            number_clash = bool(numbers(left) and numbers(right) and numbers(left) != numbers(right))
            negation_clash = _negated(left) != _negated(right)
            if number_clash or negation_clash:
                for item in ((left, left_chunk), (right, right_chunk)):
                    if item not in hits:
                        hits.append(item)
    if _negated(claim):
        return hits
    for sentence, chunk in related:
        if _negated(sentence) and (sentence, chunk) not in hits:
            hits.append((sentence, chunk))
    return hits[:3]


def classify_claim(claim: str, chunks: list[dict]) -> dict:
    """Label one claim from the retrieved sentences."""
    sentences = _sentences(chunks)
    conflicts = _conflicts(claim, sentences)
    if conflicts:
        return {
            "status": CONFLICT,
            "evidence": [{"quote": sentence, "chunk": chunk} for sentence, chunk in conflicts],
        }

    direct = [
        (sentence, chunk) for sentence, chunk in sentences
        if _direct_sentence(claim, sentence)
    ]
    if direct:
        sentence, chunk = max(direct, key=lambda item: coverage(claim, item[0]))
        return {
            "status": DIRECT,
            "evidence": [{"quote": sentence, "chunk": chunk}],
        }

    combined = " ".join(sentence for sentence, _ in sentences)
    claim_numbers = numbers(claim)
    numbers_present = claim_numbers <= numbers(combined)
    if sentences and numbers_present and coverage(claim, combined) >= SUPPORT_THRESHOLD:
        evidence = []
        seen = set()
        ranked = sorted(sentences, key=lambda item: coverage(claim, item[0]), reverse=True)
        for sentence, chunk in ranked:
            if coverage(claim, sentence) <= 0:
                continue
            if sentence in seen:
                continue
            seen.add(sentence)
            evidence.append({"quote": sentence, "chunk": chunk})
            if len(evidence) == 3:
                break
        if evidence:
            return {"status": INFERENCE, "evidence": evidence}

    closest = max(sentences, key=lambda item: coverage(claim, item[0]), default=None)
    if closest and coverage(claim, closest[0]) > 0:
        return {
            "status": MISSING,
            "evidence": [{"quote": closest[0], "chunk": closest[1]}],
        }
    return {"status": MISSING, "evidence": []}


def best_evidence(claim: str, chunks: list[dict]) -> dict:
    """Pick the retrieved sentence that shares the most content words with the claim."""
    classified = classify_claim(claim, chunks)
    first = classified["evidence"][0] if classified["evidence"] else None
    return {
        "status": classified["status"],
        "quote": first["quote"] if first else "",
        "chunk": first["chunk"] if first else None,
        "score": coverage(claim, first["quote"]) if first else 0.0,
    }


def format_claim(claim: str, quote: str, chunk: dict | None, status: str) -> str:
    lines = [claim.strip(), "", "EVIDENCE", status, ""]
    if quote:
        lines.append(f"\"{quote.strip()}\"")
        lines.append("")
    if chunk is not None:
        lines.append(evidence_location(chunk))
    elif not quote:
        lines.append("No supporting passage was retrieved.")
    return "\n".join(lines).rstrip()


def render_claim(claim: str, classified: dict) -> str:
    lines = [claim.strip(), "", "EVIDENCE", classified["status"], ""]
    if not classified["evidence"]:
        lines.append("No supporting passage was retrieved.")
        return "\n".join(lines)
    for item in classified["evidence"]:
        lines.append(f"\"{item['quote'].strip()}\"")
        lines.append("")
        lines.append(evidence_location(item["chunk"]))
        lines.append("")
    return "\n".join(lines).rstrip()


def _abstains(answer: str) -> bool:
    lowered = (answer or "").lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def any_claim_supported(answer: str, chunks: list[dict]) -> bool:
    """True when at least one claim is stated, inferred, or in conflict.

    An answer whose claims are all missing from the retrieved text is not kept.
    """
    if _abstains(answer):
        return False
    sentences = split_sentences(answer)
    if not sentences:
        return False
    kept = {DIRECT, INFERENCE, CONFLICT}
    return any(classify_claim(sentence, chunks)["status"] in kept for sentence in sentences)


def attach_evidence(answer: str, chunks: list[dict]) -> str:
    """Turn each answer sentence into a claim with its own evidence block."""
    if not answer or _abstains(answer):
        return answer
    sentences = split_sentences(answer)
    if not sentences:
        return answer
    return "\n\n".join(render_claim(sentence, classify_claim(sentence, chunks)) for sentence in sentences)
