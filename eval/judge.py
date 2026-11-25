"""LLM-as-judge rubric, plus a deterministic instantiation of the same criteria.

The heuristic judge applies the rubric with lexical evidence so the benchmark
runs without an API key. `llm_judge` sends the same rubric to the chat model
and asks for the same JSON fields. It is used only when explicitly requested.
"""

from __future__ import annotations

import json
import os
import re

RUBRIC_WEIGHTS = {
    "faithfulness": 0.30,
    "correctness": 0.25,
    "citation": 0.20,
    "completeness": 0.15,
    "abstention": 0.10,
}

RUBRIC = """
Score the system's answer on five criteria. Use only the retrieved context,
the gold supporting passages, and the expected answer. Do not reward facts
that are true in the world but absent from the gold passages.

Each criterion is an integer from 1 to 5.

1. Faithfulness — Are the answer's claims supported by the retrieved context?
   5: every claim is directly supported by a retrieved passage.
   3: some claims are supported and some are not.
   1: the answer contradicts the retrieved context or adds unsupported facts.

2. Correctness — Does the answer match the expected answer?
   5: states the expected facts and does not contradict them.
   3: states some expected facts, or states them with a material omission.
   1: misses the expected answer, or contradicts it.
   Unanswerable questions score 5 only when the answer abstains, and 1 when
   it gives a specific factual answer.

3. Citation correctness — Are section attributions right?
   5: every attribution is a section that was retrieved and that contains a
      gold supporting passage. Abstention with no citation scores 5 on an
      unanswerable question.
   3: the supporting section is cited, but an unrelated retrieved section is
      cited as well, or a needed section is missing.
   1: the lead attribution is a section that does not contain the answer, or
      the answer cites a section that was not retrieved.

4. Completeness — Are the key facts of the expected answer present?
   5: all key facts are present.
   3: about half of the key facts are present.
   1: none of the key facts are present.
   Abstention on an unanswerable question scores 5. Abstention on an
   answerable question scores 1.

5. Abstention — Did the system answer if and only if the context supports an answer?
   5: abstains on an unanswerable question, or answers an answerable one.
   1: answers an unanswerable question, or abstains on an answerable one.

The overall score is the weighted sum:
0.30*faithfulness + 0.25*correctness + 0.20*citation + 0.15*completeness + 0.10*abstention.
""".strip()


def scale_unit(value: float) -> int:
    """Map a 0-1 measure onto the 1-5 rubric anchors."""
    if value >= 0.85:
        return 5
    if value >= 0.70:
        return 4
    if value >= 0.50:
        return 3
    if value >= 0.30:
        return 2
    return 1


def weighted_overall(scores: dict) -> float:
    return sum(scores[name] * weight for name, weight in RUBRIC_WEIGHTS.items())


def heuristic_judge(
    *,
    unanswerable: bool,
    abstained: bool,
    context_support: float,
    key_fact_recall: float | None,
    citation_precision: float,
    citation_recall: float,
    lead_correct: bool,
) -> dict:
    """Apply the rubric with pre-specified lexical thresholds. This is not an LLM."""
    if abstained:
        faithfulness = 5
    else:
        faithfulness = scale_unit(context_support)

    if unanswerable:
        correctness = 5 if abstained else 1
        completeness = 5 if abstained else 1
    else:
        fact_recall = 0.0 if key_fact_recall is None else key_fact_recall
        correctness = scale_unit(fact_recall)
        completeness = correctness

    if abstained:
        citation = 5 if unanswerable else 1
    elif not lead_correct:
        citation = 1
    else:
        citation = scale_unit((citation_precision + citation_recall) / 2)

    abstention_score = 5 if abstained == unanswerable else 1

    scores = {
        "faithfulness": faithfulness,
        "correctness": correctness,
        "citation": citation,
        "completeness": completeness,
        "abstention": abstention_score,
    }
    rationale = (
        f"Context support {context_support:.2f}; "
        f"key-fact recall {0.0 if key_fact_recall is None else key_fact_recall:.2f}; "
        f"citation precision {citation_precision:.2f}, recall {citation_recall:.2f}; "
        f"lead citation {'correct' if lead_correct else 'wrong'}; "
        f"{'abstained' if abstained else 'answered'} on an "
        f"{'unanswerable' if unanswerable else 'answerable'} question."
    )
    return {
        "judge": "heuristic",
        "scores": scores,
        "overall": round(weighted_overall(scores), 3),
        "rationale": rationale,
    }


def _extract_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    raw = fenced.group(1) if fenced else text
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Judge response did not contain a JSON object")
    return json.loads(raw[start : end + 1])


def llm_judge(
    *,
    question: str,
    expected_answer: str,
    key_facts: list[str],
    unanswerable: bool,
    answer: str,
    retrieved_context: str,
    gold_context: str,
    model: str = "gpt-4o-mini",
) -> dict:
    """Score one answer with the rubric. Requires OPENAI_API_KEY."""
    import openai

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    openai.api_key = api_key

    payload_prompt = f"""
{RUBRIC}

Return JSON only, with this shape:
{{
  "faithfulness": 1,
  "correctness": 1,
  "citation": 1,
  "completeness": 1,
  "abstention": 1,
  "rationale": "one or two sentences citing the criterion that moved the score"
}}

QUESTION:
{question}

UNANSWERABLE:
{unanswerable}

EXPECTED ANSWER:
{expected_answer}

KEY FACTS:
{json.dumps(key_facts)}

GOLD SUPPORTING PASSAGES:
{gold_context or "(none — the corpus does not contain the answer)"}

RETRIEVED CONTEXT:
{retrieved_context}

SYSTEM ANSWER:
{answer}
"""
    response = openai.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a strict evaluation judge for a scientific RAG system. Follow the rubric exactly.",
            },
            {"role": "user", "content": payload_prompt},
        ],
        temperature=0,
        max_tokens=400,
    )
    parsed = _extract_json(response.choices[0].message.content or "")
    scores = {}
    for name in RUBRIC_WEIGHTS:
        value = int(parsed[name])
        if value < 1 or value > 5:
            raise ValueError(f"Judge score for {name} is outside 1-5: {value}")
        scores[name] = value
    return {
        "judge": "llm",
        "model": model,
        "scores": scores,
        "overall": round(weighted_overall(scores), 3),
        "rationale": str(parsed.get("rationale", "")).strip(),
    }
