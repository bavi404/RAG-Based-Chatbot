"""Run the retrieval and answer evaluation and write the report.

Usage, from the repository root:

    python -m eval.run_eval
    python -m eval.run_eval --llm-judge
    python -m eval.run_eval --llm-answers --llm-judge
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.answerer import ANSWER_K, allocate_sentences, extractive_answer, llm_answer
from eval.checks import citation_report, key_fact_recall, support_rate, unsupported_answer
from eval.dataset import PAPERS, PASSAGES, QUESTIONS, passages_by_id
from eval.judge import RUBRIC, heuristic_judge, llm_judge
from eval.metrics import (
    first_relevant_rank,
    mean,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from eval.pipelines import SYSTEMS, HybridRetriever, SemanticRetriever, TfidfRetriever, to_chunks, weights_for
from src.hierarchy import chunks_from_passages, collapse_parents
from src.ranking import promote_same_paper
from src.rerank import RERANK_POOL, CROSS_ENCODER_MODEL, rerank
from eval.report import write_report

KS = (1, 3, 5)


def export_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    lookup = passages_by_id()
    with (data_dir / "passages.jsonl").open("w", encoding="utf-8") as handle:
        for passage in PASSAGES:
            handle.write(json.dumps(passage, ensure_ascii=False) + "\n")
    with (data_dir / "questions.jsonl").open("w", encoding="utf-8") as handle:
        for question in QUESTIONS:
            row = dict(question)
            row["supporting_passages"] = [
                {
                    "passage_id": lookup[passage_id]["passage_id"],
                    "section": lookup[passage_id]["section"],
                    "title": lookup[passage_id]["title"],
                    "authors": lookup[passage_id]["authors"],
                    "year": lookup[passage_id]["year"],
                    "text": lookup[passage_id]["text"],
                }
                for passage_id in question["gold_passage_ids"]
            ]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def assert_matches_app(hybrid: HybridRetriever, questions: list[dict]) -> int:
    mismatches = []
    for question in questions:
        ranked_ids = [chunk["passage_id"] for chunk, _ in hybrid.rank(question["question"])][:ANSWER_K]
        app_ids = hybrid.semantic.app_top_k_ids(question["question"], ANSWER_K)
        if ranked_ids != app_ids:
            mismatches.append({
                "id": question["id"],
                "ranked": ranked_ids,
                "app": app_ids,
            })
    if mismatches:
        preview = json.dumps(mismatches[:2], indent=2)
        raise RuntimeError(
            "Hybrid ranking does not match src.embedding_utils.get_top_k_chunks.\n" + preview
        )
    return len(questions)


def _context_block(chunks: list[dict], scores: list[float], weights: np.ndarray) -> str:
    blocks = []
    for chunk, score, weight in zip(chunks, scores, weights):
        blocks.append(
            f"[{chunk['section']} | score={score:.3f} | weight={weight:.3f}]\n{chunk['text']}"
        )
    return "\n\n".join(blocks)


def _gold_block(question: dict, lookup: dict) -> str:
    blocks = []
    for passage_id in question["gold_passage_ids"]:
        passage = lookup[passage_id]
        blocks.append(f"[{passage['section']} | {passage_id}]\n{passage['text']}")
    return "\n\n".join(blocks)


def score_question(question: dict, ranking, weighting: str, lookup: dict, answer_mode: str, judge_mode: str) -> dict:
    top = ranking[:ANSWER_K]
    chunks = [chunk for chunk, _ in top]
    scores = [score for _, score in top]
    weights = weights_for(weighting, len(chunks), scores=scores)
    if answer_mode == "llm":
        generated = llm_answer(chunks, weights, question["question"], weighting=weighting)
        # The model returns one block of text. Score that text as a single claim.
        claim_sentences = [generated["answer"]] if not generated["abstained"] else []
    else:
        generated = extractive_answer(chunks, weights, question["question"])
        claim_sentences = [item["text"] for item in generated["sentences"]]

    retrieved_ids = [chunk["passage_id"] for chunk, _ in ranking]
    relevant = question["gold_passage_ids"]
    gold_passages = [lookup[passage_id] for passage_id in relevant]
    gold_sections = [f"{passage['section']} | {passage['title']}" for passage in gold_passages]
    retrieved_sections = [f"{chunk['section']} | {chunk['title']}" for chunk in chunks]
    unanswerable = question["category"] == "unanswerable"

    context_support = 1.0 if generated["abstained"] else support_rate(claim_sentences, chunks)
    source_support = 1.0 if generated["abstained"] else support_rate(claim_sentences, gold_passages)
    gold_ids = set(relevant)
    gold_weight_mass = None
    if gold_ids:
        gold_weight_mass = float(sum(
            weight for chunk, weight in zip(chunks, weights) if chunk["passage_id"] in gold_ids
        ))
    facts = key_fact_recall(generated["answer"], question["key_facts"])
    citations = citation_report(
        generated["cited_sections"],
        gold_sections,
        retrieved_sections,
        unanswerable=unanswerable,
        abstained=generated["abstained"],
    )
    unsupported = unsupported_answer(
        unanswerable=unanswerable,
        abstained=generated["abstained"],
        source_support=source_support,
    )
    if judge_mode == "llm":
        judged = llm_judge(
            question=question["question"],
            expected_answer=question["expected_answer"],
            key_facts=question["key_facts"],
            unanswerable=unanswerable,
            answer=generated["answer"],
            retrieved_context=_context_block(chunks, scores, weights),
            gold_context=_gold_block(question, lookup),
        )
    else:
        judged = heuristic_judge(
            unanswerable=unanswerable,
            abstained=generated["abstained"],
            context_support=context_support,
            key_fact_recall=facts,
            citation_precision=citations["precision"],
            citation_recall=citations["recall"],
            lead_correct=citations["lead_correct"],
        )

    return {
        "retrieved_top": [
            {
                "rank": rank,
                "passage_id": chunk["passage_id"],
                "section": chunk["section"],
                "title": chunk["title"],
                "paper_id": chunk["paper_id"],
                "score": round(score, 4),
            }
            for rank, (chunk, score) in enumerate(top, start=1)
        ],
        "precision": {str(k): precision_at_k(retrieved_ids, relevant, k) for k in KS},
        "recall": {str(k): recall_at_k(retrieved_ids, relevant, k) for k in KS},
        "mrr_at_5": reciprocal_rank(retrieved_ids, relevant, k=5),
        "mrr_full": reciprocal_rank(retrieved_ids, relevant, k=None),
        "first_relevant_rank": first_relevant_rank(retrieved_ids, relevant),
        "answer": generated["answer"],
        "cited_sections": generated["cited_sections"],
        "abstained": generated["abstained"],
        "context_support": context_support,
        "source_support": source_support,
        "gold_weight_mass": gold_weight_mass,
        "key_fact_recall": facts,
        "citation_precision": citations["precision"],
        "citation_recall": citations["recall"],
        "lead_correct": citations["lead_correct"],
        "citation_failure": citations["failure"],
        "citation_failure_reason": citations["failure_reason"],
        "unsupported": unsupported,
        "weights": [round(float(value), 4) for value in weights],
        "judge": judged,
    }


def _average(rows: list[dict], key: str):
    return mean(row[key] for row in rows)


def _nested_average(rows: list[dict], outer: str, inner: str):
    return mean(row[outer][inner] for row in rows)


def summarize(system_rows: list[dict], questions: list[dict]) -> dict:
    paired = list(zip(questions, system_rows))
    answerable = [row for question, row in paired if question["category"] != "unanswerable"]
    unanswerable = [row for question, row in paired if question["category"] == "unanswerable"]

    def pack(rows: list[dict], *, include_retrieval: bool) -> dict:
        packed = {
            "n": len(rows),
            "context_support": _average(rows, "context_support"),
            "source_support": _average(rows, "source_support"),
            "gold_weight_mass": _average(rows, "gold_weight_mass"),
            "key_fact_recall": _average(rows, "key_fact_recall"),
            "citation_precision": _average(rows, "citation_precision"),
            "citation_recall": _average(rows, "citation_recall"),
            "lead_correct_rate": mean(1.0 if row["lead_correct"] else 0.0 for row in rows),
            "unsupported_rate": mean(1.0 if row["unsupported"] else 0.0 for row in rows),
            "citation_failure_rate": mean(1.0 if row["citation_failure"] else 0.0 for row in rows),
            "abstention_rate": mean(1.0 if row["abstained"] else 0.0 for row in rows),
            "judge_overall": mean(row["judge"]["overall"] for row in rows),
        }
        for criterion in ("faithfulness", "correctness", "citation", "completeness", "abstention"):
            packed[f"judge_{criterion}"] = mean(row["judge"]["scores"][criterion] for row in rows)
        if include_retrieval:
            for k in KS:
                packed[f"precision@{k}"] = _nested_average(rows, "precision", str(k))
                packed[f"recall@{k}"] = _nested_average(rows, "recall", str(k))
            packed["mrr@5"] = _average(rows, "mrr_at_5")
            packed["mrr_full"] = _average(rows, "mrr_full")
            packed["hit_rate@1"] = mean(
                1.0 if row["first_relevant_rank"] == 1 else 0.0 for row in rows
            )
            packed["hit_rate@5"] = mean(
                1.0 if row["first_relevant_rank"] is not None and row["first_relevant_rank"] <= 5 else 0.0
                for row in rows
            )
        return packed

    by_category = {}
    grouped = defaultdict(list)
    for question, row in paired:
        grouped[question["category"]].append(row)
    for category, rows in grouped.items():
        by_category[category] = pack(rows, include_retrieval=category != "unanswerable")

    return {
        "answerable": pack(answerable, include_retrieval=True),
        "unanswerable": pack(unanswerable, include_retrieval=False),
        "all": pack(system_rows, include_retrieval=False),
        "by_category": by_category,
    }


def select_examples(questions: list[dict], by_system: dict) -> dict:
    def row(system_id: str, index: int) -> dict:
        return by_system[system_id][index]

    successes = []
    fallback = []
    for index, question in enumerate(questions):
        if question["category"] == "unanswerable":
            continue
        hybrid_rank = row("hybrid", index)["first_relevant_rank"]
        previous_rank = row("rank_reweighted", index)["first_relevant_rank"]
        original_rank = row("original", index)["first_relevant_rank"]
        if hybrid_rank != 1:
            continue
        if previous_rank is None or previous_rank > 1:
            successes.append((previous_rank or 999, index))
        elif original_rank is None or original_rank > 1:
            fallback.append((original_rank or 999, index))
    successes.sort(key=lambda item: (-item[0], questions[item[1]]["id"]))
    fallback.sort(key=lambda item: (-item[0], questions[item[1]]["id"]))
    successes = successes or fallback

    unsupported = []
    abstained = []
    for index, question in enumerate(questions):
        current = row("hybrid", index)
        if question["category"] != "unanswerable":
            continue
        near = 0 if question.get("near_miss_passage_ids") else 1
        if current["unsupported"]:
            unsupported.append((near, index))
        elif current["abstained"]:
            abstained.append((near, index))
    unsupported.sort()
    abstained.sort()

    citation_failures = []
    for index, question in enumerate(questions):
        original = row("original", index)
        current = row("hybrid", index)
        if question["category"] == "unanswerable":
            continue
        if original["citation_failure"] and not current["citation_failure"]:
            citation_failures.append(index)
        elif original["citation_failure"] and current["citation_failure"]:
            citation_failures.append(index)

    # Prefer contrasts, and keep a stable unique order.
    contrast = []
    shared = []
    for index in citation_failures:
        original = row("original", index)
        current = row("hybrid", index)
        if original["citation_failure"] and not current["citation_failure"]:
            contrast.append(index)
        else:
            shared.append(index)

    rank_hurt = []
    hybrid_hurt = []
    for index, question in enumerate(questions):
        if question["category"] == "unanswerable":
            continue
        semantic_rank = row("rank_reweighted", index)["first_relevant_rank"]
        if semantic_rank is not None and semantic_rank >= 5:
            if row("rank_reweighted", index)["source_support"] < row("semantic_equal", index)["source_support"]:
                rank_hurt.append(index)
        previous = row("rank_reweighted", index)["first_relevant_rank"]
        current = row("hybrid", index)["first_relevant_rank"]
        previous_key = previous if previous is not None else 999
        current_key = current if current is not None else 999
        if current_key > previous_key and row("hybrid", index)["source_support"] < row("rank_reweighted", index)["source_support"]:
            hybrid_hurt.append((current_key - previous_key, index))
    hybrid_hurt.sort(key=lambda item: (-item[0], questions[item[1]]["id"]))

    rerank_gains = []
    rerank_hurt = []
    for index, question in enumerate(questions):
        if question["category"] == "unanswerable":
            continue
        previous = row("rank_reweighted", index)["first_relevant_rank"]
        current = row("cross_encoder", index)["first_relevant_rank"]
        previous_key = previous if previous is not None else 999
        current_key = current if current is not None else 999
        if current_key < previous_key:
            rerank_gains.append((previous_key - current_key, index))
        elif current_key > previous_key and row("cross_encoder", index)["source_support"] < row("rank_reweighted", index)["source_support"]:
            rerank_hurt.append((current_key - previous_key, index))
    rerank_gains.sort(key=lambda item: (-item[0], questions[item[1]]["id"]))
    rerank_hurt.sort(key=lambda item: (-item[0], questions[item[1]]["id"]))

    def take(indexes, limit):
        chosen = []
        seen = set()
        for index in indexes:
            question_id = questions[index]["id"]
            if question_id in seen:
                continue
            seen.add(question_id)
            chosen.append(index)
            if len(chosen) >= limit:
                break
        return chosen

    return {
        "successful_retrieval": take([index for _, index in successes], 2),
        "unsupported_answers": take([index for _, index in unsupported], 2),
        "correct_abstentions": take([index for _, index in abstained], 2),
        "citation_failures": take(contrast + shared, 2),
        "rank_reweighting_hurt": take(rank_hurt, 1),
        "hybrid_hurt": take([index for _, index in hybrid_hurt], 1),
        "rerank_gains": take([index for _, index in rerank_gains], 2),
        "rerank_hurt": take([index for _, index in rerank_hurt], 1),
    }


def run(answer_mode: str, judge_mode: str) -> dict:
    lookup = passages_by_id()
    chunks = to_chunks(PASSAGES)
    print("Fitting TF-IDF retriever...")
    tfidf = TfidfRetriever(chunks)
    print("Loading sentence-transformer and building the FAISS index...")
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(semantic)
    print("Checking that hybrid ranking matches get_top_k_chunks...")
    checked = assert_matches_app(hybrid, QUESTIONS)
    print(f"Integrity check passed on {checked} queries.")

    semantic_rankings = [semantic.rank(question["question"]) for question in QUESTIONS]
    promoted_rankings = [
        promote_same_paper(ranking, k=ANSWER_K) for ranking in semantic_rankings
    ]
    print(f"Reranking the top {RERANK_POOL} candidates with {CROSS_ENCODER_MODEL}...")
    print("Indexing sentence chunks for hierarchical retrieval...")
    hierarchical = HybridRetriever(SemanticRetriever(chunks_from_passages(PASSAGES)))
    rankings = {
        "tfidf": [tfidf.rank(question["question"]) for question in QUESTIONS],
        "semantic": semantic_rankings,
        "semantic_promoted": promoted_rankings,
        "hybrid": [hybrid.rank(question["question"]) for question in QUESTIONS],
        "cross_encoder": [
            rerank(question["question"], ranking, pool=RERANK_POOL)
            for question, ranking in zip(QUESTIONS, promoted_rankings)
        ],
        "hierarchical": [
            collapse_parents(hierarchical.rank(question["question"]))
            for question in QUESTIONS
        ],
    }
    by_system = {}
    for system in SYSTEMS:
        print(f"Scoring {system['id']}...")
        rows = []
        for question, ranking in zip(QUESTIONS, rankings[system["retriever"]]):
            rows.append(score_question(
                question, ranking, system["weighting"], lookup, answer_mode, judge_mode
            ))
        by_system[system["id"]] = rows

    questions_out = []
    for index, question in enumerate(QUESTIONS):
        questions_out.append({
            "id": question["id"],
            "paper_id": question["paper_id"],
            "category": question["category"],
            "question": question["question"],
            "expected_answer": question["expected_answer"],
            "gold_passage_ids": question["gold_passage_ids"],
            "key_facts": question["key_facts"],
            "near_miss_passage_ids": question.get("near_miss_passage_ids", []),
            "systems": {
                system["id"]: by_system[system["id"]][index]
                for system in SYSTEMS
            },
        })

    equal = weights_for("equal", ANSWER_K)
    rank_rows = [row["weights"] for row in by_system["rank_reweighted"]]
    hybrid_rows = [row["weights"] for row in by_system["hybrid"]]
    cross_rows = [row["weights"] for row in by_system["cross_encoder"]]
    hierarchical_rows = [row["weights"] for row in by_system["hierarchical"]]
    rank = np.mean(np.asarray(rank_rows, dtype=float), axis=0)
    hybrid_weights = np.mean(np.asarray(hybrid_rows, dtype=float), axis=0)
    cross_weights = np.mean(np.asarray(cross_rows, dtype=float), axis=0)
    hierarchical_weights = np.mean(np.asarray(hierarchical_rows, dtype=float), axis=0)
    weight_preview = {
        "equal": [round(float(value), 4) for value in equal],
        "rank": [round(float(value), 4) for value in rank],
        "hybrid": [round(float(value), 4) for value in hybrid_weights],
        "cross_encoder": [round(float(value), 4) for value in cross_weights],
        "hierarchical": [round(float(value), 4) for value in hierarchical_weights],
    }
    sentence_allocation = {
        "equal": allocate_sentences(equal, ANSWER_K),
        "rank": allocate_sentences(rank, ANSWER_K),
        "hybrid": allocate_sentences(hybrid_weights, ANSWER_K),
        "cross_encoder": allocate_sentences(cross_weights, ANSWER_K),
    }
    return {
        "date": date.today().isoformat(),
        "answer_mode": answer_mode,
        "judge_mode": judge_mode,
        "rubric": RUBRIC,
        "n_questions": len(QUESTIONS),
        "n_passages": len(PASSAGES),
        "n_papers": len(PAPERS),
        "answer_k": ANSWER_K,
        "rerank_pool": RERANK_POOL,
        "cross_encoder_model": CROSS_ENCODER_MODEL,
        "integrity_checks": checked,
        "weights": weight_preview,
        "sentence_allocation": sentence_allocation,
        "systems": [
            {
                "id": system["id"],
                "label": system["label"],
                "summary": summarize(by_system[system["id"]], QUESTIONS),
            }
            for system in SYSTEMS
        ],
        "examples": select_examples(QUESTIONS, by_system),
        "questions": questions_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the scientific-paper RAG pipelines.")
    parser.add_argument(
        "--llm-answers",
        action="store_true",
        help="Generate answers with gpt-4o-mini instead of the extractive reader.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Score answers with gpt-4o-mini using the written rubric.",
    )
    args = parser.parse_args()
    if (args.llm_answers or args.llm_judge) and not __import__("os").getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required for --llm-answers or --llm-judge.")

    export_dataset(ROOT / "eval" / "data")
    results = run(
        answer_mode="llm" if args.llm_answers else "extractive",
        judge_mode="llm" if args.llm_judge else "heuristic",
    )
    results_dir = ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        key: value
        for key, value in results.items()
        if key != "questions"
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (results_dir / "per_question.jsonl").open("w", encoding="utf-8") as handle:
        for question in results["questions"]:
            handle.write(json.dumps(question, ensure_ascii=False) + "\n")
    report_path = ROOT / "EVALUATION_REPORT.md"
    write_report(report_path, results, passages_by_id())
    by_id = {system["id"]: system for system in results["systems"]}
    rank = by_id["rank_reweighted"]["summary"]["answerable"]
    cross = by_id["cross_encoder"]["summary"]["answerable"]
    hierarchical = by_id["hierarchical"]["summary"]["answerable"]
    print(f"Wrote {report_path}")
    print(
        "Answerable Recall@5  rank-reweighted={rank:.3f}  cross-encoder={cross:.3f}".format(
            rank=rank["recall@5"], cross=cross["recall@5"]
        )
    )
    print(
        "Answerable MRR@5     rank-reweighted={rank:.3f}  cross-encoder={cross:.3f}".format(
            rank=rank["mrr@5"], cross=cross["mrr@5"]
        )
    )
    print(
        "Hierarchical Recall@5={rec:.3f}  MRR@5={mrr:.3f}  source faithfulness={src:.3f}".format(
            rec=hierarchical["recall@5"],
            mrr=hierarchical["mrr@5"],
            src=hierarchical["source_support"],
        )
    )


if __name__ == "__main__":
    main()
