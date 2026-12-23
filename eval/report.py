"""Render EVALUATION_REPORT.md from a completed evaluation run."""

from __future__ import annotations

from pathlib import Path


def _rank_label(rank) -> str:
    if rank is None:
        return "not in the list"
    return str(rank)


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _pct(value) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}%"


def _snippet(text: str, limit: int = 420) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _retrieval_reading(results: dict) -> str:
    systems = _system_map(results)
    original = systems["original"]["summary"]["answerable"]
    rank = systems["rank_reweighted"]["summary"]["answerable"]
    hybrid = systems["hybrid"]["summary"]["answerable"]
    cross = systems["cross_encoder"]["summary"]["answerable"]
    hierarchical = systems["hierarchical"]["summary"]["answerable"]
    return (
        f"On this run, rank reweighting moves MRR@5 from {_fmt(original['mrr@5'])} "
        f"to {_fmt(rank['mrr@5'])} and Recall@5 from {_fmt(original['recall@5'])} to "
        f"{_fmt(rank['recall@5'])}. Hybrid search reaches MRR@5 {_fmt(hybrid['mrr@5'])} "
        f"and Recall@5 {_fmt(hybrid['recall@5'])}. "
        f"The cross-encoder reranks the top {results['rerank_pool']} passages of the "
        f"rank-reweighted list. It reaches Recall@5 {_fmt(cross['recall@5'])}, "
        f"MRR@5 {_fmt(cross['mrr@5'])}, and hit rate@1 {_pct(cross['hit_rate@1'])}, "
        f"against {_fmt(rank['recall@5'])}, {_fmt(rank['mrr@5'])}, and {_pct(rank['hit_rate@1'])} "
        f"for rank reweighting. "
        f"Hierarchical retrieval indexes sentences and answers from the surrounding "
        f"subsection. Parent-section Recall@5 is {_fmt(hierarchical['recall@5'])} and "
        f"MRR@5 is {_fmt(hierarchical['mrr@5'])}. Source faithfulness is "
        f"{_fmt(hierarchical['source_support'])}, against {_fmt(hybrid['source_support'])} "
        f"when the whole retrieved section is passed to the same reader."
    )


def _system_map(results: dict) -> dict:
    return {system["id"]: system for system in results["systems"]}


def _metric_table(results: dict, scope: str, columns: list[tuple[str, str]]) -> str:
    systems = results["systems"]
    header = "| Metric | " + " | ".join(system["label"] for system in systems) + " |"
    rule = "| --- | " + " | ".join("---" for _ in systems) + " |"
    lines = [header, rule]
    for key, label in columns:
        cells = []
        for system in systems:
            value = system["summary"][scope][key]
            cells.append(_pct(value) if key.endswith("rate") or key.startswith("hit_rate") else _fmt(value))
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _lookup_passage(lookup: dict, passage_id: str) -> dict:
    return lookup[passage_id]


def _hit_lines(question: dict, system_id: str, lookup: dict, n: int = 3) -> list[str]:
    lines = []
    gold = set(question["gold_passage_ids"])
    for hit in question["systems"][system_id]["retrieved_top"][:n]:
        passage = lookup[hit["passage_id"]]
        marker = "relevant" if hit["passage_id"] in gold else "not relevant"
        lines.append(
            f"- Rank {hit['rank']} ({marker}, score {_fmt(hit['score'], 3)}), "
            f"{hit['title']} / {hit['section']}: {_snippet(passage['text'], 280)}"
        )
    return lines


def write_report(path: Path, results: dict, lookup: dict) -> None:
    answer_mode = results["answer_mode"]
    judge_mode = results["judge_mode"]
    reader = (
        "gpt-4o-mini, with the rank-weighted prompt or the equal-weight prompt"
        if answer_mode == "llm"
        else "a deterministic extractive reader that keeps query-overlapping sentences, abstains when the paper does not state the answer, and spends a 5-sentence budget in proportion to chunk weight"
    )
    judge = (
        "gpt-4o-mini, temperature 0, using the rubric below"
        if judge_mode == "llm"
        else "the heuristic instantiation of the rubric (lexical thresholds, no API call)"
    )
    rank_weights = ", ".join(f"{value:.1%}" for value in results["weights"]["rank"])
    hybrid_weights = ", ".join(f"{value:.1%}" for value in results["weights"]["hybrid"])
    cross_weights = ", ".join(f"{value:.1%}" for value in results["weights"]["cross_encoder"])
    hierarchical_weights = ", ".join(f"{value:.1%}" for value in results["weights"]["hierarchical"])
    equal_weights = ", ".join(f"{value:.1%}" for value in results["weights"]["equal"])
    rank_counts = results["sentence_allocation"]["rank"]
    equal_counts = results["sentence_allocation"]["equal"]
    rank_budget = ", ".join(str(count) for count in rank_counts)
    equal_budget = ", ".join(str(count) for count in equal_counts)
    if rank_counts[0] == equal_counts[0] and rank_counts[-1] < equal_counts[-1]:
        budget_comment = (
            "At this budget the integer allocation drops the tail and does not "
            "give the first chunk an extra sentence."
        )
    elif rank_counts[0] > equal_counts[0]:
        budget_comment = (
            "At this budget the first chunk receives more sentences than under equal weights."
        )
    else:
        budget_comment = "The integer allocation is the largest-remainder result for these weights."

    retrieval_columns = [
        ("precision@1", "Precision@1"),
        ("precision@3", "Precision@3"),
        ("precision@5", "Precision@5"),
        ("recall@1", "Recall@1"),
        ("recall@3", "Recall@3"),
        ("recall@5", "Recall@5"),
        ("mrr@5", "MRR@5"),
        ("mrr_full", "MRR (full ranking)"),
        ("hit_rate@1", "Hit rate@1"),
        ("hit_rate@5", "Hit rate@5"),
    ]
    answer_columns = [
        ("gold_weight_mass", "Gold weight mass in top 5"),
        ("context_support", "Context faithfulness"),
        ("source_support", "Source faithfulness"),
        ("key_fact_recall", "Key-fact recall"),
        ("citation_precision", "Citation precision"),
        ("citation_recall", "Citation recall"),
        ("lead_correct_rate", "Lead-citation accuracy"),
        ("unsupported_rate", "Unsupported-answer rate"),
        ("citation_failure_rate", "Citation-failure rate"),
        ("abstention_rate", "Abstention rate"),
        ("judge_overall", "Judge overall (1-5)"),
        ("judge_faithfulness", "Judge faithfulness (1-5)"),
        ("judge_correctness", "Judge correctness (1-5)"),
        ("judge_citation", "Judge citation (1-5)"),
        ("judge_completeness", "Judge completeness (1-5)"),
        ("judge_abstention", "Judge abstention (1-5)"),
    ]

    category_order = ["lexical", "paraphrase", "numeric", "multi", "unanswerable"]
    category_lines = [
        "| Category | n | Rank-reweighted Recall@5 | Cross-encoder Recall@5 | Rank-reweighted MRR@5 | Cross-encoder MRR@5 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    systems = _system_map(results)
    for category in category_order:
        current = systems["rank_reweighted"]["summary"]["by_category"][category]
        cross = systems["cross_encoder"]["summary"]["by_category"][category]
        if category == "unanswerable":
            category_lines.append(
                f"| {category} | {current['n']} | n/a | n/a | n/a | n/a |"
            )
        else:
            category_lines.append(
                "| {cat} | {n} | {crec} | {xrec} | {cmrr} | {xmrr} |".format(
                    cat=category,
                    n=current["n"],
                    crec=_fmt(current["recall@5"]),
                    xrec=_fmt(cross["recall@5"]),
                    cmrr=_fmt(current["mrr@5"]),
                    xmrr=_fmt(cross["mrr@5"]),
                )
            )

    sections = [
        "# Evaluation report: scientific-paper RAG",
        "",
        f"Generated on {results['date']} by `python -m eval.run_eval`. "
        "Figures in this file come from that run. They replace the informal "
        "before/after percentages in `COMPARISON.md` and `IMPROVEMENTS.md`, "
        "which were not produced by this harness.",
        "",
        "## What was measured",
        "",
        f"The benchmark has {results['n_questions']} questions over "
        f"{results['n_passages']} passages from {results['n_papers']} papers. "
        "Each passage is an original condensed summary of a published section, "
        "not a verbatim extract, and it records the paper it summarizes. "
        "Gold passage ids are the passages that state the answer. Eight "
        "questions are unanswerable on purpose: the corpus does not contain "
        "the requested fact, including near misses such as English-to-Czech "
        "BLEU when only English-to-German is stated.",
        "",
        "Questions, expected answers, and the supporting passages are in "
        "`eval/data/questions.jsonl`. The passage corpus is `eval/data/passages.jsonl`.",
        "",
        "Retrieval runs over the full library. A single-paper index of five "
        "sections would make Recall@5 trivial, because the system would return "
        "every section. The library setting is stricter than the one-PDF app "
        "and is the setting in which Precision@K and MRR can move.",
        "",
        f"The hybrid ranked lists were checked against `get_top_k_chunks` "
        f"on all {results['integrity_checks']} questions before scoring.",
        "",
        "## Systems",
        "",
        "Six systems are scored. Hybrid is the retriever the app uses. "
        "The cross-encoder is the comparison against rank reweighting: it "
        f"reranks the top {results['rerank_pool']} candidates from that same "
        f"promoted dense list with `{results['cross_encoder_model']}`. "
        "Hierarchical retrieval is separate: sentences are indexed, and the "
        "answer is read from the subsection around the matched sentence.",
        "",
        "| System | Retriever | Weights on the top 5 chunks |",
        "| --- | --- | --- |",
        f"| Original | TF-IDF unigrams and bigrams, cosine similarity | Equal: {equal_weights} |",
        "| Semantic, equal weights | all-MiniLM-L6-v2, FAISS inner product | Equal |",
        f"| Rank-reweighted | Semantic index, then same-paper promotion on the dense scores | Score-aware rank decay, mean weights {rank_weights} |",
        f"| Hybrid | Dense index with same-paper promotion, plus BM25, fused with reciprocal rank fusion | Score-aware rank decay, mean weights {hybrid_weights} |",
        f"| Cross-encoder | Top {results['rerank_pool']} of the rank-reweighted list, rescored by the question-chunk cross-encoder | Score-aware rank decay on the cross-encoder scores, mean weights {cross_weights} |",
        f"| Hierarchical | Sentences inside each section, collapsed back to the parent section | Score-aware rank decay, mean weights {hierarchical_weights}. The reader sees the subsection, not only the sentence |",
        "",
        "BM25 is Okapi with k1=1.5 and b=0.75. Tokens keep hyphenated and "
        "dotted forms, so `GPT-3`, `28.4`, and `CIFAR-100` stay intact. "
        "Same-paper promotion runs on the dense scores first, using the same "
        "margin as the rank-reweighted system. Reciprocal rank fusion then "
        "scores a chunk as the sum of `1 / (60 + rank)` over that promoted "
        "dense list and the BM25 list. A chunk with no lexical overlap gets "
        "only its dense term. "
        "Rank weights are `exp(-0.3 * (rank - 1))` multiplied by the retrieval "
        "score, then normalized. Flat scores fall back to rank decay alone. "
        "The mean weights above are from this run. "
        f"With a budget of 5, largest-remainder apportionment gives the equal "
        f"system [{equal_budget}] sentences and the rank-reweighted system "
        f"[{rank_budget}] sentences. {budget_comment}",
        "",
        f"Answers in this run were produced by {reader}. "
        f"Judgments were produced by {judge}.",
        "",
        "## Metric definitions",
        "",
        "- **Precision@K** is the fraction of the K retrieved passages that are in the gold set. The denominator is K.",
        "- **Recall@K** is the fraction of gold passages that appear in the top K.",
        "- **MRR@5** is the mean of `1 / rank` of the first gold passage, and 0 when the first gold passage is outside the top 5. **MRR (full ranking)** uses the same definition with no cutoff.",
        "- **Gold weight mass** is the sum of top-5 weights on passages that are in the gold set. Equal weights give each retrieved passage 0.2. Rank weights give the first passage about a third of the mass.",
        "- **Context faithfulness** is the fraction of answer sentences whose content words are at least 50% covered by some retrieved passage.",
        "- **Source faithfulness** uses the same test against gold passages only. A sentence copied from the wrong paper can be faithful to the retrieved context and still fail this check.",
        "- **Key-fact recall** is the fraction of the question's required strings that appear in the answer. It is averaged on answerable questions only.",
        "- **Citation precision** is the fraction of cited sections that are gold sections. **Citation recall** is the fraction of gold sections that are cited.",
        "- **Lead-citation accuracy** asks whether the first cited section is a gold section.",
        "- An **unsupported answer** is a non-abstention whose source faithfulness is below 0.5, or any specific answer to an unanswerable question.",
        "- A **citation failure** is a lead citation that is not a gold section, a citation of a section that was not retrieved, a missing citation on an answerable question, or any citation on an unanswerable question.",
        "",
        "Unanswerable questions are left out of the retrieval averages. Precision and recall are undefined when the relevant set is empty.",
        "",
        "## Judge rubric",
        "",
        "The judge scores five criteria from 1 to 5. The overall score is "
        "`0.30 * faithfulness + 0.25 * correctness + 0.20 * citation + "
        "0.15 * completeness + 0.10 * abstention`.",
        "",
        "```",
        results["rubric"],
        "```",
        "",
        "The heuristic judge maps the lexical rates onto those anchors: "
        "at least 0.85 maps to 5, 0.70 to 4, 0.50 to 3, 0.30 to 2, and below "
        "that to 1. A wrong lead citation scores 1 on citation. Answering an "
        "unanswerable question scores 1 on correctness and abstention. "
        "Context faithfulness can still be high in that case, because the "
        "reader quoted a retrieved passage. That split is intentional: "
        "faithfulness to the wrong passage is not the same error as inventing "
        "a sentence that the retrieval never returned.",
        "",
        "Run `python -m eval.run_eval --llm-judge` to replace the heuristic "
        "scores with `gpt-4o-mini` judgments under this same rubric. Add "
        "`--llm-answers` to generate the answers with the model as well. "
        "Both flags require `OPENAI_API_KEY`.",
        "",
        "## Retrieval results",
        "",
        "Averages over the answerable questions.",
        "",
        _metric_table(results, "answerable", retrieval_columns),
        "",
        "Recall@5 and MRR@5 by question category, for rank reweighting and the "
        "cross-encoder that reranks its candidate pool. Paraphrase questions "
        "are the ones written to avoid the passage's distinctive tokens.",
        "",
        "\n".join(category_lines),
        "",
        _retrieval_reading(results),
        "",
        "## Answer and citation results",
        "",
        "Answerable questions. Key-fact recall is the direct check against the expected facts. "
        "Context faithfulness stays high when the reader only quotes retrieved text. "
        "The unsupported-answer rate then means most of those quotes are not from a gold passage. "
        "Citations are scored as section plus paper, so a Results section from the wrong paper does not count as a match.",
        "",
        _metric_table(results, "answerable", answer_columns),
        "",
        "Unanswerable questions. The correct behavior is abstention. "
        "The reader is shared, so an abstention difference is not by itself "
        "a retrieval improvement.",
        "",
        _metric_table(results, "unanswerable", [
            column for column in answer_columns
            if column[0] not in {"key_fact_recall", "gold_weight_mass"}
        ]),
        "",
        "## Examples",
        "",
    ]

    sections.extend(_success_examples(results, lookup))
    sections.extend(_abstention_examples(results, lookup))
    sections.extend(_unsupported_examples(results, lookup))
    sections.extend(_citation_examples(results, lookup))
    sections.extend(_hurt_examples(results, lookup))
    sections.extend(_hybrid_hurt_examples(results, lookup))
    sections.extend(_rerank_examples(results, lookup))

    sections.extend([
        "## How to read the comparison",
        "",
        "Use the retrieval table to separate TF-IDF, dense search, same-paper "
        "promotion, and hybrid fusion. Semantic-equal does not promote. "
        "Rank-reweighted promotes on the dense scores. Hybrid starts from that "
        "promoted list and fuses it with BM25, so a gain that rank-reweighted "
        "does not share comes from the lexical list. The cross-encoder row "
        "uses the rank-reweighted order as its candidate pool, so a gain that "
        "appears only on that row comes from reranking, not from a different "
        "first stage. Hierarchical retrieval is scored on the parent section "
        "after duplicate sentences collapse, and its answers are drawn from "
        "the subsection around the match. Use the answer table for the "
        "score-aware weights: gold weight mass and source faithfulness move "
        "when the same reader spends more of its sentence budget on the head "
        "of the list. The reader itself is shared, including the abstention "
        "rule, so an abstention gain on unanswerable questions is not a "
        "retrieval gain.",
        "",
        "Rank reweighting can also drop a gold passage that the retriever "
        "placed at rank 5. When that happens, equal weights still quote it "
        "and rank weights do not. "
        + (
            "Those cases are in the examples above."
            if results["examples"]["rank_reweighting_hurt"]
            else "This run did not produce a case where the first gold passage sat at rank 5 or worse."
        ),
        "",
        "## Limitations",
        "",
        "- Passages are condensed summaries written for this benchmark. They are grounded in the cited papers, and the gold labels are defined against the summaries. This is not a full-PDF benchmark and it does not score the PDF section detector.",
        "- The default reader is extractive. It cannot synthesize two passages into a sentence that was not already written. It abstains, with the sentence \"The paper does not provide sufficient information to answer this question.\", when a named fact is missing, the retrieved passages are irrelevant, the question needs outside knowledge, or a quantity is only implied. LLM generation is implemented and off unless `--llm-answers` is set.",
        "- Faithfulness is content-word coverage at a pre-specified threshold of 0.5, not a trained entailment model. A short sentence can look supported because its words happen to occur in another passage.",
        "- The heuristic judge applies the rubric's anchors to those lexical rates. It is reproducible and it is not a substitute for the LLM judge or for a human rater.",
        "- The rank-decay constant 0.3, BM25 k1=1.5, BM25 b=0.75, and the RRF constant 60 are the constants in the app. The cross-encoder pool is 30 and the model is cross-encoder/ms-marco-MiniLM-L-6-v2. Hierarchical context is capped at 1500 characters, and benchmark subsections are pairs of sentences because those passages have no headings. None of these was tuned on this dataset.",
        "- No similarity cutoff was swept to maximize abstention. Doing that on the reported questions would leak the test set into the decision rule.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m eval.test_metrics",
        "python -m eval.run_eval",
        "```",
        "",
        "Per-question scores are written to `eval/results/per_question.jsonl`. "
        "Aggregates are written to `eval/results/summary.json`.",
        "",
    ])
    path.write_text("\n".join(sections), encoding="utf-8")


def _success_examples(results, lookup) -> list[str]:
    indexes = results["examples"]["successful_retrieval"]
    lines = ["### Successful retrieval", ""]
    if not indexes:
        lines.append(
            "No answerable question had a gold passage at rank 1 for hybrid "
            "search and below rank 1 for an earlier retriever."
        )
        lines.append("")
        return lines
    lines.append(
        "These questions are ones hybrid retrieval placed a gold passage at "
        "rank 1, where an earlier retriever did not."
    )
    lines.append("")
    for index in indexes:
        question = results["questions"][index]
        original_rank = question["systems"]["original"]["first_relevant_rank"]
        rank_rank = question["systems"]["rank_reweighted"]["first_relevant_rank"]
        contrast = "rank_reweighted" if rank_rank is None or rank_rank > 1 else "original"
        contrast_label = "Rank-reweighted" if contrast == "rank_reweighted" else "Original"
        lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
        lines.append("")
        lines.append(f"Expected answer: {question['expected_answer']}")
        lines.append("")
        lines.append(
            "First relevant rank: "
            f"original {_rank_label(original_rank)}, "
            f"rank-reweighted {_rank_label(rank_rank)}, "
            "hybrid 1."
        )
        lines.append("")
        lines.append("Gold passages:")
        for passage_id in question["gold_passage_ids"]:
            passage = lookup[passage_id]
            lines.append(
                f"- {passage['title']} / {passage['section']}: {_snippet(passage['text'], 300)}"
            )
        lines.append("")
        lines.append(f"{contrast_label} top 3:")
        lines.extend(_hit_lines(question, contrast, lookup))
        lines.append("")
        lines.append("Hybrid top 3:")
        lines.extend(_hit_lines(question, "hybrid", lookup))
        lines.append("")
    return lines


def _abstention_examples(results, lookup) -> list[str]:
    indexes = results["examples"].get("correct_abstentions", [])
    if not indexes:
        return []
    lines = [
        "### Correct refusals",
        "",
        "The question names something the retrieved passages do not state, "
        "or state only inside a negation. The reader abstains instead of "
        "quoting a nearby number.",
        "",
    ]
    for index in indexes:
        question = results["questions"][index]
        current = question["systems"]["hybrid"]
        lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
        lines.append("")
        lines.append(f"Answer: {current['answer']}")
        lines.append("")
    return lines


def _unsupported_examples(results, lookup) -> list[str]:
    indexes = results["examples"]["unsupported_answers"]
    lines = ["### Unsupported answers", ""]
    if not indexes:
        lines.append("No unsupported answers were flagged for the hybrid system.")
        lines.append("")
        return lines
    lines.append(
        "The corpus does not state these facts. The reader still quoted a "
        "retrieved passage, so the answer is unsupported even when it is "
        "faithful to that passage. Near-miss questions are the sharper cases: "
        "the retrieved section is about the same paper and the wrong number."
    )
    lines.append("")
    for index in indexes:
        question = results["questions"][index]
        current = question["systems"]["hybrid"]
        lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
        lines.append("")
        lines.append(f"Expected behavior: {question['expected_answer']}")
        lines.append("")
        lines.append(f"Hybrid answer: {current['answer']}")
        lines.append("")
        lines.append(
            f"Context faithfulness {_fmt(current['context_support'])}. "
            f"Source faithfulness {_fmt(current['source_support'])}. "
            f"Judge rationale: {current['judge']['rationale']}"
        )
        lines.append("")
        if question["near_miss_passage_ids"]:
            lines.append("Nearest passage, which does not answer the question:")
            for passage_id in question["near_miss_passage_ids"]:
                passage = lookup[passage_id]
                lines.append(f"- {passage['section']}: {_snippet(passage['text'], 300)}")
            lines.append("")
    return lines


def _citation_examples(results, lookup) -> list[str]:
    indexes = results["examples"]["citation_failures"]
    lines = ["### Citation failures", ""]
    if not indexes:
        lines.append("No citation failures were flagged on answerable questions.")
        lines.append("")
        return lines
    lines.append(
        "A citation failure here means the answer's lead section is not a "
        "section that contains a gold passage, or the answer cites a section "
        "it did not retrieve. The failure reason is the one recorded by the checker."
    )
    lines.append("")
    for index in indexes:
        question = results["questions"][index]
        lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
        lines.append("")
        lines.append(f"Expected answer: {question['expected_answer']}")
        gold_sections = []
        for passage_id in question["gold_passage_ids"]:
            passage = lookup[passage_id]
            gold_sections.append(f"{passage['section']} | {passage['title']}")
        lines.append("Supporting sections: " + "; ".join(dict.fromkeys(gold_sections)) + ".")
        lines.append("")
        for system_id, label in (
            ("original", "Original"),
            ("rank_reweighted", "Rank-reweighted"),
            ("hybrid", "Hybrid"),
        ):
            system = question["systems"][system_id]
            lead = system["cited_sections"][0] if system["cited_sections"] else "(none)"
            status = "failure" if system["citation_failure"] else "not a failure"
            lines.append(
                f"- {label} ({status}): lead section {lead}; "
                f"cited {', '.join(system['cited_sections']) or '(none)'}; "
                f"precision {_fmt(system['citation_precision'])}, "
                f"recall {_fmt(system['citation_recall'])}. "
                f"{system['citation_failure_reason']}"
            )
            lines.append(f"  Answer: {_snippet(system['answer'], 360)}")
        lines.append("")
    return lines


def _hurt_examples(results, lookup) -> list[str]:
    indexes = results["examples"]["rank_reweighting_hurt"]
    if not indexes:
        return []
    lines = [
        "### Where rank reweighting dropped a relevant passage",
        "",
        "On these questions the first gold passage was at rank 5 or worse. "
        "Equal weights still assigned a sentence to that chunk. Rank weights "
        "assigned it none, and source faithfulness fell.",
        "",
    ]
    for index in indexes:
        question = results["questions"][index]
        equal = question["systems"]["semantic_equal"]
        rank = question["systems"]["rank_reweighted"]
        lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
        lines.append("")
        lines.append(
            f"First relevant rank: {rank['first_relevant_rank']}. "
            f"Source faithfulness with equal weights {_fmt(equal['source_support'])}, "
            f"with rank weights {_fmt(rank['source_support'])}."
        )
        lines.append("")
    return lines


def _hybrid_hurt_examples(results, lookup) -> list[str]:
    indexes = results["examples"].get("hybrid_hurt", [])
    if not indexes:
        return []
    lines = [
        "### Where hybrid search ranked a gold passage lower",
        "",
        "On these questions the fused list placed the first gold passage "
        "below the rank-reweighted list, and source faithfulness fell.",
        "",
    ]
    for index in indexes:
        question = results["questions"][index]
        previous = question["systems"]["rank_reweighted"]
        hybrid = question["systems"]["hybrid"]
        lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
        lines.append("")
        lines.append(
            f"First relevant rank: rank-reweighted {_rank_label(previous['first_relevant_rank'])}, "
            f"hybrid {_rank_label(hybrid['first_relevant_rank'])}. "
            f"Source faithfulness {_fmt(previous['source_support'])} with rank reweighting, "
            f"{_fmt(hybrid['source_support'])} with hybrid."
        )
        lines.append("")
    return lines


def _rerank_examples(results, lookup) -> list[str]:
    gains = results["examples"].get("rerank_gains", [])
    hurts = results["examples"].get("rerank_hurt", [])
    lines = [
        "### Cross-encoder against rank reweighting",
        "",
        f"Both lists start from the promoted dense ranking. The cross-encoder "
        f"rescores the top {results['rerank_pool']} chunks with "
        f"`{results['cross_encoder_model']}` and reorders that head.",
        "",
    ]
    if not gains:
        lines.append(
            "On this run the cross-encoder did not place the first gold passage "
            "above the rank-reweighted rank for any answerable question."
        )
        lines.append("")
    else:
        lines.append(
            "These questions are ones the cross-encoder placed the first gold "
            "passage above the rank-reweighted rank."
        )
        lines.append("")
        for index in gains:
            question = results["questions"][index]
            previous = question["systems"]["rank_reweighted"]
            cross = question["systems"]["cross_encoder"]
            lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
            lines.append("")
            lines.append(f"Expected answer: {question['expected_answer']}")
            lines.append("")
            lines.append(
                "First relevant rank: "
                f"rank-reweighted {_rank_label(previous['first_relevant_rank'])}, "
                f"cross-encoder {_rank_label(cross['first_relevant_rank'])}."
            )
            lines.append("")
            lines.append("Rank-reweighted top 3:")
            lines.extend(_hit_lines(question, "rank_reweighted", lookup))
            lines.append("")
            lines.append("Cross-encoder top 3:")
            lines.extend(_hit_lines(question, "cross_encoder", lookup))
            lines.append("")
    if hurts:
        lines.append(
            "On this question the cross-encoder placed the first gold passage "
            "lower, and source faithfulness fell."
        )
        lines.append("")
        for index in hurts:
            question = results["questions"][index]
            previous = question["systems"]["rank_reweighted"]
            cross = question["systems"]["cross_encoder"]
            lines.append(f"#### {question['id']}: {_snippet(question['question'], 180)}")
            lines.append("")
            lines.append(
                "First relevant rank: "
                f"rank-reweighted {_rank_label(previous['first_relevant_rank'])}, "
                f"cross-encoder {_rank_label(cross['first_relevant_rank'])}. "
                f"Source faithfulness {_fmt(previous['source_support'])} with rank reweighting, "
                f"{_fmt(cross['source_support'])} with the cross-encoder."
            )
            lines.append("")
    return lines
