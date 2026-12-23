"""Unit tests for metric definitions. Run: python -m eval.test_metrics"""

from __future__ import annotations

import unittest

import numpy as np

from eval.answerer import allocate_sentences, extractive_answer
from src.abstention import ABSTENTION, refusal_reason
from src.citations import attach_evidence, format_claim
from src.hierarchy import build_hierarchy
from src.hierarchy import (
    chunks_from_passages,
    collapse_parents,
    format_chunk_context,
    split_subsections,
    surrounding_context,
)
from src.ranking import apply_rank_based_weighting, promote_same_paper
from src.rerank import rerank_head
from src.retrieval import BM25Index, fuse_rankings, reciprocal_rank_fusion, tokenize
from eval.checks import (
    citation_report,
    key_fact_recall,
    sentence_supported,
    support_rate,
    unsupported_answer,
)
from eval.dataset import PASSAGES, QUESTIONS, passages_by_id, validate
from eval.judge import heuristic_judge, scale_unit, weighted_overall
from eval.metrics import first_relevant_rank, mean, precision_at_k, recall_at_k, reciprocal_rank


class MetricTests(unittest.TestCase):
    def test_precision_recall_and_mrr(self):
        retrieved = ["a", "b", "c", "d"]
        relevant = {"b", "d"}
        self.assertEqual(precision_at_k(retrieved, relevant, 2), 0.5)
        self.assertEqual(recall_at_k(retrieved, relevant, 2), 0.5)
        self.assertEqual(recall_at_k(retrieved, relevant, 4), 1.0)
        self.assertEqual(reciprocal_rank(retrieved, relevant, k=5), 0.5)
        self.assertEqual(first_relevant_rank(retrieved, relevant), 2)

    def test_miss_is_zero_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["a", "b"], {"c"}, k=2), 0.0)
        self.assertIsNone(precision_at_k(["a"], [], 1))
        self.assertIsNone(mean([None, None]))
        self.assertEqual(mean([None, 1.0, 0.0]), 0.5)

    def test_dataset_bounds_and_links(self):
        validate()
        self.assertGreaterEqual(len(QUESTIONS), 30)
        self.assertLessEqual(len(QUESTIONS), 50)
        self.assertEqual(len(PASSAGES), 50)
        unanswerable = [q for q in QUESTIONS if q["category"] == "unanswerable"]
        self.assertGreaterEqual(len(unanswerable), 5)

    def test_support_and_unsupported_flag(self):
        passages = [{"text": "The ensemble reaches 3.57% top-5 error on ImageNet."}]
        sentence = "The ensemble reaches 3.57% top-5 error on ImageNet."
        self.assertTrue(sentence_supported(sentence, passages))
        self.assertEqual(support_rate([sentence], passages), 1.0)
        self.assertFalse(
            unsupported_answer(unanswerable=False, abstained=False, source_support=1.0)
        )
        self.assertTrue(
            unsupported_answer(unanswerable=True, abstained=False, source_support=1.0)
        )
        self.assertFalse(
            unsupported_answer(unanswerable=True, abstained=True, source_support=0.0)
        )

    def test_citation_failure_on_wrong_lead_section(self):
        report = citation_report(
            ["Methods"],
            ["Results"],
            ["Methods", "Results"],
            unanswerable=False,
            abstained=False,
        )
        self.assertTrue(report["failure"])
        self.assertFalse(report["lead_correct"])
        self.assertEqual(report["precision"], 0.0)

    def test_key_fact_recall(self):
        self.assertEqual(key_fact_recall("Accuracy is 81.5% on Cora.", ["81.5%", "Pubmed"]), 0.5)

    def test_rank_weights_spend_more_on_the_first_chunk(self):
        equal = allocate_sentences(np.ones(5) / 5, budget=5)
        self.assertEqual(equal, [1, 1, 1, 1, 1])
        raw = np.exp(-0.3 * np.arange(5))
        rank = allocate_sentences(raw / raw.sum(), budget=5)
        self.assertEqual(sum(rank), 5)
        self.assertGreater(rank[0], rank[-1])
        self.assertEqual(rank[-1], 0)

    def test_score_aware_weights_emphasize_a_clear_winner(self):
        flat = apply_rank_based_weighting(np.ones(5), k=5)
        sharp = apply_rank_based_weighting([0.8, 0.2, 0.18, 0.15, 0.1], k=5)
        self.assertAlmostEqual(float(flat.sum()), 1.0)
        self.assertGreater(float(sharp[0]), float(flat[0]))

    def test_same_paper_promotion_pulls_in_a_near_miss(self):
        chunks = [
            {"passage_id": "a1", "paper_id": "a"},
            {"passage_id": "b1", "paper_id": "b"},
            {"passage_id": "b2", "paper_id": "b"},
            {"passage_id": "b3", "paper_id": "b"},
            {"passage_id": "b4", "paper_id": "b"},
            {"passage_id": "a2", "paper_id": "a"},
        ]
        ranked = [(chunk, 1.0 - index * 0.01) for index, chunk in enumerate(chunks)]
        promoted = promote_same_paper(ranked, k=5, margin=0.08)
        top_ids = [chunk["passage_id"] for chunk, _ in promoted[:5]]
        self.assertEqual(top_ids[0], "a1")
        self.assertIn("a2", top_ids)

    def test_reader_abstains_when_a_named_token_is_missing(self):
        chunks = [{
            "text": "On WMT 2014 English-to-German the big Transformer reaches 28.4 BLEU.",
            "section": "Results",
            "title": "Attention Is All You Need",
            "passage_id": "p",
        }]
        refused = extractive_answer(
            chunks, [1.0],
            "What BLEU score did the big Transformer reach on WMT 2014 English-to-Czech?",
        )
        self.assertTrue(refused["abstained"])
        self.assertEqual(refused["answer"], ABSTENTION)
        self.assertEqual(refusal_reason(
            "What BLEU score did the big Transformer reach on WMT 2014 English-to-Czech?",
            chunks,
        ), "absent")
        answered = extractive_answer(
            chunks, [1.0],
            "What BLEU score did the big Transformer reach on WMT 2014 English-to-German?",
        )
        self.assertFalse(answered["abstained"])
        self.assertIn("28.4", answered["answer"])
        self.assertIn("EVIDENCE", answered["answer"])
        self.assertIn("Directly supported", answered["answer"])
        self.assertIn("Results", answered["answer"])
        top5 = extractive_answer(
            [{
                "text": "An ensemble reaches 3.57% top-5 error on the ImageNet test set.",
                "section": "Results",
                "title": "Deep Residual Learning for Image Recognition",
                "passage_id": "r",
            }],
            [1.0],
            "What top-5 test error did the ensemble of residual networks achieve on ImageNet?",
        )
        self.assertFalse(top5["abstained"])
        self.assertIn("3.57", top5["answer"])

    def test_tokenizer_keeps_technical_tokens(self):
        tokens = tokenize("GPT-3 reaches 28.4 BLEU. CIFAR-100 and ResNet-152.")
        self.assertIn("gpt-3", tokens)
        self.assertIn("28.4", tokens)
        self.assertIn("cifar-100", tokens)
        self.assertIn("resnet-152", tokens)
        pieces = tokenize("second-moment normalization")
        self.assertIn("second-moment", pieces)
        self.assertIn("second", pieces)
        self.assertIn("moment", pieces)
        hyphenated = [
            {"text": "The second-moment normalization makes the update scale-invariant."},
            {"text": "Training uses a learning rate schedule."},
        ]
        ranked = BM25Index(item["text"] for item in hyphenated).rank("second moment", hyphenated)
        self.assertEqual(ranked[0][0]["text"], hyphenated[0]["text"])

    def test_bm25_prefers_the_exact_dataset_name(self):
        payloads = [
            {"text": "Residual networks are trained on CIFAR-10."},
            {"text": "This paper does not report a CIFAR-100 number."},
        ]
        index = BM25Index(item["text"] for item in payloads)
        ranked = index.rank("CIFAR-100", payloads)
        self.assertEqual(ranked[0][0]["text"], payloads[1]["text"])
        self.assertEqual(index.rank("kepler exoplanets", payloads), [])

    def test_rrf_lets_a_lexical_hit_overtake_a_weaker_dense_rank(self):
        dense_winner = {"passage_id": "dense"}
        lexical_winner = {"passage_id": "lexical"}
        dense = [(dense_winner, 0.9), (lexical_winner, 0.4)]
        lexical = [(lexical_winner, 8.0)]
        fused = reciprocal_rank_fusion([dense, lexical], rrf_k=60)
        lexical_score = 1.0 / 62 + 1.0 / 61
        dense_score = 1.0 / 61
        self.assertAlmostEqual(fused[0][1], lexical_score)
        self.assertAlmostEqual(fused[1][1], dense_score)
        self.assertEqual(fused[0][0]["passage_id"], "lexical")

    def test_fusion_recovers_an_exact_term_the_dense_list_buried(self):
        chunks = [
            {"text": "attention mechanism", "paper_id": "x", "passage_id": "d1"},
            {"text": "another semantic neighbor", "paper_id": "y", "passage_id": "d2"},
            {"text": "third neighbor", "paper_id": "z", "passage_id": "d3"},
            {"text": "fourth neighbor", "paper_id": "w", "passage_id": "d4"},
            {"text": "fifth neighbor", "paper_id": "v", "passage_id": "d5"},
            {"text": "sixth neighbor", "paper_id": "u", "passage_id": "d6"},
            {"text": "seventh neighbor", "paper_id": "t", "passage_id": "d7"},
            {"text": "The big model reaches 28.4 BLEU.", "paper_id": "gold", "passage_id": "gold"},
        ]
        dense = [(chunk, 1.0 - index * 0.01) for index, chunk in enumerate(chunks)]
        lexical = BM25Index(chunk["text"] for chunk in chunks).rank(
            "What BLEU score did the big model reach?",
            chunks,
        )
        fused = fuse_rankings(dense, lexical, k=5)
        self.assertEqual(fused[0][0]["passage_id"], "gold")

    def test_fusion_promotes_a_nearby_section_of_the_winning_paper(self):
        chunks = [
            {"text": "a1", "paper_id": "a", "passage_id": "a1"},
            {"text": "b1", "paper_id": "b", "passage_id": "b1"},
            {"text": "b2", "paper_id": "b", "passage_id": "b2"},
            {"text": "b3", "paper_id": "b", "passage_id": "b3"},
            {"text": "b4", "paper_id": "b", "passage_id": "b4"},
            {"text": "a2", "paper_id": "a", "passage_id": "a2"},
        ]
        dense = [(chunk, 1.0 - index * 0.01) for index, chunk in enumerate(chunks)]
        fused = fuse_rankings(dense, [], k=5)
        top_ids = [chunk["passage_id"] for chunk, _ in fused[:5]]
        self.assertEqual(top_ids[0], "a1")
        self.assertIn("a2", top_ids)

    def test_numbered_subsection_stays_separate_from_the_rest_of_the_section(self):
        content = "\n".join([
            "The model uses attention.",
            "3.1 Training setup",
            "Training takes 3.5 days on 8 GPUs.",
            "3.2 Results",
            "The ensemble reaches 3.57% top-5 error.",
        ])
        subsections = split_subsections("Methods", content)
        self.assertEqual(
            [item["name"] for item in subsections],
            ["Methods", "3.1 Training setup", "3.2 Results"],
        )
        self.assertIn("3.5 days", subsections[1]["text"])
        self.assertNotIn("3.57%", subsections[1]["text"])

    def test_sentence_chunk_keeps_its_neighbor_and_collapses_to_the_parent(self):
        passages = [{
            "text": "The big model reaches 28.4 BLEU. Training takes 3.5 days. A second result is reported later.",
            "section": "Results",
            "passage_id": "paper_results",
            "paper_id": "paper",
            "title": "A Paper",
        }]
        chunks = chunks_from_passages(passages)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["passage_id"], "paper_results")
        self.assertIn("28.4 BLEU", chunks[0]["context"])
        self.assertIn("3.5 days", chunks[0]["context"])
        self.assertNotIn("second result", chunks[0]["context"])
        window = surrounding_context("word " * 2000, "word " * 10, limit=100)
        self.assertLessEqual(len(window), 100)
        ranked = [(chunks[1], 0.9), (chunks[0], 0.8), (chunks[1], 0.1)]
        collapsed = collapse_parents(ranked)
        self.assertEqual(len(collapsed), 1)
        self.assertEqual(collapsed[0][0]["text"], chunks[1]["context"])
        rendered = format_chunk_context(chunks[0])
        self.assertIn("Section: Results", rendered)
        self.assertIn("Matched excerpt:", rendered)
        self.assertIn("Surrounding context:", rendered)

    def test_abstention_covers_absent_implied_external_and_irrelevant(self):
        german = [{
            "text": "On WMT 2014 English-to-German the big Transformer reaches 28.4 BLEU.",
            "section": "Results",
            "title": "Attention Is All You Need",
            "passage_id": "p",
        }]
        self.assertEqual(
            refusal_reason(
                "What BLEU score did the big Transformer reach on WMT 2014 English-to-Czech?",
                german,
            ),
            "absent",
        )

        imagenet = [{
            "text": "We trained our model using the ImageNet-1K dataset.",
            "section": "Methods",
            "title": "Example",
            "passage_id": "img",
        }]
        classes = "How many classes does ImageNet-1K contain?"
        implied = extractive_answer(imagenet, [1.0], classes)
        self.assertEqual(refusal_reason(classes, imagenet), "implied")
        self.assertEqual(implied["answer"], ABSTENTION)
        stated = extractive_answer(
            imagenet, [1.0], "Which dataset did the researchers use for training?",
        )
        self.assertFalse(stated["abstained"])
        self.assertIn("ImageNet-1K", stated["answer"])

        hardware = [{
            "text": "The model was trained for 3.5 days on 8 P100 GPUs.",
            "section": "Methods",
            "title": "Example",
            "passage_id": "hw",
        }]
        cost = "What did training for 3.5 days on 8 P100 GPUs cost in dollars?"
        self.assertEqual(refusal_reason(cost, hardware), "implied")
        self.assertEqual(extractive_answer(hardware, [1.0], cost)["answer"], ABSTENTION)

        france = "What is the capital of France?"
        self.assertEqual(refusal_reason(france, german), "external")
        self.assertEqual(extractive_answer(german, [1.0], france)["answer"], ABSTENTION)

        schedule = (
            "What training schedule, curriculum, warmup, decay, regularization, "
            "initialization, augmentation, and momentum recipe produced the reported gains?"
        )
        stray = [{
            "text": "The reported result is a residual-network error on ImageNet.",
            "section": "Results",
            "title": "Example",
            "passage_id": "stray",
        }]
        self.assertEqual(refusal_reason(schedule, stray), "irrelevant")
        self.assertTrue(extractive_answer(stray, [1.0], schedule)["abstained"])

    def test_stated_benchmark_facts_are_not_refused(self):
        lookup = passages_by_id()
        refused = []
        for question in QUESTIONS:
            if question["category"] == "unanswerable":
                continue
            chunks = [lookup[passage_id] for passage_id in question["gold_passage_ids"]]
            reason = refusal_reason(question["question"], chunks)
            if reason in {"implied", "irrelevant", "external"}:
                refused.append(question["id"])
        self.assertEqual(refused, [])

    def test_claim_evidence_names_the_passage_page_and_section(self):
        chunk = {
            "text": "We trained our model using the ImageNet-1K dataset.",
            "context": "We trained our model using the ImageNet-1K dataset.",
            "section": "Methods",
            "subsection": "Dataset",
            "page": 4,
        }
        rendered = format_claim(
            "The researchers used the ImageNet dataset for model training.",
            chunk["text"],
            chunk,
            "Supported",
        )
        self.assertIn("EVIDENCE", rendered)
        self.assertIn("Supported", rendered)
        self.assertIn("\"We trained our model using the ImageNet-1K dataset.\"", rendered)
        self.assertIn("Methods → Dataset · Page 4", rendered)
        attached = attach_evidence(
            "The researchers used the ImageNet dataset for model training.",
            [chunk],
        )
        self.assertIn("Directly supported", attached)
        self.assertIn("Methods → Dataset · Page 4", attached)
        missing = attach_evidence("The vaccine efficacy was 94 percent.", [chunk])
        self.assertIn("Missing evidence", missing)

    def test_claims_are_labeled_supported_inferred_conflicting_or_missing(self):
        german = {
            "text": "The big Transformer reaches 28.4 BLEU on English-to-German.",
            "section": "Results",
            "passage_id": "de",
        }
        french = {
            "text": "The big Transformer reaches 41.8 BLEU on English-to-French.",
            "section": "Results",
            "passage_id": "fr",
        }
        supported = attach_evidence(
            "The big Transformer reaches 28.4 BLEU on English-to-German.",
            [german, french],
        )
        self.assertIn("Directly supported", supported)
        self.assertNotIn("Conflicting evidence", supported)

        clash = {
            "text": "The big Transformer reaches 27.1 BLEU on English-to-German.",
            "section": "Discussion",
            "passage_id": "clash",
        }
        conflicting = attach_evidence(
            "The big Transformer reaches 28.4 BLEU on English-to-German.",
            [german, clash],
        )
        self.assertIn("Conflicting evidence", conflicting)
        self.assertIn("28.4", conflicting)
        self.assertIn("27.1", conflicting)

        single = {
            "text": "A single ResNet-152 model has 4.49% top-5 error on the ImageNet validation set.",
            "section": "Results",
            "passage_id": "single",
        }
        ensemble = {
            "text": "An ensemble of six residual networks reaches 3.57% top-5 error on the ImageNet test set.",
            "section": "Results",
            "passage_id": "ensemble",
        }
        inferred = attach_evidence(
            "The ensemble has a lower top-5 error than the single model.",
            [single, ensemble],
        )
        self.assertIn("Inference", inferred)
        self.assertIn("4.49", inferred)
        self.assertIn("3.57", inferred)

        missing = attach_evidence("The vaccine efficacy was 94 percent.", [german])
        self.assertIn("Missing evidence", missing)

    def test_pdf_page_marker_is_stored_on_the_chunk(self):
        sections = [{
            "name": "Methods",
            "start_line": 0,
            "content": "[PAGE 4]\n3.1 Dataset\nWe trained our model using the ImageNet-1K dataset.",
        }]
        chunks = build_hierarchy(sections)
        dataset = [chunk for chunk in chunks if "ImageNet-1K" in chunk["text"]]
        self.assertTrue(dataset)
        self.assertEqual(dataset[0]["page"], 4)
        self.assertEqual(dataset[0]["subsection"], "3.1 Dataset")
        self.assertNotIn("[PAGE", dataset[0]["text"])

    def test_cross_encoder_head_lifts_the_highest_score_and_keeps_the_tail(self):
        ranked = [({"passage_id": str(index)}, 1.0 - index) for index in range(5)]
        ordered = rerank_head(ranked, [0.1, -0.2, 2.5])
        self.assertEqual(
            [chunk["passage_id"] for chunk, _score in ordered],
            ["2", "0", "1", "3", "4"],
        )
        self.assertEqual(ordered[3][1], ranked[3][1])
        self.assertEqual(ordered[4][1], ranked[4][1])

    def test_heuristic_judge_penalizes_answering_unanswerable(self):
        judged = heuristic_judge(
            unanswerable=True,
            abstained=False,
            context_support=1.0,
            key_fact_recall=None,
            citation_precision=0.0,
            citation_recall=1.0,
            lead_correct=False,
        )
        self.assertEqual(judged["scores"]["correctness"], 1)
        self.assertEqual(judged["scores"]["abstention"], 1)
        self.assertEqual(judged["scores"]["faithfulness"], 5)
        self.assertEqual(scale_unit(0.5), 3)
        self.assertAlmostEqual(
            judged["overall"],
            weighted_overall(judged["scores"]),
        )


if __name__ == "__main__":
    unittest.main()
