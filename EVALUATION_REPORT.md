# Evaluation report: scientific-paper RAG

Generated on 2026-11-25 by `python -m eval.run_eval`. Figures in this file come from that run. They replace the informal before/after percentages in `COMPARISON.md` and `IMPROVEMENTS.md`, which were not produced by this harness.

## What was measured

The benchmark has 48 questions over 50 passages from 10 papers. Each passage is an original condensed summary of a published section, not a verbatim extract, and it records the paper it summarizes. Gold passage ids are the passages that state the answer. Eight questions are unanswerable on purpose: the corpus does not contain the requested fact, including near misses such as English-to-Czech BLEU when only English-to-German is stated.

Questions, expected answers, and the supporting passages are in `eval/data/questions.jsonl`. The passage corpus is `eval/data/passages.jsonl`.

Retrieval runs over the full library. A single-paper index of five sections would make Recall@5 trivial, because the system would return every section. The library setting is stricter than the one-PDF app and is the setting in which Precision@K and MRR can move.

The hybrid ranked lists were checked against `get_top_k_chunks` on all 48 questions before scoring.

## Systems

Six systems are scored. Hybrid is the retriever the app uses. The cross-encoder is the comparison against rank reweighting: it reranks the top 30 candidates from that same promoted dense list with `cross-encoder/ms-marco-MiniLM-L-6-v2`. Hierarchical retrieval is separate: sentences are indexed, and the answer is read from the subsection around the matched sentence.

| System | Retriever | Weights on the top 5 chunks |
| --- | --- | --- |
| Original | TF-IDF unigrams and bigrams, cosine similarity | Equal: 20.0%, 20.0%, 20.0%, 20.0%, 20.0% |
| Semantic, equal weights | all-MiniLM-L6-v2, FAISS inner product | Equal |
| Rank-reweighted | Semantic index, then same-paper promotion on the dense scores | Score-aware rank decay, mean weights 40.8%, 25.0%, 16.2%, 10.8%, 7.1% |
| Hybrid | Dense index with same-paper promotion, plus BM25, fused with reciprocal rank fusion | Score-aware rank decay, mean weights 34.3%, 24.9%, 18.1%, 13.1%, 9.5% |
| Cross-encoder | Top 30 of the rank-reweighted list, rescored by the question-chunk cross-encoder | Score-aware rank decay on the cross-encoder scores, mean weights 74.6%, 17.8%, 5.1%, 1.6%, 0.9% |
| Hierarchical | Sentences inside each section, collapsed back to the parent section | Score-aware rank decay, mean weights 35.0%, 25.1%, 18.0%, 12.8%, 9.1%. The reader sees the subsection, not only the sentence |

BM25 is Okapi with k1=1.5 and b=0.75. Tokens keep hyphenated and dotted forms, so `GPT-3`, `28.4`, and `CIFAR-100` stay intact. Same-paper promotion runs on the dense scores first, using the same margin as the rank-reweighted system. Reciprocal rank fusion then scores a chunk as the sum of `1 / (60 + rank)` over that promoted dense list and the BM25 list. A chunk with no lexical overlap gets only its dense term. Rank weights are `exp(-0.3 * (rank - 1))` multiplied by the retrieval score, then normalized. Flat scores fall back to rank decay alone. The mean weights above are from this run. With a budget of 5, largest-remainder apportionment gives the equal system [1, 1, 1, 1, 1] sentences and the rank-reweighted system [2, 1, 1, 1, 0] sentences. At this budget the first chunk receives more sentences than under equal weights.

Answers in this run were produced by a deterministic extractive reader that keeps query-overlapping sentences, abstains when a named entity or number is missing or only appears in a negation, and spends a 5-sentence budget in proportion to chunk weight. Judgments were produced by the heuristic instantiation of the rubric (lexical thresholds, no API call).

## Metric definitions

- **Precision@K** is the fraction of the K retrieved passages that are in the gold set. The denominator is K.
- **Recall@K** is the fraction of gold passages that appear in the top K.
- **MRR@5** is the mean of `1 / rank` of the first gold passage, and 0 when the first gold passage is outside the top 5. **MRR (full ranking)** uses the same definition with no cutoff.
- **Gold weight mass** is the sum of top-5 weights on passages that are in the gold set. Equal weights give each retrieved passage 0.2. Rank weights give the first passage about a third of the mass.
- **Context faithfulness** is the fraction of answer sentences whose content words are at least 50% covered by some retrieved passage.
- **Source faithfulness** uses the same test against gold passages only. A sentence copied from the wrong paper can be faithful to the retrieved context and still fail this check.
- **Key-fact recall** is the fraction of the question's required strings that appear in the answer. It is averaged on answerable questions only.
- **Citation precision** is the fraction of cited sections that are gold sections. **Citation recall** is the fraction of gold sections that are cited.
- **Lead-citation accuracy** asks whether the first cited section is a gold section.
- An **unsupported answer** is a non-abstention whose source faithfulness is below 0.5, or any specific answer to an unanswerable question.
- A **citation failure** is a lead citation that is not a gold section, a citation of a section that was not retrieved, a missing citation on an answerable question, or any citation on an unanswerable question.

Unanswerable questions are left out of the retrieval averages. Precision and recall are undefined when the relevant set is empty.

## Judge rubric

The judge scores five criteria from 1 to 5. The overall score is `0.30 * faithfulness + 0.25 * correctness + 0.20 * citation + 0.15 * completeness + 0.10 * abstention`.

```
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
```

The heuristic judge maps the lexical rates onto those anchors: at least 0.85 maps to 5, 0.70 to 4, 0.50 to 3, 0.30 to 2, and below that to 1. A wrong lead citation scores 1 on citation. Answering an unanswerable question scores 1 on correctness and abstention. Context faithfulness can still be high in that case, because the reader quoted a retrieved passage. That split is intentional: faithfulness to the wrong passage is not the same error as inventing a sentence that the retrieval never returned.

Run `python -m eval.run_eval --llm-judge` to replace the heuristic scores with `gpt-4o-mini` judgments under this same rubric. Add `--llm-answers` to generate the answers with the model as well. Both flags require `OPENAI_API_KEY`.

## Retrieval results

Averages over the answerable questions.

| Metric | Original (TF-IDF, equal weights) | Semantic retrieval, equal weights | Semantic retrieval, rank reweighting | Hybrid (dense + BM25, RRF) | Cross-encoder rerank | Hierarchical (chunk + subsection) |
| --- | --- | --- | --- | --- | --- | --- |
| Precision@1 | 0.750 | 0.850 | 0.850 | 0.825 | 0.925 | 0.850 |
| Precision@3 | 0.417 | 0.417 | 0.417 | 0.433 | 0.433 | 0.433 |
| Precision@5 | 0.270 | 0.260 | 0.275 | 0.280 | 0.285 | 0.285 |
| Recall@1 | 0.608 | 0.671 | 0.671 | 0.646 | 0.758 | 0.671 |
| Recall@3 | 0.904 | 0.917 | 0.917 | 0.942 | 0.942 | 0.942 |
| Recall@5 | 0.967 | 0.942 | 0.979 | 0.992 | 1.000 | 1.000 |
| MRR@5 | 0.863 | 0.921 | 0.915 | 0.908 | 0.963 | 0.925 |
| MRR (full ranking) | 0.863 | 0.921 | 0.915 | 0.908 | 0.963 | 0.925 |
| Hit rate@1 | 75.0% | 85.0% | 85.0% | 82.5% | 92.5% | 85.0% |
| Hit rate@5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

Recall@5 and MRR@5 by question category, for rank reweighting and the cross-encoder that reranks its candidate pool. Paraphrase questions are the ones written to avoid the passage's distinctive tokens.

| Category | n | Rank-reweighted Recall@5 | Cross-encoder Recall@5 | Rank-reweighted MRR@5 | Cross-encoder MRR@5 |
| --- | --- | --- | --- | --- | --- |
| lexical | 9 | 1.000 | 1.000 | 0.944 | 0.944 |
| paraphrase | 15 | 0.967 | 1.000 | 0.806 | 0.933 |
| numeric | 10 | 0.967 | 1.000 | 1.000 | 1.000 |
| multi | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| unanswerable | 8 | n/a | n/a | n/a | n/a |

On this run, rank reweighting moves MRR@5 from 0.863 to 0.915 and Recall@5 from 0.967 to 0.979. Hybrid search reaches MRR@5 0.908 and Recall@5 0.992. The cross-encoder reranks the top 30 passages of the rank-reweighted list. It reaches Recall@5 1.000, MRR@5 0.963, and hit rate@1 92.5%, against 0.979, 0.915, and 85.0% for rank reweighting. Hierarchical retrieval indexes sentences and answers from the surrounding subsection. Parent-section Recall@5 is 1.000 and MRR@5 is 0.925. Source faithfulness is 0.539, against 0.529 when the whole retrieved section is passed to the same reader.

## Answer and citation results

Answerable questions. Key-fact recall is the direct check against the expected facts. Context faithfulness stays high when the reader only quotes retrieved text. The unsupported-answer rate then means most of those quotes are not from a gold passage. Citations are scored as section plus paper, so a Results section from the wrong paper does not count as a match.

| Metric | Original (TF-IDF, equal weights) | Semantic retrieval, equal weights | Semantic retrieval, rank reweighting | Hybrid (dense + BM25, RRF) | Cross-encoder rerank | Hierarchical (chunk + subsection) |
| --- | --- | --- | --- | --- | --- | --- |
| Gold weight mass in top 5 | 0.270 | 0.260 | 0.457 | 0.403 | 0.801 | 0.421 |
| Context faithfulness | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Source faithfulness | 0.388 | 0.402 | 0.558 | 0.529 | 0.833 | 0.539 |
| Key-fact recall | 0.821 | 0.800 | 0.883 | 0.883 | 0.908 | 0.871 |
| Citation precision | 0.281 | 0.298 | 0.375 | 0.348 | 0.688 | 0.360 |
| Citation recall | 0.967 | 0.929 | 0.967 | 0.967 | 0.867 | 0.988 |
| Lead-citation accuracy | 75.0% | 85.0% | 85.0% | 82.5% | 92.5% | 85.0% |
| Unsupported-answer rate | 80.0% | 67.5% | 32.5% | 42.5% | 2.5% | 32.5% |
| Citation-failure rate | 25.0% | 15.0% | 15.0% | 17.5% | 7.5% | 15.0% |
| Abstention rate | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Judge overall (1-5) | 4.255 | 4.240 | 4.425 | 4.400 | 4.625 | 4.400 |
| Judge faithfulness (1-5) | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 |
| Judge correctness (1-5) | 4.250 | 4.150 | 4.525 | 4.525 | 4.625 | 4.450 |
| Judge citation (1-5) | 2.775 | 2.900 | 3.075 | 2.950 | 3.875 | 3.100 |
| Judge completeness (1-5) | 4.250 | 4.150 | 4.525 | 4.525 | 4.625 | 4.450 |
| Judge abstention (1-5) | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 |

Unanswerable questions. The correct behavior is abstention. The reader is shared, so an abstention difference is not by itself a retrieval improvement.

| Metric | Original (TF-IDF, equal weights) | Semantic retrieval, equal weights | Semantic retrieval, rank reweighting | Hybrid (dense + BM25, RRF) | Cross-encoder rerank | Hierarchical (chunk + subsection) |
| --- | --- | --- | --- | --- | --- | --- |
| Context faithfulness | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Source faithfulness | 0.875 | 0.750 | 0.750 | 0.750 | 0.750 | 0.875 |
| Citation precision | 0.875 | 0.750 | 0.750 | 0.750 | 0.750 | 0.875 |
| Citation recall | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Lead-citation accuracy | 87.5% | 75.0% | 75.0% | 75.0% | 75.0% | 87.5% |
| Unsupported-answer rate | 12.5% | 25.0% | 25.0% | 25.0% | 25.0% | 12.5% |
| Citation-failure rate | 12.5% | 25.0% | 25.0% | 25.0% | 25.0% | 12.5% |
| Abstention rate | 87.5% | 75.0% | 75.0% | 75.0% | 75.0% | 87.5% |
| Judge overall (1-5) | 4.650 | 4.300 | 4.300 | 4.300 | 4.300 | 4.650 |
| Judge faithfulness (1-5) | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 |
| Judge correctness (1-5) | 4.500 | 4.000 | 4.000 | 4.000 | 4.000 | 4.500 |
| Judge citation (1-5) | 4.500 | 4.000 | 4.000 | 4.000 | 4.000 | 4.500 |
| Judge completeness (1-5) | 4.500 | 4.000 | 4.000 | 4.000 | 4.000 | 4.500 |
| Judge abstention (1-5) | 4.500 | 4.000 | 4.000 | 4.000 | 4.000 | 4.500 |

## Examples

### Successful retrieval

These questions are ones hybrid retrieval placed a gold passage at rank 1, where an earlier retriever did not.

#### q30: When a few worked examples are placed in the prompt at test time, are the model weights updated with gradients?

Expected answer: No. In-context examples do not trigger a gradient update; the weights stay fixed.

First relevant rank: original 3, rank-reweighted 4, hybrid 1.

Gold passages:
- Language Models are Few-Shot Learners / Introduction: Fine-tuning a large language model on each downstream dataset requires a labeled set and a separate gradient update for every task. In-context learning instead places the task description and a handful of examples in the input sequence. The model predicts the next tokens. Those in-context example...
- Language Models are Few-Shot Learners / Methods: The largest model has 175 billion parameters, 96 layers, and a hidden size of 12288, with 96 attention heads. Training minimizes next-token cross-entropy. The training mixture combines a filtered Common Crawl, WebText2, Books1, Books2, and English Wikipedia. At evaluation, zero-shot, one-shot, an...

Rank-reweighted top 3:
- Rank 1 (not relevant, score 0.499), Adam: A Method for Stochastic Optimization / Discussion: The second-moment normalization makes the update scale-invariant to a diagonal rescaling of the gradients. Memory cost is linear in the number of parameters because only two running averages are stored. The paper presents Adam as combining AdaGrad's sparse-gradient behavior wi...
- Rank 2 (not relevant, score 0.454), Adam: A Method for Stochastic Optimization / Methods: At each step Adam updates an exponential moving average of the gradient, m_t, and an exponential moving average of the elementwise squared gradient, v_t. Because both averages are initialized at zero, the raw averages are biased toward zero early in training. Adam divides each...
- Rank 3 (not relevant, score 0.419), Adam: A Method for Stochastic Optimization / Introduction: Stochastic gradient descent uses one global learning rate. AdaGrad adapts rates from historical squared gradients but can decay too aggressively. RMSProp uses an exponential moving average of squared gradients to handle non-stationary objectives. Adam combines a moving average...

Hybrid top 3:
- Rank 1 (relevant, score 0.032), Language Models are Few-Shot Learners / Introduction: Fine-tuning a large language model on each downstream dataset requires a labeled set and a separate gradient update for every task. In-context learning instead places the task description and a handful of examples in the input sequence. The model predicts the next tokens. Thos...
- Rank 2 (not relevant, score 0.031), Language Models are Few-Shot Learners / Abstract: GPT-3 is an autoregressive language model with 175 billion parameters. The paper studies in-context learning: the model is conditioned on a few demonstration examples in the prompt and is not updated by gradient steps at test time. Performance on many tasks rises with the numb...
- Rank 3 (not relevant, score 0.031), Adam: A Method for Stochastic Optimization / Introduction: Stochastic gradient descent uses one global learning rate. AdaGrad adapts rates from historical squared gradients but can decay too aggressively. RMSProp uses an exponential moving average of squared gradients to handle non-stationary objectives. Adam combines a moving average...

### Correct refusals

The question names something the retrieved passages do not state, or state only inside a negation. The reader abstains instead of quoting a nearby number.

#### q41: What BLEU score did the big Transformer reach on WMT 2014 English-to-Czech?

Answer: This information is not available in the provided sections of the paper.

#### q42: What F1 score did BERT-Large reach on the SQuAD v2.0 test set?

Answer: This information is not available in the provided sections of the paper.

### Unsupported answers

The corpus does not state these facts. The reader still quoted a retrieved passage, so the answer is unsupported even when it is faithful to that passage. Near-miss questions are the sharper cases: the retrieved section is about the same paper and the wrong number.

#### q43: What top-5 error did ResNet-152 report on CIFAR-100?

Expected behavior: This information is not available in the provided sections of the paper.

Hybrid answer: According to the Results section of Deep Residual Learning for Image Recognition: A single ResNet-152 model has 4.49% top-5 error on the ImageNet validation set. An ensemble of six residual networks of different depths reaches 3.57% top-5 error on the ImageNet test set. According to the Methods section of Deep Residual Learning for Image Recognition: The paper does not report a top-5 error on CIFAR-100. According to the Abstract section of Deep Residual Learning for Image Recognition: The paper also studies residual nets with 100 and 1000 layers on CIFAR-10. According to the Results section of Learning Transferable Visual Models From Natural Language Supervision: The metric is top-1 accuracy, not top-5 error, and the system is not an ensemble of residual nets trained on ImageNet labels.

Context faithfulness 1.000. Source faithfulness 0.000. Judge rationale: Context support 1.00; key-fact recall 0.00; citation precision 0.00, recall 1.00; lead citation wrong; answered on an unanswerable question.

Nearest passage, which does not answer the question:
- Methods: A residual block computes a residual mapping and adds the block input through an identity shortcut. Identity shortcuts add no parameters when dimensions match. The ImageNet models are trained on 1.28 million images in 1000 classes. ResNet-152 uses 152 layers, which is eight times deeper than VGG...

#### q48: What learning rate did the authors use to fine-tune CLIP on the CASP14 protein targets?

Expected behavior: This information is not available in the provided sections of the paper.

Hybrid answer: According to the Abstract section of Highly accurate protein structure prediction with AlphaFold: AlphaFold predicts a protein's three-dimensional structure from its amino acid sequence. The system was entered in CASP14, the 14th Critical Assessment of protein Structure Prediction. According to the Discussion section of Decoupled Weight Decay Regularization: The analysis is about regularization of adaptive optimizers, not about graph convolution or protein folding. According to the Discussion section of Learning Transferable Visual Models From Natural Language Supervision: Zero-shot CLIP narrows the gap between ImageNet accuracy and accuracy on shifted images that share ImageNet's label set, but it still fails on some specialized tasks such as satellite-image classification. According to the Results section of Highly accurate protein structure prediction with AlphaFold: In CASP14, the best AlphaFold predictions had a median backbone accuracy of 0.96 Angstrom r.m.s.d.95, defined as the C-alpha root-mean-square deviation at 95% residue coverage.

Context faithfulness 1.000. Source faithfulness 0.000. Judge rationale: Context support 1.00; key-fact recall 0.00; citation precision 0.00, recall 1.00; lead citation wrong; answered on an unanswerable question.

### Citation failures

A citation failure here means the answer's lead section is not a section that contains a gold passage, or the answer cites a section it did not retrieve. The failure reason is the one recorded by the checker.

#### q15: What default step size does Adam recommend?

Expected answer: The recommended default step size is 0.001.
Supporting sections: Methods | Adam: A Method for Stochastic Optimization.

- Original (failure): lead section Abstract | Decoupled Weight Decay Regularization; cited Abstract | Decoupled Weight Decay Regularization, Methods | Adam: A Method for Stochastic Optimization, Abstract | Adam: A Method for Stochastic Optimization, Discussion | Decoupled Weight Decay Regularization, Methods | Decoupled Weight Decay Regularization; precision 0.200, recall 1.000. Lead citation is Abstract | Decoupled Weight Decay Regularization, which is not a supporting section.
  Answer: According to the Abstract section of Decoupled Weight Decay Regularization: The paper argues that L2 regularization and weight decay are not equivalent once the optimizer adapts the step size per coordinate, as Adam does. According to the Methods section of Adam: A Method for Stochastic Optimization: At each step Adam updates an exponential moving average...
- Rank-reweighted (not a failure): lead section Methods | Adam: A Method for Stochastic Optimization; cited Methods | Adam: A Method for Stochastic Optimization, Abstract | Adam: A Method for Stochastic Optimization, Results | Adam: A Method for Stochastic Optimization, Abstract | Decoupled Weight Decay Regularization; precision 0.250, recall 1.000. 
  Answer: According to the Methods section of Adam: A Method for Stochastic Optimization: At each step Adam updates an exponential moving average of the gradient, m_t, and an exponential moving average of the elementwise squared gradient, v_t. Adam divides each average by a term that depends on the decay rate and the step index, which is the bias correction. Accord...
- Hybrid (not a failure): lead section Methods | Adam: A Method for Stochastic Optimization; cited Methods | Adam: A Method for Stochastic Optimization, Abstract | Decoupled Weight Decay Regularization, Abstract | Adam: A Method for Stochastic Optimization, Results | Adam: A Method for Stochastic Optimization; precision 0.250, recall 1.000. 
  Answer: According to the Methods section of Adam: A Method for Stochastic Optimization: At each step Adam updates an exponential moving average of the gradient, m_t, and an exponential moving average of the elementwise squared gradient, v_t. Adam divides each average by a term that depends on the decay rate and the step index, which is the bias correction. Accord...

#### q21: What classification accuracy did the graph convolutional network report on Cora?

Expected answer: Accuracy on Cora is 81.5%.
Supporting sections: Results | Semi-Supervised Classification with Graph Convolutional Networks.

- Original (failure): lead section Abstract | Semi-Supervised Classification with Graph Convolutional Networks; cited Abstract | Semi-Supervised Classification with Graph Convolutional Networks, Results | Semi-Supervised Classification with Graph Convolutional Networks, Discussion | Learning Transferable Visual Models From Natural Language Supervision, Methods | Semi-Supervised Classification with Graph Convolutional Networks, Introduction | Semi-Supervised Classification with Graph Convolutional Networks; precision 0.200, recall 1.000. Lead citation is Abstract | Semi-Supervised Classification with Graph Convolutional Networks, which is not a supporting section.
  Answer: According to the Abstract section of Semi-Supervised Classification with Graph Convolutional Networks: The paper introduces a graph convolutional network for semi-supervised node classification. According to the Results section of Semi-Supervised Classification with Graph Convolutional Networks: On the standard splits, classification accuracy is 81.5% on...
- Rank-reweighted (not a failure): lead section Results | Semi-Supervised Classification with Graph Convolutional Networks; cited Results | Semi-Supervised Classification with Graph Convolutional Networks, Methods | Semi-Supervised Classification with Graph Convolutional Networks, Abstract | Semi-Supervised Classification with Graph Convolutional Networks, Results | Deep Residual Learning for Image Recognition; precision 0.250, recall 1.000. 
  Answer: According to the Results section of Semi-Supervised Classification with Graph Convolutional Networks: On the standard splits, classification accuracy is 81.5% on Cora, 70.3% on Citeseer, and 79.0% on Pubmed. Cora is the citation network with 2,708 documents and 7 classes. According to the Methods section of Semi-Supervised Classification with Graph Convol...
- Hybrid (not a failure): lead section Results | Semi-Supervised Classification with Graph Convolutional Networks; cited Results | Semi-Supervised Classification with Graph Convolutional Networks, Abstract | Semi-Supervised Classification with Graph Convolutional Networks, Methods | Semi-Supervised Classification with Graph Convolutional Networks, Results | Decoupled Weight Decay Regularization; precision 0.250, recall 1.000. 
  Answer: According to the Results section of Semi-Supervised Classification with Graph Convolutional Networks: On the standard splits, classification accuracy is 81.5% on Cora, 70.3% on Citeseer, and 79.0% on Pubmed. Cora is the citation network with 2,708 documents and 7 classes. According to the Abstract section of Semi-Supervised Classification with Graph Convo...

### Where hybrid search ranked a gold passage lower

On these questions the fused list placed the first gold passage below the rank-reweighted list, and source faithfulness fell.

#### q16: Why does dividing by the root of the second moment help when gradient coordinates have very different scales?

First relevant rank: rank-reweighted 1, hybrid 2. Source faithfulness 0.400 with rank reweighting, 0.200 with hybrid.

### Cross-encoder against rank reweighting

Both lists start from the promoted dense ranking. The cross-encoder rescores the top 30 chunks with `cross-encoder/ms-marco-MiniLM-L-6-v2` and reorders that head.

These questions are ones the cross-encoder placed the first gold passage above the rank-reweighted rank.

#### q30: When a few worked examples are placed in the prompt at test time, are the model weights updated with gradients?

Expected answer: No. In-context examples do not trigger a gradient update; the weights stay fixed.

First relevant rank: rank-reweighted 4, cross-encoder 2.

Rank-reweighted top 3:
- Rank 1 (not relevant, score 0.499), Adam: A Method for Stochastic Optimization / Discussion: The second-moment normalization makes the update scale-invariant to a diagonal rescaling of the gradients. Memory cost is linear in the number of parameters because only two running averages are stored. The paper presents Adam as combining AdaGrad's sparse-gradient behavior wi...
- Rank 2 (not relevant, score 0.454), Adam: A Method for Stochastic Optimization / Methods: At each step Adam updates an exponential moving average of the gradient, m_t, and an exponential moving average of the elementwise squared gradient, v_t. Because both averages are initialized at zero, the raw averages are biased toward zero early in training. Adam divides each...
- Rank 3 (not relevant, score 0.419), Adam: A Method for Stochastic Optimization / Introduction: Stochastic gradient descent uses one global learning rate. AdaGrad adapts rates from historical squared gradients but can decay too aggressively. RMSProp uses an exponential moving average of squared gradients to handle non-stationary objectives. Adam combines a moving average...

Cross-encoder top 3:
- Rank 1 (not relevant, score 5.525), Language Models are Few-Shot Learners / Abstract: GPT-3 is an autoregressive language model with 175 billion parameters. The paper studies in-context learning: the model is conditioned on a few demonstration examples in the prompt and is not updated by gradient steps at test time. Performance on many tasks rises with the numb...
- Rank 2 (relevant, score 2.429), Language Models are Few-Shot Learners / Introduction: Fine-tuning a large language model on each downstream dataset requires a labeled set and a separate gradient update for every task. In-context learning instead places the task description and a handful of examples in the input sequence. The model predicts the next tokens. Thos...
- Rank 3 (relevant, score 0.967), Language Models are Few-Shot Learners / Methods: The largest model has 175 billion parameters, 96 layers, and a hidden size of 12288, with 96 attention heads. Training minimizes next-token cross-entropy. The training mixture combines a filtered Common Crawl, WebText2, Books1, Books2, and English Wikipedia. At evaluation, zer...

#### q38: Why is adding an L2 penalty to the loss not the same as shrinking the weights by a constant factor when the optimizer is Adam?

Expected answer: The L2 penalty gradient is divided by Adam's coordinate-wise second moment, so it is not equivalent to multiplying the weights by a decay factor after the adaptive step.

First relevant rank: rank-reweighted 3, cross-encoder 1.

Rank-reweighted top 3:
- Rank 1 (not relevant, score 0.825), Decoupled Weight Decay Regularization / Abstract: The paper argues that L2 regularization and weight decay are not equivalent once the optimizer adapts the step size per coordinate, as Adam does. Decoupling weight decay from the adaptive gradient update yields AdamW. The change improves generalization relative to Adam with an...
- Rank 2 (not relevant, score 0.745), Decoupled Weight Decay Regularization / Discussion: The practical recommendation is to use decoupled weight decay whenever Adam is the optimizer, rather than adding an L2 term and expecting SGD's equivalence to hold. The analysis is about regularization of adaptive optimizers, not about graph convolution or protein folding. The...
- Rank 3 (relevant, score 0.739), Decoupled Weight Decay Regularization / Introduction: In plain stochastic gradient descent, adding an L2 penalty to the loss is the same as shrinking the weights by a constant factor, which is weight decay. That algebraic equivalence breaks for adaptive methods because the penalty gradient is divided by a coordinate-wise second m...

Cross-encoder top 3:
- Rank 1 (relevant, score 7.923), Decoupled Weight Decay Regularization / Introduction: In plain stochastic gradient descent, adding an L2 penalty to the loss is the same as shrinking the weights by a constant factor, which is weight decay. That algebraic equivalence breaks for adaptive methods because the penalty gradient is divided by a coordinate-wise second m...
- Rank 2 (not relevant, score 4.768), Decoupled Weight Decay Regularization / Abstract: The paper argues that L2 regularization and weight decay are not equivalent once the optimizer adapts the step size per coordinate, as Adam does. Decoupling weight decay from the adaptive gradient update yields AdamW. The change improves generalization relative to Adam with an...
- Rank 3 (not relevant, score 3.431), Decoupled Weight Decay Regularization / Discussion: The practical recommendation is to use decoupled weight decay whenever Adam is the optimizer, rather than adding an L2 term and expecting SGD's equivalence to hold. The analysis is about regularization of adaptive optimizers, not about graph convolution or protein folding. The...

On this question the cross-encoder placed the first gold passage lower, and source faithfulness fell.

#### q37: What is the name of the optimizer that decouples weight decay from the Adam update?

First relevant rank: rank-reweighted 1, cross-encoder 2. Source faithfulness 0.800 with rank reweighting, 0.600 with the cross-encoder.

## How to read the comparison

Use the retrieval table to separate TF-IDF, dense search, same-paper promotion, and hybrid fusion. Semantic-equal does not promote. Rank-reweighted promotes on the dense scores. Hybrid starts from that promoted list and fuses it with BM25, so a gain that rank-reweighted does not share comes from the lexical list. The cross-encoder row uses the rank-reweighted order as its candidate pool, so a gain that appears only on that row comes from reranking, not from a different first stage. Hierarchical retrieval is scored on the parent section after duplicate sentences collapse, and its answers are drawn from the subsection around the match. Use the answer table for the score-aware weights: gold weight mass and source faithfulness move when the same reader spends more of its sentence budget on the head of the list. The reader itself is shared, including the abstention rule, so an abstention gain on unanswerable questions is not a retrieval gain.

Rank reweighting can also drop a gold passage that the retriever placed at rank 5. When that happens, equal weights still quote it and rank weights do not. This run did not produce a case where the first gold passage sat at rank 5 or worse.

## Limitations

- Passages are condensed summaries written for this benchmark. They are grounded in the cited papers, and the gold labels are defined against the summaries. This is not a full-PDF benchmark and it does not score the PDF section detector.
- The default reader is extractive. It cannot synthesize two passages into a sentence that was not already written. It abstains when a named token is missing or appears only in a negation. LLM generation is implemented and off unless `--llm-answers` is set.
- Faithfulness is content-word coverage at a pre-specified threshold of 0.5, not a trained entailment model. A short sentence can look supported because its words happen to occur in another passage.
- The heuristic judge applies the rubric's anchors to those lexical rates. It is reproducible and it is not a substitute for the LLM judge or for a human rater.
- The rank-decay constant 0.3, BM25 k1=1.5, BM25 b=0.75, and the RRF constant 60 are the constants in the app. The cross-encoder pool is 30 and the model is cross-encoder/ms-marco-MiniLM-L-6-v2. Hierarchical context is capped at 1500 characters, and benchmark subsections are pairs of sentences because those passages have no headings. None of these was tuned on this dataset.
- No similarity cutoff was swept to maximize abstention. Doing that on the reported questions would leak the test set into the decision rule.

## Reproduce

```bash
python -m eval.test_metrics
python -m eval.run_eval
```

Per-question scores are written to `eval/results/per_question.jsonl`. Aggregates are written to `eval/results/summary.json`.
