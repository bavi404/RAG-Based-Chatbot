"""Evaluation corpus and questions for the scientific-paper RAG benchmark.

Passages are original condensed summaries of published results, written for this
benchmark. They are not verbatim paper text. Gold labels are defined against
these passages: a question is answerable only when the supporting passage states
the fact. Each passage records the paper it summarizes.
"""

from __future__ import annotations

PAPERS = [
    {
        "paper_id": "vaswani2017",
        "title": "Attention Is All You Need",
        "authors": "Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin",
        "year": 2017,
        "venue": "NeurIPS",
        "arxiv_id": "1706.03762",
    },
    {
        "paper_id": "devlin2019",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "authors": "Devlin, Chang, Lee, and Toutanova",
        "year": 2019,
        "venue": "NAACL",
        "arxiv_id": "1810.04805",
    },
    {
        "paper_id": "he2016",
        "title": "Deep Residual Learning for Image Recognition",
        "authors": "He, Zhang, Ren, and Sun",
        "year": 2016,
        "venue": "CVPR",
        "arxiv_id": "1512.03385",
    },
    {
        "paper_id": "kingma2015",
        "title": "Adam: A Method for Stochastic Optimization",
        "authors": "Kingma and Ba",
        "year": 2015,
        "venue": "ICLR",
        "arxiv_id": "1412.6980",
    },
    {
        "paper_id": "hochreiter1997",
        "title": "Long Short-Term Memory",
        "authors": "Hochreiter and Schmidhuber",
        "year": 1997,
        "venue": "Neural Computation",
        "arxiv_id": None,
    },
    {
        "paper_id": "kipf2017",
        "title": "Semi-Supervised Classification with Graph Convolutional Networks",
        "authors": "Kipf and Welling",
        "year": 2017,
        "venue": "ICLR",
        "arxiv_id": "1609.02907",
    },
    {
        "paper_id": "jumper2021",
        "title": "Highly accurate protein structure prediction with AlphaFold",
        "authors": "Jumper et al.",
        "year": 2021,
        "venue": "Nature",
        "arxiv_id": None,
    },
    {
        "paper_id": "brown2020",
        "title": "Language Models are Few-Shot Learners",
        "authors": "Brown et al.",
        "year": 2020,
        "venue": "NeurIPS",
        "arxiv_id": "2005.14165",
    },
    {
        "paper_id": "radford2021",
        "title": "Learning Transferable Visual Models From Natural Language Supervision",
        "authors": "Radford et al.",
        "year": 2021,
        "venue": "ICML",
        "arxiv_id": "2103.00020",
    },
    {
        "paper_id": "loshchilov2019",
        "title": "Decoupled Weight Decay Regularization",
        "authors": "Loshchilov and Hutter",
        "year": 2019,
        "venue": "ICLR",
        "arxiv_id": "1711.05101",
    },
]

_PAPER_BY_ID = {paper["paper_id"]: paper for paper in PAPERS}


def _passage(paper_id: str, section: str, text: str) -> dict:
    paper = _PAPER_BY_ID[paper_id]
    return {
        "passage_id": f"{paper_id}_{section.lower()}",
        "paper_id": paper_id,
        "title": paper["title"],
        "authors": paper["authors"],
        "year": paper["year"],
        "venue": paper["venue"],
        "arxiv_id": paper["arxiv_id"],
        "section": section,
        "text": " ".join(text.split()),
    }


PASSAGES = [
    _passage(
        "vaswani2017",
        "Abstract",
        """
        The authors propose the Transformer, a sequence transduction model that
        replaces recurrence and convolution with attention. The architecture is
        an encoder-decoder stack of self-attention and position-wise feed-forward
        layers. On machine translation it improves quality while using less
        sequential computation than recurrent models.
        """,
    ),
    _passage(
        "vaswani2017",
        "Introduction",
        """
        Recurrent encoder-decoder models generate a sequence one step at a time,
        which limits parallelization inside training examples. Attention had
        already been used on top of recurrent layers. This paper asks whether
        attention alone, without recurrence or convolution, is sufficient for
        sequence transduction. The design goal is a model that attends over the
        entire sentence in a single step.
        """,
    ),
    _passage(
        "vaswani2017",
        "Methods",
        """
        The encoder and the decoder each contain N=6 identical layers. Each
        layer uses multi-head self-attention with h=8 heads and a model dimension
        of d_model=512. The position-wise feed-forward inner width is 2048.
        Because the model contains no recurrence and no convolution, token order
        is injected with sinusoidal positional encodings of different frequencies.
        The big English-to-German model was trained for 3.5 days on 8 P100 GPUs.
        Optimization uses Adam with beta1=0.9, beta2=0.98, and epsilon=1e-9,
        with a warmup of 4000 steps and label smoothing of 0.1.
        """,
    ),
    _passage(
        "vaswani2017",
        "Results",
        """
        On the WMT 2014 English-to-German shared task, the big Transformer
        reaches 28.4 BLEU. On WMT 2014 English-to-French it reaches 41.8 BLEU.
        The English-German training data contain about 4.5 million sentence pairs.
        These scores exceeded the best previously reported single models on both
        shared tasks. The paper does not report an English-to-Czech BLEU score.
        """,
    ),
    _passage(
        "vaswani2017",
        "Discussion",
        """
        Individual attention heads specialize: some track syntactic dependencies
        and others attend to nearby positions. Dropping recurrence makes the
        model easier to parallelize across the time dimension than an RNN
        encoder-decoder. The authors note that attention still has a quadratic
        cost in sentence length. They do not claim a result on speech recognition.
        """,
    ),
    _passage(
        "devlin2019",
        "Abstract",
        """
        BERT pre-trains deep bidirectional Transformer encoders from unlabeled
        text, then fine-tunes one additional output layer for each downstream
        task. The pre-training objectives are a masked language model and a
        next-sentence prediction task. The resulting representations improve
        several language understanding benchmarks.
        """,
    ),
    _passage(
        "devlin2019",
        "Introduction",
        """
        Left-to-right language models see only previous tokens, so they are a
        poor fit for token-level tasks that need both directions. A bidirectional
        encoder can condition on left and right context at once. BERT is that
        encoder. Fine-tuning updates all pretrained parameters together with one
        new task head, rather than training a task model from scratch.
        """,
    ),
    _passage(
        "devlin2019",
        "Methods",
        """
        During masked-language-model pre-training, 15% of token positions are
        chosen. Of those chosen positions, 80% are replaced with the mask symbol,
        10% are replaced with a random vocabulary word, and 10% are left
        unchanged. Next-sentence prediction is trained on pairs that are the true
        next sentence half the time and a random sentence half the time. The
        pre-training corpus is the BooksCorpus, about 800 million words, plus
        English Wikipedia, about 2,500 million words. BERT-Base has 12 layers,
        hidden size 768, 12 attention heads, and 110 million parameters.
        BERT-Large has 24 layers, hidden size 1024, 16 attention heads, and
        340 million parameters.
        """,
    ),
    _passage(
        "devlin2019",
        "Results",
        """
        A single BERT-Large model reaches 93.2 F1 on the SQuAD v1.1 test set.
        The same fine-tuning recipe, with all pretrained weights updated, sets
        the state of the art on the GLUE benchmark. The paper's headline
        question-answering number is for SQuAD v1.1, not for the later
        unanswerable-question setting of SQuAD v2.0.
        """,
    ),
    _passage(
        "devlin2019",
        "Discussion",
        """
        Ablations show that the masked language model matters more than
        next-sentence prediction for most token-level tasks, while next-sentence
        prediction helps sentence-pair tasks. Larger models continue to improve
        accuracy on small labeled sets. The authors caution that the pre-training
        corpus is English Wikipedia and books, so the released checkpoints are
        not multilingual.
        """,
    ),
    _passage(
        "he2016",
        "Abstract",
        """
        Deeper plain networks are harder to train. The paper reformulates layers
        as residual functions of their inputs, using shortcut connections. On
        ImageNet, residual nets up to 152 layers are evaluated. An ensemble of
        residual nets achieves 3.57% error on the ImageNet test set and won the
        ILSVRC 2015 classification task. The paper also studies residual nets
        with 100 and 1000 layers on CIFAR-10.
        """,
    ),
    _passage(
        "he2016",
        "Introduction",
        """
        Stacking more layers can raise training error, not only validation error.
        The authors call this the degradation problem. It is not explained by
        vanishing gradients alone, because batch normalization was already in
        use. A residual reformulation makes it easier to learn a near-identity
        mapping, so added depth does not have to be used if it does not help.
        """,
    ),
    _passage(
        "he2016",
        "Methods",
        """
        A residual block computes a residual mapping and adds the block input
        through an identity shortcut. Identity shortcuts add no parameters when
        dimensions match. The ImageNet models are trained on 1.28 million images
        in 1000 classes. ResNet-152 uses 152 layers, which is eight times deeper
        than VGG nets while keeping lower complexity. Optimization is stochastic
        gradient descent with batch normalization. The paper does not report a
        top-5 error on CIFAR-100.
        """,
    ),
    _passage(
        "he2016",
        "Results",
        """
        A single ResNet-152 model has 4.49% top-5 error on the ImageNet
        validation set. An ensemble of six residual networks of different depths
        reaches 3.57% top-5 error on the ImageNet test set. That ensemble result
        took first place in the ILSVRC 2015 classification challenge. The
        152-layer single model already beat earlier ensemble entries on the
        validation comparison reported in the paper.
        """,
    ),
    _passage(
        "he2016",
        "Discussion",
        """
        Residual learning reverses the degradation pattern: the 34-layer residual
        net has lower training error than the 18-layer residual net, while the
        plain 34-layer net is worse than the plain 18-layer net. The authors
        interpret the shortcut as a way to keep a direct path for the signal.
        They do not present detection or medical-imaging results in this paper.
        """,
    ),
    _passage(
        "kingma2015",
        "Abstract",
        """
        Adam is a first-order stochastic optimizer that adapts the step size
        using estimates of the first moment and the second raw moment of the
        gradient. The estimates are bias-corrected. The method is aimed at
        problems with large data, high-dimensional parameters, sparse gradients,
        and non-stationary objectives.
        """,
    ),
    _passage(
        "kingma2015",
        "Introduction",
        """
        Stochastic gradient descent uses one global learning rate. AdaGrad adapts
        rates from historical squared gradients but can decay too aggressively.
        RMSProp uses an exponential moving average of squared gradients to handle
        non-stationary objectives. Adam combines a moving average of the gradient
        with a moving average of its square, and applies a bias correction to
        both averages because they start at zero.
        """,
    ),
    _passage(
        "kingma2015",
        "Methods",
        """
        At each step Adam updates an exponential moving average of the gradient,
        m_t, and an exponential moving average of the elementwise squared
        gradient, v_t. Because both averages are initialized at zero, the raw
        averages are biased toward zero early in training. Adam divides each
        average by a term that depends on the decay rate and the step index,
        which is the bias correction. The parameter update then uses the
        bias-corrected mean in the numerator and the square root of the
        bias-corrected second moment in the denominator. Recommended defaults
        are step size 0.001, beta1=0.9, beta2=0.999, and epsilon=1e-8.
        """,
    ),
    _passage(
        "kingma2015",
        "Results",
        """
        On logistic regression and a small multilayer network, Adam reaches
        lower training loss in fewer steps than SGD with momentum, AdaGrad, and
        RMSProp under the settings compared in the paper. The authors emphasize
        robustness of the default hyperparameters across the reported tasks
        rather than a single headline accuracy. No ImageNet top-5 number is
        reported.
        """,
    ),
    _passage(
        "kingma2015",
        "Discussion",
        """
        The second-moment normalization makes the update scale-invariant to a
        diagonal rescaling of the gradients. Memory cost is linear in the number
        of parameters because only two running averages are stored. The paper
        presents Adam as combining AdaGrad's sparse-gradient behavior with
        RMSProp's ability to track a changing objective. Weight-decay coupling
        is not the subject of this paper.
        """,
    ),
    _passage(
        "hochreiter1997",
        "Abstract",
        """
        Standard recurrent nets struggle to learn when relevant signals are
        separated by long time lags, because backpropagated error tends to
        vanish or explode. Long Short-Term Memory adds a memory cell whose
        error can flow across many steps without vanishing. Gates protect that
        cell from irrelevant inputs and outputs.
        """,
    ),
    _passage(
        "hochreiter1997",
        "Introduction",
        """
        Backpropagation through time unfolds a recurrent net into a deep
        feed-forward net. Error signals that must cross many time steps are
        repeatedly multiplied by the same Jacobian, so they vanish or explode.
        The practical symptom is that the net cannot bridge long time lags
        between an input cue and the output that depends on it. The authors
        design a cell that keeps a constant error path across time.
        """,
    ),
    _passage(
        "hochreiter1997",
        "Methods",
        """
        The memory cell is a linear unit with a self-connection of weight one,
        called the constant error carousel, so error can traverse it without
        repeated multiplication by a small derivative. An input gate multiplies
        the candidate update before it enters the cell. An output gate multiplies
        the cell state before it affects the rest of the network. The 1997
        architecture therefore has an input gate and an output gate. It does not
        include a forget gate. The forget gate, which can clear the cell, was
        introduced by later work and is not part of this model.
        """,
    ),
    _passage(
        "hochreiter1997",
        "Results",
        """
        On synthetic tasks that require remembering a cue across long noise-filled
        gaps, the memory-cell model solves lags on which backpropagation through
        time and related recurrent baselines fail. The experiments are controlled
        sequence problems, not large vocabulary translation and not ImageNet.
        The paper reports successful bridging of long time lags rather than a
        BLEU score.
        """,
    ),
    _passage(
        "hochreiter1997",
        "Discussion",
        """
        The constant error carousel is the component that stops the repeated
        shrinking of the error signal. Gates are there so the cell is not forced
        to absorb every input or to expose its state at every step. The 1997
        model does not include a forget gate. Subsequent architectures added a
        forget gate, and that change should not be read back into the 1997
        equations. The paper does not evaluate character-level language modeling.
        """,
    ),
    _passage(
        "kipf2017",
        "Abstract",
        """
        The paper introduces a graph convolutional network for semi-supervised
        node classification. The layer is a first-order approximation of a
        spectral graph convolution. Labels are observed for only a small fraction
        of nodes, and the model is trained by supervised loss on those nodes
        while using the full graph structure.
        """,
    ),
    _passage(
        "kipf2017",
        "Introduction",
        """
        Citation networks and similar graphs have a few labeled nodes and a large
        unlabeled remainder. Laplacian-based spectral filters are expensive and
        depend on a fixed graph Fourier basis. A localized first-order filter
        can be applied with sparse matrix products and does not require an
        eigendecomposition. The authors use that simplification as a practical
        graph convolution.
        """,
    ),
    _passage(
        "kipf2017",
        "Methods",
        """
        The layer propagation rule is a degree-normalized multiplication by the
        adjacency matrix with self-loops added. If A is the adjacency matrix,
        the model uses A-tilde = A + I before the symmetric normalization with
        the corresponding degree matrix. The citation-network experiments use a
        two-layer network. Training uses only 20 labels per class. For Cora,
        Citeseer, and Pubmed the chosen settings are dropout 0.5, L2 penalty
        5e-4, and 16 hidden units, optimized with Adam at learning rate 0.01
        for at most 200 epochs with early stopping. Cora itself has 2,708 nodes,
        5,429 edges, 1,433 features, and 7 classes. The paper does not use
        ImageNet.
        """,
    ),
    _passage(
        "kipf2017",
        "Results",
        """
        On the standard splits, classification accuracy is 81.5% on Cora, 70.3%
        on Citeseer, and 79.0% on Pubmed. Cora is the citation network with
        2,708 documents and 7 classes. The same model reaches 66.0% on NELL.
        Accuracy is the percentage of correctly classified nodes in a test set
        of 1,000 labeled examples. These figures are higher than the Planetoid
        baseline reported in the same table.
        """,
    ),
    _passage(
        "kipf2017",
        "Discussion",
        """
        Adding self-loops and renormalizing stops the spectrum of the filter
        from causing numerical trouble in a deep stack, though the main models
        are only two layers. Deeper stacks without further changes lose accuracy
        in the appendix experiments. The method assumes an undirected graph with
        bag-of-words node features. It is not a machine-translation model and
        reports no BLEU score.
        """,
    ),
    _passage(
        "jumper2021",
        "Abstract",
        """
        AlphaFold predicts a protein's three-dimensional structure from its amino
        acid sequence. The system was entered in CASP14, the 14th Critical
        Assessment of protein Structure Prediction. The paper reports that the
        model regularly reaches atomic accuracy even when no similar structure
        is known. The method is specific to proteins, not to RNA structures.
        """,
    ),
    _passage(
        "jumper2021",
        "Introduction",
        """
        Experimental structure determination has produced on the order of a
        hundred thousand unique protein structures, a small fraction of known
        sequences. Predicting the folded structure from sequence alone had
        remained unreliable when no homologous structure was available. CASP is
        a blind competition in which predictors do not see the experimental
        structure until after submission. AlphaFold was rebuilt for CASP14
        around a neural network that uses evolutionary and geometric information.
        """,
    ),
    _passage(
        "jumper2021",
        "Methods",
        """
        The network has two main stages. The Evoformer exchanges information
        between a multiple sequence alignment representation and a pair
        representation of residues. The structure module then maps that
        representation to three-dimensional coordinates of the protein. The
        model is recycled: a prediction can be fed back as an additional input.
        Inputs are the amino acid sequence and related sequences that form the
        alignment. The paper does not describe an RNA structure module.
        """,
    ),
    _passage(
        "jumper2021",
        "Results",
        """
        In CASP14, the best AlphaFold predictions had a median backbone accuracy
        of 0.96 Angstrom r.m.s.d.95, defined as the C-alpha root-mean-square
        deviation at 95% residue coverage. The paper describes this as accuracy
        competitive with experimental structures in a majority of cases, and
        well ahead of other CASP14 groups. The reported median is for protein
        domains in that assessment, not for RNA.
        """,
    ),
    _passage(
        "jumper2021",
        "Discussion",
        """
        The authors argue that the remaining errors concentrate on proteins
        without a deep alignment and on regions that are inherently flexible.
        They release the model so that structures can be predicted at proteome
        scale. The discussion does not claim a solved RNA-folding result, and it
        does not report a BLEU score or an ImageNet error.
        """,
    ),
    _passage(
        "brown2020",
        "Abstract",
        """
        GPT-3 is an autoregressive language model with 175 billion parameters.
        The paper studies in-context learning: the model is conditioned on a few
        demonstration examples in the prompt and is not updated by gradient
        steps at test time. Performance on many tasks rises with the number of
        in-context examples and with model scale.
        """,
    ),
    _passage(
        "brown2020",
        "Introduction",
        """
        Fine-tuning a large language model on each downstream dataset requires
        a labeled set and a separate gradient update for every task. In-context
        learning instead places the task description and a handful of examples
        in the input sequence. The model predicts the next tokens. Those
        in-context examples are used without a gradient update, and no weights
        are changed when they are shown. The authors scale this behavior from
        small models up to 175 billion parameters.
        """,
    ),
    _passage(
        "brown2020",
        "Methods",
        """
        The largest model has 175 billion parameters, 96 layers, and a hidden
        size of 12288, with 96 attention heads. Training minimizes
        next-token cross-entropy. The training mixture combines a filtered
        Common Crawl, WebText2, Books1, Books2, and English Wikipedia. At
        evaluation, zero-shot, one-shot, and few-shot prompts are compared.
        Few-shot prompts include several demonstrations, still without a
        gradient update. The paper does not fine-tune GPT-3 on ImageNet.
        """,
    ),
    _passage(
        "brown2020",
        "Results",
        """
        On tasks including translation, question answering, and arithmetic,
        few-shot prompts outperform one-shot and zero-shot prompts, and the gap
        is larger for the bigger models. The 175-billion-parameter model is the
        strongest in-context learner in the reported family. The paper does not
        report a WMT English-to-German BLEU of 28.4 for this model, and it does
        not report a SQuAD v1.1 F1 of 93.2.
        """,
    ),
    _passage(
        "brown2020",
        "Discussion",
        """
        The authors describe in-context learning as a property that emerges with
        scale rather than as a supervised fine-tuning result. They also document
        failure modes: the model can produce fluent but unsupported statements,
        and it absorbs biases present in the training mixture. No claim is made
        that the model was trained on a curated scientific-paper-only corpus.
        """,
    ),
    _passage(
        "radford2021",
        "Abstract",
        """
        CLIP learns visual representations from natural language supervision.
        A dataset of 400 million image-text pairs, called WIT, is used to train
        an image encoder and a text encoder with a contrastive objective. After
        pre-training, the text encoder can name visual categories it was not
        given classification labels for, which is the paper's zero-shot transfer
        setting.
        """,
    ),
    _passage(
        "radford2021",
        "Introduction",
        """
        Supervised vision models predict a fixed set of class indices, so a new
        category requires new labeled images. Captions already describe images
        in open vocabulary. The authors ask whether predicting which caption
        goes with which image, at large scale, yields features that transfer
        without dataset-specific training. The resulting encoders embed images
        and text in one shared space.
        """,
    ),
    _passage(
        "radford2021",
        "Methods",
        """
        In each training batch of 32,768 image-text pairs, the contrastive loss
        identifies the correct pairing among the batch. The image encoder is
        either a ResNet variant or a Vision Transformer, and the text encoder is
        a Transformer. Class names are embedded as text prompts when the model
        is used as a zero-shot classifier, and the image is assigned the class
        whose text embedding has the highest cosine similarity to the image
        embedding. The headline model is ViT-L/14 pre-trained for one extra
        epoch at 336-pixel resolution. The training set has 400 million pairs
        and is not the 1.28 million labeled ImageNet training images.
        """,
    ),
    _passage(
        "radford2021",
        "Results",
        """
        The ViT-L/14 model at 336-pixel resolution reaches 76.2% zero-shot top-1
        accuracy on ImageNet. That matches the accuracy of the original
        supervised ResNet-50 without using ImageNet's 1.28 million labeled
        training images. A smaller CLIP ResNet-50 encoder is substantially less
        accurate in the same zero-shot setting. The metric is top-1 accuracy,
        not top-5 error, and the system is not an ensemble of residual nets
        trained on ImageNet labels.
        """,
    ),
    _passage(
        "radford2021",
        "Discussion",
        """
        Zero-shot CLIP narrows the gap between ImageNet accuracy and accuracy on
        shifted images that share ImageNet's label set, but it still fails on
        some specialized tasks such as satellite-image classification. The
        authors warn that web-scale image-text data carry social biases. They
        do not report a CASP protein-structure score.
        """,
    ),
    _passage(
        "loshchilov2019",
        "Abstract",
        """
        The paper argues that L2 regularization and weight decay are not
        equivalent once the optimizer adapts the step size per coordinate, as
        Adam does. Decoupling weight decay from the adaptive gradient update
        yields AdamW. The change improves generalization relative to Adam with
        an L2 penalty in the loss.
        """,
    ),
    _passage(
        "loshchilov2019",
        "Introduction",
        """
        In plain stochastic gradient descent, adding an L2 penalty to the loss
        is the same as shrinking the weights by a constant factor, which is
        weight decay. That algebraic equivalence breaks for adaptive methods
        because the penalty gradient is divided by a coordinate-wise second
        moment. Shrinking weights inside the loss is therefore not the same
        operation as multiplying the weights by a decay factor after the
        adaptive step. The paper separates the two operations.
        """,
    ),
    _passage(
        "loshchilov2019",
        "Methods",
        """
        AdamW applies the usual Adam update from the loss gradient, then decays
        the weights directly by multiplying them by a factor that depends on the
        weight-decay coefficient and the learning rate. The weight-decay term is
        not added into the loss and is not rescaled by the second-moment
        estimate. The paper also studies this decoupled decay together with warm
        restarts of the learning rate. Default Adam moment coefficients are left
        as in Adam. The algorithm name for the decoupled form is AdamW.
        """,
    ),
    _passage(
        "loshchilov2019",
        "Results",
        """
        On the image-classification settings in the paper, AdamW with decoupled
        weight decay generalizes better than Adam with L2 regularization coupled
        into the loss. Warm restarts further improve the decoupled variant in
        the reported curves. The paper does not report a WMT BLEU score, a
        SQuAD F1, or a CASP backbone deviation.
        """,
    ),
    _passage(
        "loshchilov2019",
        "Discussion",
        """
        The practical recommendation is to use decoupled weight decay whenever
        Adam is the optimizer, rather than adding an L2 term and expecting SGD's
        equivalence to hold. The analysis is about regularization of adaptive
        optimizers, not about graph convolution or protein folding. The authors
        do not claim that beta2 should change from the Adam default.
        """,
    ),
]


QUESTIONS = [
    {
        "id": "q01",
        "paper_id": "vaswani2017",
        "category": "numeric",
        "question": "What BLEU score did the big Transformer reach on WMT 2014 English-to-German?",
        "expected_answer": "The big Transformer reaches 28.4 BLEU on WMT 2014 English-to-German.",
        "gold_passage_ids": ["vaswani2017_results"],
        "key_facts": ["28.4", "BLEU", "English-to-German"],
    },
    {
        "id": "q02",
        "paper_id": "vaswani2017",
        "category": "paraphrase",
        "question": "How does this sequence model represent token order even though it has neither recurrence nor convolution?",
        "expected_answer": "Token order is injected with sinusoidal positional encodings of different frequencies.",
        "gold_passage_ids": ["vaswani2017_methods"],
        "key_facts": ["sinusoidal", "positional"],
    },
    {
        "id": "q03",
        "paper_id": "vaswani2017",
        "category": "lexical",
        "question": "How many layers does the encoder contain, and how many attention heads does each layer use?",
        "expected_answer": "The encoder contains 6 layers, and each layer uses 8 attention heads.",
        "gold_passage_ids": ["vaswani2017_methods"],
        "key_facts": ["6", "8"],
    },
    {
        "id": "q04",
        "paper_id": "vaswani2017",
        "category": "multi",
        "question": "What English-to-German BLEU did the big model reach, and how long and on how many GPUs was that model trained?",
        "expected_answer": "The big model reaches 28.4 BLEU on English-to-German and was trained for 3.5 days on 8 P100 GPUs.",
        "gold_passage_ids": ["vaswani2017_results", "vaswani2017_methods"],
        "key_facts": ["28.4", "3.5 days", "8 P100"],
    },
    {
        "id": "q05",
        "paper_id": "devlin2019",
        "category": "numeric",
        "question": "What F1 score did a single BERT-Large model reach on the SQuAD v1.1 test set?",
        "expected_answer": "A single BERT-Large model reaches 93.2 F1 on the SQuAD v1.1 test set.",
        "gold_passage_ids": ["devlin2019_results"],
        "key_facts": ["93.2", "SQuAD v1.1"],
    },
    {
        "id": "q06",
        "paper_id": "devlin2019",
        "category": "paraphrase",
        "question": "When a token position is selected for the cloze-style pre-training objective, how often is it replaced by a mask symbol rather than by a random word or left as-is?",
        "expected_answer": "Of the selected positions, 80% are replaced with the mask symbol, 10% with a random word, and 10% are left unchanged.",
        "gold_passage_ids": ["devlin2019_methods"],
        "key_facts": ["80%", "10%", "mask"],
    },
    {
        "id": "q07",
        "paper_id": "devlin2019",
        "category": "lexical",
        "question": "How many parameters and layers does BERT-Base have?",
        "expected_answer": "BERT-Base has 110 million parameters and 12 layers.",
        "gold_passage_ids": ["devlin2019_methods"],
        "key_facts": ["110 million", "12 layers"],
    },
    {
        "id": "q08",
        "paper_id": "devlin2019",
        "category": "multi",
        "question": "Which two text collections were used for pre-training, and what SQuAD v1.1 F1 did BERT-Large reach?",
        "expected_answer": "Pre-training used the BooksCorpus and English Wikipedia. BERT-Large reaches 93.2 F1 on SQuAD v1.1.",
        "gold_passage_ids": ["devlin2019_methods", "devlin2019_results"],
        "key_facts": ["BooksCorpus", "Wikipedia", "93.2"],
    },
    {
        "id": "q09",
        "paper_id": "he2016",
        "category": "numeric",
        "question": "What top-5 test error did the ensemble of residual networks achieve on ImageNet?",
        "expected_answer": "The ensemble reaches 3.57% top-5 error on the ImageNet test set.",
        "gold_passage_ids": ["he2016_results"],
        "key_facts": ["3.57%", "top-5", "ImageNet test"],
    },
    {
        "id": "q10",
        "paper_id": "he2016",
        "category": "paraphrase",
        "question": "When several residual networks of different depths have their predictions combined, what share of ImageNet test images are still missed by the five highest-scoring class guesses?",
        "expected_answer": "The six-model ensemble still has 3.57% top-5 error on the ImageNet test set.",
        "gold_passage_ids": ["he2016_results"],
        "key_facts": ["3.57%", "top-5"],
    },
    {
        "id": "q11",
        "paper_id": "he2016",
        "category": "lexical",
        "question": "What is the single-model top-5 validation error of ResNet-152?",
        "expected_answer": "A single ResNet-152 model has 4.49% top-5 error on the ImageNet validation set.",
        "gold_passage_ids": ["he2016_results"],
        "key_facts": ["4.49%", "ResNet-152"],
    },
    {
        "id": "q12",
        "paper_id": "he2016",
        "category": "paraphrase",
        "question": "What training failure of plain deep networks does the identity shortcut address, and how does the block use the block input?",
        "expected_answer": "The identity shortcut addresses the degradation problem, in which added depth raises training error. The block adds the block input to a residual mapping.",
        "gold_passage_ids": ["he2016_introduction", "he2016_methods"],
        "key_facts": ["degradation", "identity shortcut"],
    },
    {
        "id": "q13",
        "paper_id": "kingma2015",
        "category": "lexical",
        "question": "What default values does Adam recommend for beta1, beta2, and epsilon?",
        "expected_answer": "The recommended defaults are beta1=0.9, beta2=0.999, and epsilon=1e-8.",
        "gold_passage_ids": ["kingma2015_methods"],
        "key_facts": ["0.9", "0.999", "1e-8"],
    },
    {
        "id": "q14",
        "paper_id": "kingma2015",
        "category": "paraphrase",
        "question": "Which two running statistics of the gradient are corrected for a zero start before they set the coordinate step?",
        "expected_answer": "Adam bias-corrects the moving average of the gradient and the moving average of the elementwise squared gradient.",
        "gold_passage_ids": ["kingma2015_methods", "kingma2015_introduction"],
        "key_facts": ["bias correction", "square"],
    },
    {
        "id": "q15",
        "paper_id": "kingma2015",
        "category": "numeric",
        "question": "What default step size does Adam recommend?",
        "expected_answer": "The recommended default step size is 0.001.",
        "gold_passage_ids": ["kingma2015_methods"],
        "key_facts": ["0.001"],
    },
    {
        "id": "q16",
        "paper_id": "kingma2015",
        "category": "paraphrase",
        "question": "Why does dividing by the root of the second moment help when gradient coordinates have very different scales?",
        "expected_answer": "Second-moment normalization makes the update invariant to a diagonal rescaling of the gradients.",
        "gold_passage_ids": ["kingma2015_discussion"],
        "key_facts": ["diagonal", "rescaling"],
    },
    {
        "id": "q17",
        "paper_id": "hochreiter1997",
        "category": "lexical",
        "question": "Does the 1997 Long Short-Term Memory include a forget gate?",
        "expected_answer": "No. The 1997 architecture has an input gate and an output gate, and it does not include a forget gate.",
        "gold_passage_ids": ["hochreiter1997_methods", "hochreiter1997_discussion"],
        "key_facts": ["does not include a forget gate", "input gate", "output gate"],
    },
    {
        "id": "q18",
        "paper_id": "hochreiter1997",
        "category": "paraphrase",
        "question": "What name is given to the unit self-connection that lets error cross many time steps without being repeatedly shrunk?",
        "expected_answer": "It is called the constant error carousel, a self-connection of weight one.",
        "gold_passage_ids": ["hochreiter1997_methods", "hochreiter1997_discussion"],
        "key_facts": ["constant error carousel"],
    },
    {
        "id": "q19",
        "paper_id": "hochreiter1997",
        "category": "paraphrase",
        "question": "Which recurrent training failure, caused by repeated multiplication of the error by a Jacobian, is this memory cell meant to avoid?",
        "expected_answer": "The cell is meant to avoid vanishing or exploding error across long time lags in backpropagation through time.",
        "gold_passage_ids": ["hochreiter1997_introduction", "hochreiter1997_abstract"],
        "key_facts": ["vanish", "long time lags"],
    },
    {
        "id": "q20",
        "paper_id": "hochreiter1997",
        "category": "numeric",
        "question": "What kind of tasks showed that the memory cell can bridge lags where backpropagation through time fails?",
        "expected_answer": "Synthetic tasks that require remembering a cue across long noise-filled gaps.",
        "gold_passage_ids": ["hochreiter1997_results"],
        "key_facts": ["noise-filled", "backpropagation through time"],
    },
    {
        "id": "q21",
        "paper_id": "kipf2017",
        "category": "numeric",
        "question": "What classification accuracy did the graph convolutional network report on Cora?",
        "expected_answer": "Accuracy on Cora is 81.5%.",
        "gold_passage_ids": ["kipf2017_results"],
        "key_facts": ["81.5%", "Cora"],
    },
    {
        "id": "q22",
        "paper_id": "kipf2017",
        "category": "paraphrase",
        "question": "On the citation-network benchmark with 2,708 documents and seven classes, what percentage of held-out nodes were classified correctly?",
        "expected_answer": "On Cora, which has 2,708 documents and 7 classes, accuracy is 81.5%.",
        "gold_passage_ids": ["kipf2017_results"],
        "key_facts": ["81.5%"],
    },
    {
        "id": "q23",
        "paper_id": "kipf2017",
        "category": "paraphrase",
        "question": "Before the symmetric degree normalization, what is added to the adjacency matrix?",
        "expected_answer": "Self-loops are added, so the model uses A-tilde = A + I.",
        "gold_passage_ids": ["kipf2017_methods"],
        "key_facts": ["A + I", "self-loops"],
    },
    {
        "id": "q24",
        "paper_id": "kipf2017",
        "category": "multi",
        "question": "How many labels per class were used in training, and what accuracies were reported on Cora and Citeseer?",
        "expected_answer": "Training uses 20 labels per class. Accuracy is 81.5% on Cora and 70.3% on Citeseer.",
        "gold_passage_ids": ["kipf2017_methods", "kipf2017_results"],
        "key_facts": ["20 labels", "81.5%", "70.3%"],
    },
    {
        "id": "q25",
        "paper_id": "jumper2021",
        "category": "numeric",
        "question": "What median backbone accuracy did AlphaFold's best predictions reach in CASP14?",
        "expected_answer": "The median backbone accuracy was 0.96 Angstrom r.m.s.d.95.",
        "gold_passage_ids": ["jumper2021_results"],
        "key_facts": ["0.96", "r.m.s.d.95"],
    },
    {
        "id": "q26",
        "paper_id": "jumper2021",
        "category": "paraphrase",
        "question": "Which two stages turn a multiple sequence alignment and residue-pair features into three-dimensional atomic coordinates?",
        "expected_answer": "The Evoformer updates the alignment and pair representations, and the structure module maps them to three-dimensional coordinates.",
        "gold_passage_ids": ["jumper2021_methods"],
        "key_facts": ["Evoformer", "structure module"],
    },
    {
        "id": "q27",
        "paper_id": "jumper2021",
        "category": "lexical",
        "question": "What molecule does AlphaFold take as input when predicting a structure?",
        "expected_answer": "It takes an amino acid sequence, together with related sequences in a multiple sequence alignment.",
        "gold_passage_ids": ["jumper2021_methods", "jumper2021_abstract"],
        "key_facts": ["amino acid sequence"],
    },
    {
        "id": "q28",
        "paper_id": "jumper2021",
        "category": "multi",
        "question": "Which blind competition evaluated AlphaFold, and what median backbone deviation did the best predictions achieve there?",
        "expected_answer": "AlphaFold was evaluated in CASP14, where the best predictions had a median backbone accuracy of 0.96 Angstrom r.m.s.d.95.",
        "gold_passage_ids": ["jumper2021_abstract", "jumper2021_results"],
        "key_facts": ["CASP14", "0.96"],
    },
    {
        "id": "q29",
        "paper_id": "brown2020",
        "category": "numeric",
        "question": "How many parameters does the largest GPT-3 model have?",
        "expected_answer": "The largest GPT-3 model has 175 billion parameters.",
        "gold_passage_ids": ["brown2020_abstract", "brown2020_introduction", "brown2020_methods"],
        "key_facts": ["175 billion"],
    },
    {
        "id": "q30",
        "paper_id": "brown2020",
        "category": "paraphrase",
        "question": "When a few worked examples are placed in the prompt at test time, are the model weights updated with gradients?",
        "expected_answer": "No. In-context examples do not trigger a gradient update; the weights stay fixed.",
        "gold_passage_ids": ["brown2020_introduction", "brown2020_methods"],
        "key_facts": ["without a gradient update"],
    },
    {
        "id": "q31",
        "paper_id": "brown2020",
        "category": "lexical",
        "question": "Which datasets make up the GPT-3 training mixture?",
        "expected_answer": "The mixture combines a filtered Common Crawl, WebText2, Books1, Books2, and English Wikipedia.",
        "gold_passage_ids": ["brown2020_methods"],
        "key_facts": ["Common Crawl", "WebText2", "Books1", "Books2", "Wikipedia"],
    },
    {
        "id": "q32",
        "paper_id": "brown2020",
        "category": "multi",
        "question": "How many layers and what hidden size does the 175-billion-parameter model use, and does few-shot prompting update its weights?",
        "expected_answer": "The 175-billion-parameter model has 96 layers and hidden size 12288. Few-shot prompting does not update weights.",
        "gold_passage_ids": ["brown2020_methods", "brown2020_introduction"],
        "key_facts": ["96 layers", "12288", "without a gradient update"],
    },
    {
        "id": "q33",
        "paper_id": "radford2021",
        "category": "numeric",
        "question": "How many image-text pairs are in the WIT dataset used to train CLIP?",
        "expected_answer": "WIT contains 400 million image-text pairs.",
        "gold_passage_ids": ["radford2021_abstract", "radford2021_methods"],
        "key_facts": ["400 million"],
    },
    {
        "id": "q34",
        "paper_id": "radford2021",
        "category": "numeric",
        "question": "What zero-shot top-1 ImageNet accuracy does ViT-L/14 at 336-pixel resolution reach?",
        "expected_answer": "It reaches 76.2% zero-shot top-1 accuracy on ImageNet.",
        "gold_passage_ids": ["radford2021_results"],
        "key_facts": ["76.2%"],
    },
    {
        "id": "q35",
        "paper_id": "radford2021",
        "category": "paraphrase",
        "question": "How can the model assign an image to a category name it never saw as a classification label during training?",
        "expected_answer": "The category name is embedded as text, and the image is assigned the name whose text embedding has the highest cosine similarity to the image embedding.",
        "gold_passage_ids": ["radford2021_methods"],
        "key_facts": ["cosine similarity", "text"],
    },
    {
        "id": "q36",
        "paper_id": "radford2021",
        "category": "lexical",
        "question": "What batch size is used for CLIP's contrastive loss?",
        "expected_answer": "Each contrastive batch contains 32,768 image-text pairs.",
        "gold_passage_ids": ["radford2021_methods"],
        "key_facts": ["32,768"],
    },
    {
        "id": "q37",
        "paper_id": "loshchilov2019",
        "category": "lexical",
        "question": "What is the name of the optimizer that decouples weight decay from the Adam update?",
        "expected_answer": "The decoupled form is called AdamW.",
        "gold_passage_ids": ["loshchilov2019_abstract", "loshchilov2019_methods"],
        "key_facts": ["AdamW"],
    },
    {
        "id": "q38",
        "paper_id": "loshchilov2019",
        "category": "paraphrase",
        "question": "Why is adding an L2 penalty to the loss not the same as shrinking the weights by a constant factor when the optimizer is Adam?",
        "expected_answer": "The L2 penalty gradient is divided by Adam's coordinate-wise second moment, so it is not equivalent to multiplying the weights by a decay factor after the adaptive step.",
        "gold_passage_ids": ["loshchilov2019_introduction"],
        "key_facts": ["second moment", "not the same"],
    },
    {
        "id": "q39",
        "paper_id": "loshchilov2019",
        "category": "paraphrase",
        "question": "In the decoupled algorithm, is the weight-decay term rescaled by the second-moment estimate?",
        "expected_answer": "No. The weight-decay term is applied directly to the weights and is not rescaled by the second-moment estimate.",
        "gold_passage_ids": ["loshchilov2019_methods"],
        "key_facts": ["not rescaled", "second-moment"],
    },
    {
        "id": "q40",
        "paper_id": "loshchilov2019",
        "category": "multi",
        "question": "Which learning-rate schedule is studied together with decoupled weight decay, and does AdamW generalize better than coupled L2 in the reported image-classification settings?",
        "expected_answer": "Warm restarts are studied with decoupled weight decay. AdamW generalizes better than Adam with L2 coupled into the loss.",
        "gold_passage_ids": ["loshchilov2019_methods", "loshchilov2019_results"],
        "key_facts": ["warm restarts", "generalizes better"],
    },
    {
        "id": "q41",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What BLEU score did the big Transformer reach on WMT 2014 English-to-Czech?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": ["vaswani2017_results"],
    },
    {
        "id": "q42",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What F1 score did BERT-Large reach on the SQuAD v2.0 test set?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": ["devlin2019_results"],
    },
    {
        "id": "q43",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What top-5 error did ResNet-152 report on CIFAR-100?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": ["he2016_methods"],
    },
    {
        "id": "q44",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What median backbone accuracy did AlphaFold report on RNA structures in CASP14?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": ["jumper2021_results"],
    },
    {
        "id": "q45",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What CRISPR-Cas9 indel rate did the authors report in human embryos?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": [],
    },
    {
        "id": "q46",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What efficacy did the mRNA-1273 vaccine show against symptomatic infection in the pivotal trial?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": [],
    },
    {
        "id": "q47",
        "paper_id": None,
        "category": "unanswerable",
        "question": "How many exoplanets did the Kepler pipeline confirm in this study?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": [],
    },
    {
        "id": "q48",
        "paper_id": None,
        "category": "unanswerable",
        "question": "What learning rate did the authors use to fine-tune CLIP on the CASP14 protein targets?",
        "expected_answer": "The paper does not provide sufficient information to answer this question.",
        "gold_passage_ids": [],
        "key_facts": [],
        "near_miss_passage_ids": [],
    },
]


def passages_by_id() -> dict:
    return {passage["passage_id"]: passage for passage in PASSAGES}


def validate() -> None:
    known = set(passages_by_id())
    if len(PASSAGES) != len(known):
        raise ValueError("Duplicate passage ids")
    if not (30 <= len(QUESTIONS) <= 50):
        raise ValueError(f"Expected 30-50 questions, found {len(QUESTIONS)}")
    for question in QUESTIONS:
        missing = [pid for pid in question["gold_passage_ids"] if pid not in known]
        if missing:
            raise ValueError(f"{question['id']} cites unknown passages {missing}")
        for pid in question.get("near_miss_passage_ids", []):
            if pid not in known:
                raise ValueError(f"{question['id']} near-miss {pid} is unknown")
        unanswerable = question["category"] == "unanswerable"
        if unanswerable and question["gold_passage_ids"]:
            raise ValueError(f"{question['id']} is unanswerable but has gold passages")
        if not unanswerable and not question["gold_passage_ids"]:
            raise ValueError(f"{question['id']} is answerable but has no gold passages")
        if not unanswerable and not question["key_facts"]:
            raise ValueError(f"{question['id']} is missing key facts")


validate()
