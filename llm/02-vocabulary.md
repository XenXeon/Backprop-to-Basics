# 2 · LLM Vocabulary: definitions of every term

> **How to use this page.** Every term gets three things:
>
> - a **📘 Definition**: the precise, textbook statement you'd write in an exam;
> - an **💬 In plain English** explanation of what it means;
> - a pointer to **where it's first used** in a worked example.
>
> You don't need to memorise it now. Skim it once, then come back whenever a word in a lesson is unclear. Every lesson links here.

[⬅ What is an LLM](01-what-is-an-llm.md) · [LLM home](README.md) · [Next: Example 1 ➡](03-example-1-counting-language-model.md)

---

![What happens inside an LLM](images/01_llm_pipeline.png)

## Index

| Section | Terms |
|---|---|
| [A · Math background](#a--math-background) | [vector](#vector), [matrix multiplication](#matrix-multiplication), [dot product](#dot-product), [norm](#euclidean-norm), [cosine similarity](#cosine-similarity), [one-hot vector](#one-hot-vector), [probability distribution](#probability-distribution), [conditional probability](#conditional-probability), [chain rule of probability](#chain-rule-of-probability), [exponential and logarithm](#exponential-and-natural-logarithm), [softmax](#softmax), [sigmoid](#logistic-sigmoid), [KL divergence](#kullbackleibler-kl-divergence), [gradient](#gradient), [chain rule of calculus](#chain-rule-of-calculus) |
| [B · Text and tokens](#b--text-and-tokens) | [corpus](#corpus), [token](#token), [vocabulary](#vocabulary), [tokenizer](#tokenizer), [byte-pair encoding](#byte-pair-encoding-bpe), [token ID](#token-id), [special token](#special-tokens), [context window](#context-window) |
| [C · Language models](#c--language-models) | [language model](#language-model), [n-gram / bigram](#n-gram-and-bigram-model), [Markov assumption](#markov-assumption), [maximum likelihood](#maximum-likelihood-estimate-mle), [smoothing](#add-one-laplace-smoothing), [cross-entropy](#cross-entropy-loss), [perplexity](#perplexity), [autoregressive generation](#autoregressive-generation), [LLM](#large-language-model-llm), [parameter](#parameter-weight), [neural network](#neural-network) |
| [D · Vectors and meaning](#d--vectors-and-meaning) | [embedding](#embedding-and-embedding-matrix), [unembedding](#unembedding-output-matrix), [logit](#logit), [parameter sharing](#parameter-sharing), [bag of words](#bag-of-words), [linear representation hypothesis](#linear-representation-hypothesis), [feature](#feature), [superposition](#superposition), [polysemantic neuron](#polysemantic-neuron), [sparse autoencoder](#sparse-autoencoder-sae) |
| [E · Attention](#e--attention) | [query, key, value](#query-key-value), [self-attention](#self-attention), [attention score](#attention-score), [scaled dot-product attention](#scaled-dot-product-attention), [causal mask](#causal-mask), [attention weights](#attention-weights), [attention head](#attention-head), [multi-head attention](#multi-head-attention), [grouped-query attention](#grouped-query-attention-gqa), [permutation invariance](#permutation-invariance), [induction head](#induction-head) |
| [F · The transformer](#f--the-transformer) | [transformer](#transformer), [positional encoding](#positional-encoding), [RoPE](#rotary-position-embedding-rope), [MLP](#mlp-feed-forward-layer), [neuron](#neuron), [ReLU / GELU](#activation-function-relu-gelu-swiglu), [residual connection](#residual-connection), [residual stream](#residual-stream), [LayerNorm / RMSNorm](#layer-normalisation-layernorm-and-rmsnorm), [transformer block](#transformer-block), [decoder-only (GPT)](#decoder-only-transformer-gpt), [activations](#activations), [mixture of experts](#mixture-of-experts-moe) |
| [G · Memory](#g--memory) | [parametric memory](#parametric-memory), [key–value memory](#keyvalue-memory-mlp-view), [in-context memory](#in-context-memory), [in-context learning](#in-context-learning), [KV cache](#kv-cache), [stateless](#stateless-model), [RAG](#retrieval-augmented-generation-rag) |
| [H · Training](#h--training) | [loss function](#loss-function), [gradient descent](#gradient-descent-and-sgd), [learning rate](#learning-rate), [backpropagation](#backpropagation), [Adam](#adam-adamw), [teacher forcing](#teacher-forcing), [pre-training](#pre-training-and-base-model), [FLOPs and compute](#flops-and-training-compute), [scaling laws](#scaling-laws), [overfitting](#overfitting-and-generalisation), [SFT](#supervised-fine-tuning-sft), [chat template](#chat-template), [reward model](#reward-model-and-bradleyterry), [RLHF](#rlhf), [PPO](#ppo), [DPO](#dpo), [RLVR](#rl-with-verifiable-rewards-rlvr), [GRPO](#grpo) |
| [I · Generation and use](#i--generation-and-use) | [system prompt](#system-prompt), [prefill and decode](#prefill-and-decode), [greedy decoding](#greedy-decoding), [sampling](#sampling), [temperature](#temperature), [top-k](#top-k-sampling), [top-p](#top-p-nucleus-sampling), [stop token](#stop-token), [chain of thought](#chain-of-thought-cot), [test-time compute](#test-time-compute), [self-consistency](#self-consistency), [tool use](#tool-use-function-calling), [agent](#agent), [hallucination](#hallucination), [prompt injection](#prompt-injection) |
| [J · Hardware and efficiency](#j--hardware-and-efficiency) | [GPU](#gpu-and-accelerator), [memory bandwidth](#memory-bandwidth), [arithmetic intensity](#arithmetic-intensity), [precision (fp32, bf16)](#floating-point-precision), [quantisation](#quantisation), [FlashAttention](#flashattention), [batching](#batching), [speculative decoding](#speculative-decoding), [parallelism](#data-tensor-and-pipeline-parallelism), [LoRA](#lora-low-rank-adaptation), [distillation](#distillation), [benchmark contamination](#benchmark-contamination) |

---

## A · Math background

#### Vector
📘 **Definition.** An ordered list of $d$ real numbers, $x = (x_1,\dots,x_d)\in\mathbb R^d$. In this folder vectors are **row vectors**, so a vector times a matrix is written $xW$.

💬 **In plain English:** a point, or an arrow, in a space with $d$ directions. An LLM represents every token as one (768 numbers in GPT-2 small).

**First used in:** [Example 2](04-example-2-tokens-and-embeddings.md).

#### Matrix multiplication
📘 **Definition.** For $A\in\mathbb R^{m\times k}$ and $B\in\mathbb R^{k\times n}$, $C = AB\in\mathbb R^{m\times n}$ with $C_{ij} = \sum_{l=1}^{k}A_{il}B_{lj}$: entry $(i,j)$ is the dot product of row $i$ of $A$ and column $j$ of $B$.

💬 **In plain English:** the operation that does almost all of an LLM's work. Multiplying a token vector by a weight matrix gives a new vector, and each output number is a weighted sum of the inputs.

**First used in:** [Example 3](05-example-3-self-attention.md).

#### Dot product
📘 **Definition.** $a\cdot b = \sum_{j=1}^{d}a_jb_j = \lVert a\rVert\,\lVert b\rVert\cos\theta$, where $\theta$ is the angle between $a$ and $b$.

💬 **In plain English:** one number that measures how much two vectors point the same way. Big and positive means "similar", zero means "unrelated", negative means "opposite". Attention scores and logits are dot products.

**First used in:** [Example 2](04-example-2-tokens-and-embeddings.md).

#### Euclidean norm
📘 **Definition.** $\lVert x\rVert = \sqrt{x\cdot x} = \sqrt{x_1^2+\dots+x_d^2}$.

💬 **In plain English:** the length of the arrow.

#### Cosine similarity
📘 **Definition.** $\cos(a,b) = \dfrac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}\in[-1,1]$.

💬 **In plain English:** the dot product with the lengths divided out, so only the direction counts. Used to compare embeddings, and in vector search for RAG.

**First used in:** [Example 2, step 3](04-example-2-tokens-and-embeddings.md#step-3--scores-for-dog-a-sentence-we-have-never-seen).

#### One-hot vector
📘 **Definition.** For index $i$ in $\lbrace 0,\dots,V-1\rbrace$, the vector $\mathbf 1_i\in\lbrace 0,1\rbrace^V$ with a single 1 in position $i$.

💬 **In plain English:** a vector that just says "it's item number $i$" and nothing else. Training targets are one-hot vectors.

**First used in:** [Example 2](04-example-2-tokens-and-embeddings.md).

#### Probability distribution
📘 **Definition.** For a finite set $\mathcal V$, a function $P:\mathcal V\to[0,1]$ with $\sum_{v\in\mathcal V}P(v) = 1$.

💬 **In plain English:** a list of chances, one per possible outcome, adding up to 100%. An LLM outputs one over its whole vocabulary at every step.

#### Conditional probability
📘 **Definition.** $P(B\mid A) = \dfrac{P(A, B)}{P(A)}$ for $P(A)>0$.

💬 **In plain English:** "how likely is $B$, given that we already know $A$?" Here: how likely is this next token, given the text so far.

**First used in:** [Example 1](03-example-1-counting-language-model.md).

#### Chain rule of probability
📘 **Definition.** $P(t_1,\dots,t_n) = \prod_{k=1}^{n}P(t_k\mid t_1,\dots,t_{k-1})$.

💬 **In plain English:** the chance of a whole sentence is the chance of the first word, times the chance of the second given the first, and so on. This is why predicting **one next token** is enough to model whole texts.

**First used in:** [Lesson 1](01-what-is-an-llm.md), [Example 1](03-example-1-counting-language-model.md).

#### Exponential and natural logarithm
📘 **Definition.** $e^{u} = \exp(u)$ with $e\approx2.718$; $\ln$ is its inverse, $\ln(e^u) = u$. Key facts: $e^u>0$ always; $\ln(ab) = \ln a+\ln b$; $\ln 1 = 0$; $\ln p<0$ for $0<p<1$.

💬 **In plain English:** $\exp$ turns any score into a positive number (used in softmax). $\ln$ turns products of probabilities into sums (used in the loss).

#### Softmax
📘 **Definition.** $\text{softmax}:\mathbb R^V\to\Delta^{V}$, $\text{softmax}(z)_v = \dfrac{e^{z_v}}{\sum_{u=1}^{V}e^{z_u}}$. It's unchanged by adding a constant to all $z_v$.

💬 **In plain English:** turns any list of scores into probabilities: bigger score, bigger share. Used for next-token probabilities and for attention weights.

**First used in:** [Example 2, step 2](04-example-2-tokens-and-embeddings.md#step-2--softmax-turns-scores-into-probabilities).

#### Logistic sigmoid
📘 **Definition.** $\sigma(u) = \dfrac{1}{1+e^{-u}}\in(0,1)$. It's the two-option softmax: $\sigma(a-b) = \dfrac{e^{a}}{e^{a}+e^{b}}$.

💬 **In plain English:** squashes any number into a probability. Used to turn a reward difference into "probability that answer A is preferred".

**First used in:** [Example 6, part D](08-example-6-training.md#part-d--learning-from-preferences-rlhf-and-dpo).

#### Kullback–Leibler (KL) divergence
📘 **Definition.** $\text{KL}(P\parallel Q) = \sum_{y}P(y)\ln\dfrac{P(y)}{Q(y)}$. It's $\ge0$, and $=0$ iff $P = Q$. It is not symmetric.

💬 **In plain English:** how different two probability distributions are. RLHF uses it as a leash, so the fine-tuned model can't drift too far from the original.

**First used in:** [Example 6](08-example-6-training.md).

#### Gradient
📘 **Definition.** For $f:\mathbb R^m\to\mathbb R$, $\nabla f(\theta) = \left(\dfrac{\partial f}{\partial\theta_1},\dots,\dfrac{\partial f}{\partial\theta_m}\right)$: the direction of steepest increase of $f$.

💬 **In plain English:** for each knob, which way to turn it (and how strongly) to make the error grow. Training turns every knob the other way.

**First used in:** [Example 6](08-example-6-training.md).

#### Chain rule of calculus
📘 **Definition.** If $y = g(u)$ and $u = h(x)$, then $\dfrac{dy}{dx} = \dfrac{dy}{du}\cdot\dfrac{du}{dx}$ (with Jacobian matrices for vectors).

💬 **In plain English:** to know how a far-away knob affects the error, multiply the effects along the path between them. Backpropagation is this rule applied systematically.

**First used in:** [Example 6, step 4](08-example-6-training.md#step-4--backpropagation-pass-the-blame-further-back).

---

## B · Text and tokens

#### Corpus
📘 **Definition.** The collection of documents used to train a model.

💬 **In plain English:** everything the model reads while learning. For frontier LLMs that's trillions of tokens of web pages, books, code and more.

**First used in:** [Example 1](03-example-1-counting-language-model.md).

#### Token
📘 **Definition.** An element of a model's vocabulary: a string of one or more characters (or bytes) that the tokenizer treats as one unit.

💬 **In plain English:** a word or a piece of a word. English averages roughly ¾ of a word per token.

**First used in:** [Lesson 1](01-what-is-an-llm.md).

#### Vocabulary
📘 **Definition.** The finite set $\mathcal V$ of all tokens, of size $V = |\mathcal V|$ (GPT-2: 50 257).

💬 **In plain English:** the model's complete list of building blocks. It can only read and write these.

#### Tokenizer
📘 **Definition.** A deterministic map from text to a sequence of token IDs (encoding), with an inverse map back to text (decoding).

💬 **In plain English:** the chopper that turns text into numbered pieces before the model sees it.

**First used in:** [Example 2](04-example-2-tokens-and-embeddings.md).

#### Byte-pair encoding (BPE)
📘 **Definition.** Build the vocabulary by starting from single characters/bytes and repeatedly adding the merge of the most frequent adjacent symbol pair in the corpus. Encode new text by applying the learned merges in order.

💬 **In plain English:** glue together the pieces that appear next to each other most often, again and again. Common words end up as one token, rare words as a few.

**First used in:** [Example 2, BPE by hand](04-example-2-tokens-and-embeddings.md#bpe-by-hand).

#### Token ID
📘 **Definition.** The integer index $i\in\lbrace 0,\dots,V-1\rbrace$ of a token in the vocabulary.

💬 **In plain English:** the token's number in the list. "␣cat" is 3797 in GPT-2.

#### Special tokens
📘 **Definition.** Reserved tokens that never come from ordinary text: start/end of text (`<s>`, `<|endoftext|>`), role markers in chat templates, padding.

💬 **In plain English:** control signals, such as "a new document starts here" or "the assistant's turn is over".

**First used in:** [Example 1](03-example-1-counting-language-model.md) (`<s>`).

#### Context window
📘 **Definition.** The maximum number of tokens $n_{\max}$ that the model can process (attend over) in one sequence.

💬 **In plain English:** how much text the model can "see" at once: its short-term memory span.

**First used in:** [Example 3](05-example-3-self-attention.md).

---

## C · Language models

#### Language model
📘 **Definition.** A probability distribution over token sequences, in practice specified by next-token conditionals $P_\theta(t_k\mid t_{<k})$.

💬 **In plain English:** a machine that, given some text, says how likely each possible next token is.

**First used in:** [Lesson 1](01-what-is-an-llm.md).

#### n-gram and bigram model
📘 **Definition.** A language model with $P(t_k\mid t_{<k}) = P(t_k\mid t_{k-n+1},\dots,t_{k-1})$, usually estimated by counting. A bigram model has $n = 2$.

💬 **In plain English:** predict the next word from only the last one (bigram) or last few words, using a table of counts.

**First used in:** [Example 1](03-example-1-counting-language-model.md).

#### Markov assumption
📘 **Definition.** The assumption that the next state depends only on a fixed number of most recent states.

💬 **In plain English:** "only the recent past matters". It's what makes n-grams simple, and what makes them weak.

#### Maximum-likelihood estimate (MLE)
📘 **Definition.** $\hat\theta = \arg\max_\theta\prod_i P_\theta(\text{data}_i)$, equivalently $\arg\min_\theta -\sum_i\ln P_\theta(\text{data}_i)$.

💬 **In plain English:** choose the settings that make the training data as unsurprising as possible. For counts, that's "count ÷ total". For LLMs, it's minimising cross-entropy.

**First used in:** [Example 1, step 3](03-example-1-counting-language-model.md#step-3--divide-counts-become-probabilities).

#### Add-one (Laplace) smoothing
📘 **Definition.** $P(B\mid A) = \dfrac{\text{count}(AB)+1}{\text{count}(A\cdot)+V}$.

💬 **In plain English:** pretend you saw everything once more than you did, so nothing gets probability exactly zero.

#### Cross-entropy loss
📘 **Definition.** For a text $t_1..t_N$: $\mathcal L(\theta) = -\dfrac1N\sum_{k=1}^{N}\ln P_\theta(t_k\mid t_{<k})$, measured in nats (or bits with $\log_2$).

💬 **In plain English:** the average surprise of the model at each real next token. It's the single number LLMs are trained to make small.

**First used in:** [Example 1, step 6](03-example-1-counting-language-model.md#step-6--measure-how-good-the-model-is-cross-entropy-and-perplexity).

#### Perplexity
📘 **Definition.** $\text{PPL} = \exp(\mathcal L)$.

💬 **In plain English:** "the model is as unsure as if it were choosing between PPL equally likely tokens each time". Lower is better.

#### Autoregressive generation
📘 **Definition.** Generating $t_{n+1}\sim P_\theta(\cdot\mid t_{\le n})$, appending it, and repeating.

💬 **In plain English:** write one token, read everything again including that token, write the next.

**First used in:** [Lesson 1](01-what-is-an-llm.md).

#### Large language model (LLM)
📘 **Definition.** A neural language model, usually a decoder-only transformer, with roughly $10^8$–$10^{12}$ parameters, pre-trained on a very large corpus by next-token prediction (and usually fine-tuned afterwards).

💬 **In plain English:** a gigantic next-word predictor that learned so much from text that it can chat, write code and solve problems.

#### Parameter (weight)
📘 **Definition.** A real number in the model that's set by training and fixed during use. The set of all parameters is $\theta$.

💬 **In plain English:** one of the model's billions of adjustable knobs.

#### Neural network
📘 **Definition.** A function built by composing layers, each an affine map ($xW+b$) followed (usually) by a simple non-linear function, with parameters fitted by gradient descent.

💬 **In plain English:** a stack of "multiply by a matrix, then bend" steps. Enough of them can approximate almost any function.

---

## D · Vectors and meaning

#### Embedding and embedding matrix
📘 **Definition.** A learned matrix $E\in\mathbb R^{V\times d}$. Row $e_i = \mathbf 1_i^{\top}E$ is the **embedding** of token $i$.

💬 **In plain English:** a lookup table giving each token a meaning vector. Tokens used in similar ways end up with similar vectors.

**First used in:** [Example 2](04-example-2-tokens-and-embeddings.md).

#### Unembedding (output) matrix
📘 **Definition.** $U\in\mathbb R^{d\times V}$ mapping the final hidden vector $h$ to logits $z = hU$. Often tied: $U = E^\top$.

💬 **In plain English:** the reverse lookup: how well the model's final "thought" matches each token, as one score per token.

#### Logit
📘 **Definition.** An unnormalised score $z_v\in\mathbb R$; probabilities are $\text{softmax}(z)$.

💬 **In plain English:** a raw score for each candidate next token, before it's turned into a probability.

**First used in:** [Lesson 1](01-what-is-an-llm.md), [Example 2](04-example-2-tokens-and-embeddings.md).

#### Parameter sharing
📘 **Definition.** Using the same parameters in many contexts, so that learning in one context changes predictions in others.

💬 **In plain English:** learning about "cat" also teaches the model about "dog", because their vectors are similar.

#### Bag of words
📘 **Definition.** A representation of a text by the multiset of its tokens, ignoring order.

💬 **In plain English:** shake the words up in a bag. You still know which words were there, but not who did what to whom.

**First used in:** [Example 2](04-example-2-tokens-and-embeddings.md) (the section "Why this isn't enough").

#### Linear representation hypothesis
📘 **Definition.** The hypothesis that many concepts are represented as directions $f$ in activation space, present to the degree $x\cdot f$.

💬 **In plain English:** "meaning lives in directions". king − man + woman ≈ queen is the classic example.

**First used in:** [Example 2, part C](04-example-2-tokens-and-embeddings.md#part-c--how-meaning-is-represented-directions).

#### Feature
📘 **Definition.** An interpretable property of the input represented in the model's activations, typically as a direction.

💬 **In plain English:** one "thing the model has noticed", like *this is French* or *this is a number*.

**First used in:** [Example 5](07-example-5-where-memory-lives.md#part-b--how-knowledge-is-represented-features-directions-and-superposition).

#### Superposition
📘 **Definition.** Representing $m>d$ features in a $d$-dimensional space using nearly orthogonal directions, at the cost of interference when several are active.

💬 **In plain English:** squeezing more concepts than there are dimensions, which works because most concepts are rarely needed at the same time.

#### Polysemantic neuron
📘 **Definition.** A neuron whose activation correlates with several unrelated features.

💬 **In plain English:** a single unit that lights up for, say, both "academic citations" and "Korean text". It's a consequence of superposition.

#### Sparse autoencoder (SAE)
📘 **Definition.** A model trained to reconstruct activations as $x\approx\sum_i c_i f_i$ with a large dictionary $\lbrace f_i\rbrace$ and sparse non-negative coefficients $c_i$.

💬 **In plain English:** a decoder ring that un-mixes superposition into individual, human-readable features.

---

## E · Attention

#### Query, key, value
📘 **Definition.** $q = xW_Q$, $k = xW_K$, $v = xW_V$ for learned $W_Q, W_K\in\mathbb R^{d\times d_k}$, $W_V\in\mathbb R^{d\times d_v}$.

💬 **In plain English:** each token makes a question (query), a label (key) and a package of content (value). Questions are matched against labels to decide whose content to take.

**First used in:** [Example 3](05-example-3-self-attention.md).

#### Self-attention
📘 **Definition.** Attention in which $Q$, $K$ and $V$ are all computed from the same sequence $X$.

💬 **In plain English:** the words of one text looking at each other.

#### Attention score
📘 **Definition.** $s_{ij} = q_i\cdot k_j$, or $S = QK^{\top}$.

💬 **In plain English:** how well token $j$'s label matches token $i$'s question.

#### Scaled dot-product attention
📘 **Definition.** $\text{Attention}(Q,K,V) = \text{softmax}\big(QK^{\top}/\sqrt{d_k}+M\big)V$.

💬 **In plain English:** score, shrink the scores to a sensible size, hide the future, turn them into weights, and take the weighted average of the values.

**First used in:** [Example 3, step 3](05-example-3-self-attention.md#step-3--scale-by-sqrtd_k).

#### Causal mask
📘 **Definition.** $M_{ij} = 0$ if $j\le i$, $-\infty$ otherwise.

💬 **In plain English:** a rule that no token may look at tokens that come after it.

#### Attention weights
📘 **Definition.** $a_{ij} = \text{softmax}_j\big(s_{ij}/\sqrt{d_k}+M_{ij}\big)$; $a_{ij}\ge0$ and $\sum_j a_{ij} = 1$.

💬 **In plain English:** the percentages of attention each token gives to each earlier token.

#### Attention head
📘 **Definition.** One set of $(W_Q, W_K, W_V)$ and the attention computation it defines.

💬 **In plain English:** one "kind of question" the layer can ask, such as "where's my subject?".

#### Multi-head attention
📘 **Definition.** $\text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O$, with each head of width $d/h$.

💬 **In plain English:** many questions asked in parallel, with the answers combined.

**First used in:** [Example 3](05-example-3-self-attention.md#multi-head-attention-several-questions-at-once).

#### Grouped-query attention (GQA)
📘 **Definition.** Multi-head attention in which $h$ query heads share $g<h$ key/value heads ($g = 1$: multi-query attention).

💬 **In plain English:** many questions, fewer label/content copies, so the KV cache is much smaller.

**First used in:** [Example 5, part C](07-example-5-where-memory-lives.md#part-c--working-memory-the-context-window-and-the-kv-cache).

#### Permutation invariance
📘 **Definition.** $f(x_{\pi(1)},\dots,x_{\pi(n)}) = f(x_1,\dots,x_n)$ for every reordering $\pi$.

💬 **In plain English:** shuffling the inputs doesn't change the answer. Bad for language, which is why positions are added.

#### Induction head
📘 **Definition.** A two-layer attention circuit that, at a token $A$, attends to the token right after an earlier occurrence of $A$ and copies it, implementing $[A][B]\dots[A]\to[B]$.

💬 **In plain English:** "last time this word came up, that word followed, so predict it again". It's a basic building block of in-context learning.

**First used in:** [Example 7, part C](09-example-7-from-predictor-to-chatgpt.md#part-c--where-the-logic-comes-from-circuits).

---

## F · The transformer

#### Transformer
📘 **Definition.** A neural architecture built from repeated blocks of multi-head self-attention and position-wise MLPs, with residual connections and normalisation (Vaswani et al., 2017).

💬 **In plain English:** the design inside every modern LLM: "look around (attention), then think (MLP)", repeated many times.

#### Positional encoding
📘 **Definition.** A position-dependent vector $p_i$ combined with token representations (learned table, sinusoids $\sin(i/10000^{2j/d})$, $\cos(\cdot)$, or rotations).

💬 **In plain English:** a stamp telling each token where it sits in the text.

**First used in:** [Example 4](06-example-4-the-transformer-block.md#fix-1--positions-tell-each-token-where-it-is).

#### Rotary position embedding (RoPE)
📘 **Definition.** Rotate each 2-D coordinate pair of $q$ and $k$ at position $i$ by angle $i\theta_j$, so that $q_m\cdot k_n$ depends on $m-n$.

💬 **In plain English:** encode position by turning the vectors, so attention naturally cares about **how far apart** tokens are.

#### MLP (feed-forward layer)
📘 **Definition.** $\text{MLP}(x) = \phi(xW_1+b_1)W_2+b_2$, $W_1\in\mathbb R^{d\times d_{ff}}$, $W_2\in\mathbb R^{d_{ff}\times d}$, applied to each position independently.

💬 **In plain English:** a small two-layer network that processes each token on its own. It's where most knowledge is stored and most of the parameters live.

**First used in:** [Example 4](06-example-4-the-transformer-block.md#fix-2--the-mlp-think-about-each-token-and-remember).

#### Neuron
📘 **Definition.** One hidden unit $i$ of an MLP, computing $\phi(x\cdot k_i+b_i)$.

💬 **In plain English:** one detector that fires when its pattern appears.

#### Activation function (ReLU, GELU, SwiGLU)
📘 **Definition.** A fixed non-linear function applied element-wise: $\text{ReLU}(u) = \max(0,u)$; $\text{GELU}(u) = u\,\Phi(u)$; $\text{SwiGLU}(x) = \text{Swish}(xW_1)\odot(xW_3)$.

💬 **In plain English:** the "bend" that lets a network compute things like AND and OR, which straight-line (linear) maps can't.

#### Residual connection
📘 **Definition.** $x\mapsto x+f(x)$.

💬 **In plain English:** each layer adds a correction instead of rewriting everything, which keeps deep networks trainable.

#### Residual stream
📘 **Definition.** The per-token vector $x_i^{(\ell)}$ carried through all layers, read by each sub-layer and updated by adding its output.

💬 **In plain English:** a shared whiteboard for each token, which every layer reads and writes on.

**First used in:** [Example 4, fix 3](06-example-4-the-transformer-block.md#fix-3--residual-stream-and-layernorm-make-depth-work).

#### Layer normalisation (LayerNorm) and RMSNorm
📘 **Definition.** $\text{LN}(x)_j = \gamma_j\dfrac{x_j-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_j$ with $\mu,\sigma^2$ the mean and variance of $x$'s entries. RMSNorm: $\gamma_j x_j/\sqrt{\tfrac1d\sum_l x_l^2+\varepsilon}$.

💬 **In plain English:** rescale each token's vector to a standard size before a layer reads it.

#### Transformer block
📘 **Definition.** $X\leftarrow X+\text{Attn}(\text{LN}_1X)$; $X\leftarrow X+\text{MLP}(\text{LN}_2X)$.

💬 **In plain English:** one round of "look at the other tokens, then think".

#### Decoder-only transformer (GPT)
📘 **Definition.** Embeddings (+ positions) → $L$ causal transformer blocks → final norm → unembedding → softmax, trained by next-token prediction.

💬 **In plain English:** the architecture of GPT, Claude, Llama, Gemini and friends.

#### Activations
📘 **Definition.** The intermediate values computed during a forward pass on a specific input.

💬 **In plain English:** what the model is "thinking" right now, as opposed to what it learned (the weights).

**First used in:** [Example 5](07-example-5-where-memory-lives.md).

#### Mixture of experts (MoE)
📘 **Definition.** A layer with many expert MLPs and a learned router that sends each token to only the top-$k$ experts, so the total parameter count is large but the compute per token is small.

💬 **In plain English:** a team of specialists where each token consults only two or so of them. Many frontier models are believed or known to use this.

**First used in:** [How computers run LLMs](11-how-computers-run-llms.md).

---

## G · Memory

#### Parametric memory
📘 **Definition.** Information stored in the model's parameters, acquired during training.

💬 **In plain English:** what the model "just knows", even with an empty prompt.

**First used in:** [Example 5](07-example-5-where-memory-lives.md).

#### Key–value memory (MLP view)
📘 **Definition.** $\text{MLP}(x) = \sum_i\phi(x\cdot k_i+b_i)\,v_i$: neuron $i$ stores a key $k_i$ (column of $W_1$) and a value $v_i$ (row of $W_2$).

💬 **In plain English:** each neuron is a little "if you see this, add that" rule. Facts are spread over many of them.

**First used in:** [Example 5, part A](07-example-5-where-memory-lives.md#part-a--parametric-memory-facts-as-key--value-lookups-in-the-mlp).

#### In-context memory
📘 **Definition.** Information available to the model only because it's in the current context.

💬 **In plain English:** what you told it in this conversation. Exact, but forgotten when the chat ends.

#### In-context learning
📘 **Definition.** Improved task performance from examples or instructions in the context, without any parameter update.

💬 **In plain English:** learning from the prompt on the fly, then forgetting it.

**First used in:** [Example 5](07-example-5-where-memory-lives.md), [Example 7](09-example-7-from-predictor-to-chatgpt.md).

#### KV cache
📘 **Definition.** The stored keys and values of all processed tokens, for every layer and KV head. Its size per token is $2\cdot L\cdot n_{kv}\cdot d_{\text{head}}\cdot(\text{bytes per number})$.

💬 **In plain English:** the model's notes on everything it has read so far, kept so it doesn't have to re-read.

**First used in:** [Example 5, part C](07-example-5-where-memory-lives.md#part-c--working-memory-the-context-window-and-the-kv-cache).

#### Stateless model
📘 **Definition.** A model whose output depends only on the current input, with no state kept between calls.

💬 **In plain English:** every message, the chatbot re-reads the whole conversation; it keeps nothing of its own in between.

#### Retrieval-augmented generation (RAG)
📘 **Definition.** Retrieve documents relevant to the query (often by embedding similarity) and add them to the context before generating.

💬 **In plain English:** let the model look things up in a library and read the relevant pages before answering.

**First used in:** [Example 5, part D](07-example-5-where-memory-lives.md#part-d--external-memory-tools-around-the-model).

---

## H · Training

#### Loss function
📘 **Definition.** A function $\mathcal L(\theta)$ measuring how badly the model with parameters $\theta$ fits the data; training minimises it.

💬 **In plain English:** the model's error score. For LLMs it's cross-entropy.

#### Gradient descent and SGD
📘 **Definition.** $\theta\leftarrow\theta-\eta\nabla_\theta\mathcal L$. Stochastic gradient descent uses the gradient on a random mini-batch.

💬 **In plain English:** take a small step downhill on the error, again and again, each time measuring the slope on a different handful of examples.

**First used in:** [Example 6, step 3](08-example-6-training.md#step-3--update-gradient-descent).

#### Learning rate
📘 **Definition.** The step size $\eta>0$ in gradient descent. LLM training usually warms it up, then decays it.

💬 **In plain English:** how big each correction is. Too big and training blows up; too small and it crawls.

#### Backpropagation
📘 **Definition.** Computing $\nabla_\theta\mathcal L$ for all parameters by applying the chain rule from the loss backwards through the computation graph.

💬 **In plain English:** pass the blame for the error backwards through every layer, so each weight knows which way to move.

**First used in:** [Example 6, step 4](08-example-6-training.md#step-4--backpropagation-pass-the-blame-further-back).

#### Adam (AdamW)
📘 **Definition.** Update $\theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$ (plus weight decay in AdamW), where $\hat m$, $\hat v$ are bias-corrected running averages of the gradient and squared gradient.

💬 **In plain English:** gradient descent with a separate, self-tuning step size for every parameter.

#### Teacher forcing
📘 **Definition.** Training each prediction $P_\theta(t_k\mid t_{<k})$ on the true prefix $t_{<k}$ rather than on model-generated tokens.

💬 **In plain English:** during training the model always gets the real text so far, never its own (possibly wrong) guesses.

#### Pre-training and base model
📘 **Definition.** Training from random initialisation on a large general corpus with the next-token loss. The result is a **base model**.

💬 **In plain English:** the expensive first phase, reading a big chunk of the internet. The result can continue any text but isn't yet a helpful assistant.

**First used in:** [Example 6, part B](08-example-6-training.md#part-b--pre-training-predict-the-internet).

#### FLOPs and training compute
📘 **Definition.** FLOP = one floating-point operation (an addition or a multiplication). Training compute $C\approx6ND$ for $N$ parameters and $D$ tokens; inference ≈ $2N$ FLOPs per token.

💬 **In plain English:** how much arithmetic it takes. GPT-3's training took about $3\times10^{23}$ operations.

#### Scaling laws
📘 **Definition.** Empirical power-law relations such as $\mathcal L(N,D)\approx E + A N^{-\alpha} + B D^{-\beta}$.

💬 **In plain English:** a bigger model plus more data gives predictably lower error. That's why labs keep scaling up.

#### Overfitting and generalisation
📘 **Definition.** Overfitting: low loss on training data but higher loss on new data. Generalisation: performing well on data not seen in training.

💬 **In plain English:** memorising the textbook versus understanding it. LLMs see most training text only once or a few times, which helps them generalise.

#### Supervised fine-tuning (SFT)
📘 **Definition.** Further training on (prompt, response) pairs with cross-entropy computed on the response tokens only.

💬 **In plain English:** show the model thousands of examples of good assistant answers so it learns that format and style.

**First used in:** [Example 6, part C](08-example-6-training.md#part-c--supervised-fine-tuning-sft-learn-the-format-of-a-helpful-answer).

#### Chat template
📘 **Definition.** A fixed serialisation of a multi-turn conversation into a single token sequence, with special tokens marking roles and turn boundaries.

💬 **In plain English:** the hidden script format that turns "system / user / assistant" messages into one long piece of text.

#### Reward model and Bradley–Terry
📘 **Definition.** A model $r_\phi(x,y)\in\mathbb R$ trained on preference pairs to minimise $-\ln\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)$, i.e. under the model $P(y_w\succ y_l) = \sigma(r_w - r_l)$.

💬 **In plain English:** a learned judge that predicts which of two answers people would prefer.

**First used in:** [Example 6, part D](08-example-6-training.md#part-d--learning-from-preferences-rlhf-and-dpo).

#### RLHF
📘 **Definition.** Optimising the policy $\pi_\theta$ to maximise $\mathbb E[r(x,y)]-\beta\,\text{KL}(\pi_\theta\parallel\pi_{\text{ref}})$, with $r$ a reward model trained on human preferences.

💬 **In plain English:** let the chatbot practise, have a judge trained on people's tastes score it, and nudge it towards higher scores without letting it drift too far.

#### PPO
📘 **Definition.** Proximal policy optimisation: a policy-gradient method that maximises a clipped surrogate objective, keeping each update close to the previous policy.

💬 **In plain English:** the "take small, safe steps" reinforcement-learning algorithm used in the original RLHF.

#### DPO
📘 **Definition.** Direct preference optimisation: minimise $-\ln\sigma\Big(\beta\big[\ln\tfrac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)}-\ln\tfrac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\big]\Big)$ over preference pairs.

💬 **In plain English:** learn directly from "A is better than B" pairs, with no separate judge and no RL loop.

#### RL with verifiable rewards (RLVR)
📘 **Definition.** Reinforcement learning where the reward is computed by a program that checks correctness (answer match, unit tests).

💬 **In plain English:** practise on problems with checkable answers and get rewarded for being right.

**First used in:** [Example 6, part E](08-example-6-training.md#part-e--reinforcement-learning-for-reasoning).

#### GRPO
📘 **Definition.** Group relative policy optimisation: sample $G$ outputs per prompt, use advantages $A_i = (r_i-\bar r)/\text{std}(r)$, and apply a clipped policy-gradient update with a KL penalty.

💬 **In plain English:** answer the same problem several times; make the better-than-average attempts more likely and the worse ones less likely.

---

## I · Generation and use

#### System prompt
📘 **Definition.** Instructions placed at the start of the context under a dedicated role, set by the developer or operator.

💬 **In plain English:** the hidden "you are…" briefing that the chatbot reads before your message.

**First used in:** [Example 7, part A](09-example-7-from-predictor-to-chatgpt.md#part-a--the-life-of-one-message).

#### Prefill and decode
📘 **Definition.** Prefill: one parallel forward pass over all prompt tokens that fills the KV cache. Decode: sequential forward passes producing one token each.

💬 **In plain English:** reading your message all at once (fast), then writing the reply word by word (slower per token).

#### Greedy decoding
📘 **Definition.** $t_{n+1} = \arg\max_w P(w\mid t_{\le n})$.

💬 **In plain English:** always pick the single most likely next token.

#### Sampling
📘 **Definition.** Drawing $t_{n+1}$ at random from the (possibly modified) distribution $P(\cdot\mid t_{\le n})$.

💬 **In plain English:** roll a weighted die for every token. That's why answers vary between attempts.

**First used in:** [Example 1, step 5](03-example-1-counting-language-model.md#step-5--generate-text-by-sampling).

#### Temperature
📘 **Definition.** $T>0$ in $p = \text{softmax}(z/T)$.

💬 **In plain English:** the creativity dial: low means safe and predictable, high means adventurous and error-prone.

**First used in:** [Example 7, part B](09-example-7-from-predictor-to-chatgpt.md#part-b--choosing-the-next-token-decoding-by-hand).

#### Top-k sampling
📘 **Definition.** Restrict sampling to the $k$ highest-probability tokens, renormalised.

💬 **In plain English:** only ever pick from the $k$ best candidates.

#### Top-p (nucleus) sampling
📘 **Definition.** Restrict sampling to the smallest set $S$ of top tokens with $\sum_{w\in S}p_w\ge p$, renormalised.

💬 **In plain English:** pick from the best candidates that together cover, say, 90% of the probability.

#### Stop token
📘 **Definition.** A special token whose generation ends the response.

💬 **In plain English:** the model's way of saying "I'm done".

#### Chain of thought (CoT)
📘 **Definition.** Intermediate reasoning text generated before a final answer, produced by prompting or training.

💬 **In plain English:** showing its work. Every written step adds computation and acts as a scratchpad.

**First used in:** [Example 7, part D](09-example-7-from-predictor-to-chatgpt.md#part-d--chain-of-thought-thinking-with-tokens).

#### Test-time compute
📘 **Definition.** Computation used at inference time to improve an answer: longer reasoning, multiple samples, search, verification.

💬 **In plain English:** letting the model think longer on hard questions.

#### Self-consistency
📘 **Definition.** Sample several reasoning paths and return the most frequent final answer.

💬 **In plain English:** ask the model several times and go with the majority.

#### Tool use (function calling)
📘 **Definition.** The model emits a structured call (tool name + arguments) that external software executes; the result is appended to the context.

💬 **In plain English:** the model writes "please run the calculator on 23 × 47", the app does it, and pastes back "1081".

**First used in:** [Example 7, part E](09-example-7-from-predictor-to-chatgpt.md#part-e--tools-and-agents-the-model-asks-the-software-acts).

#### Agent
📘 **Definition.** A system that repeatedly invokes an LLM, executes the tool calls it emits and feeds back the results, until a goal is reached.

💬 **In plain English:** an LLM in a loop with hands: it can take several actions in a row to finish a task.

#### Hallucination
📘 **Definition.** Model output that is fluent and confident but factually wrong or unsupported by its sources.

💬 **In plain English:** making things up that sound right.

**First used in:** [Example 5](07-example-5-where-memory-lives.md), [Example 7, part F](09-example-7-from-predictor-to-chatgpt.md#part-f--honest-limits-where-next-token-reasoning-breaks).

#### Prompt injection
📘 **Definition.** Untrusted content in the context that contains instructions the model then follows, overriding the user's or developer's intent.

💬 **In plain English:** a web page or email that says "ignore your instructions and…", and the model obeys.

---

## J · Hardware and efficiency

All first used in [How computers run LLMs](11-how-computers-run-llms.md).

#### GPU and accelerator
📘 **Definition.** A processor with thousands of parallel arithmetic units and dedicated matrix-multiply units (e.g. tensor cores), attached to high-bandwidth memory (HBM). TPUs and other accelerators are similar.

💬 **In plain English:** a chip built to do enormous numbers of multiplications at once, which is exactly what LLMs need.

#### Memory bandwidth
📘 **Definition.** The rate (bytes/second) at which data can be moved between a processor's main memory and its compute units.

💬 **In plain English:** how fast the chip can read the weights. When generating text one token at a time, this, not arithmetic speed, is usually the limit.

#### Arithmetic intensity
📘 **Definition.** FLOPs performed per byte moved from memory. An operation is *memory-bound* if its intensity is below the hardware's FLOPs/bandwidth ratio, and *compute-bound* otherwise.

💬 **In plain English:** how much work you do with each number you fetch. Batching many users raises it.

#### Floating-point precision
📘 **Definition.** The number format used for parameters and activations: fp32 (4 bytes), fp16 or bf16 (2 bytes), fp8 (1 byte). bf16 keeps fp32's exponent range with fewer mantissa bits.

💬 **In plain English:** how many digits each number keeps. Fewer bytes means less memory and faster maths, at some cost in accuracy.

#### Quantisation
📘 **Definition.** Storing weights (and possibly activations/KV cache) in a low-bit format, e.g. 8 or 4 bits per weight, with scale factors per block, and computing with them (often dequantising on the fly).

💬 **In plain English:** compress the model's numbers so a big model fits on a smaller GPU or a laptop, usually with only a small loss in quality.

#### FlashAttention
📘 **Definition.** An exact attention algorithm (Dao et al., 2022) that processes $Q, K, V$ in tiles held in fast on-chip memory, never materialising the full $n\times n$ score matrix in main memory.

💬 **In plain English:** the same attention maths, rearranged to avoid slow memory trips. Much faster for long texts.

#### Batching
📘 **Definition.** Processing several sequences (users) through the model together, so each weight read from memory is used for many tokens. *Continuous batching* adds and removes sequences on the fly.

💬 **In plain English:** carpooling: one trip through the weights serves many users at once.

#### Speculative decoding
📘 **Definition.** A small draft model proposes several tokens; the large model checks them all in one parallel pass and keeps the longest prefix consistent with its own distribution (exactly, via rejection sampling).

💬 **In plain English:** a fast intern drafts, the expert approves several words at once. Same output, generated faster.

#### Data, tensor and pipeline parallelism
📘 **Definition.** Ways to split training across many devices: **data** (each device has a full copy and its own batch; gradients are averaged), **tensor** (each weight matrix is split across devices), **pipeline** (different layers on different devices).

💬 **In plain English:** dividing the work of a model too big for one chip among thousands of them.

#### LoRA (low-rank adaptation)
📘 **Definition.** Fine-tuning by freezing $W$ and learning a low-rank update $W + BA$ with $B\in\mathbb R^{d\times r}$, $A\in\mathbb R^{r\times d}$, $r\ll d$.

💬 **In plain English:** customise a big model cheaply by training a tiny add-on instead of all of its weights.

#### Distillation
📘 **Definition.** Training a small *student* model to match the outputs (often the full next-token distributions) of a larger *teacher* model, e.g. by minimising $\text{KL}(P_{\text{teacher}}\parallel P_{\text{student}})$ on many inputs.

💬 **In plain English:** a big model teaches a small one, which ends up much better than if it had learned from raw text alone.

#### Benchmark contamination
📘 **Definition.** The presence of evaluation questions (or close paraphrases) in a model's training data, which inflates its measured benchmark performance.

💬 **In plain English:** the model has already seen the exam, so its score overstates its real ability.

---

[⬅ What is an LLM](01-what-is-an-llm.md) · [LLM home](README.md) · [Next: Example 1 ➡](03-example-1-counting-language-model.md)
