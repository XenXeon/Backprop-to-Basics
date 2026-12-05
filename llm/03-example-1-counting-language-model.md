# 3 · Example 1: A language model you can build by counting (solved by hand)

> **Goal of this page:** build a complete, working language model with nothing but a pencil: count, divide, multiply. Along the way we meet the quantities every LLM is judged by: **probability of a sentence**, **cross-entropy** and **perplexity**. Then we watch counting fail, which is why neural networks are needed.
>
> **New ideas:** corpus, n-gram / bigram model, conditional probability, maximum-likelihood estimate, sampling, cross-entropy, perplexity, smoothing.

[⬅ Vocabulary](02-vocabulary.md) · [LLM home](README.md) · [Next: Example 2 ➡](04-example-2-tokens-and-embeddings.md)

---

## The data

Our entire "internet" is three sentences. We mark the start of each sentence with a special token `<s>`.

| # | Sentence |
|:-:|---|
| 1 | `<s>` the cat sat . |
| 2 | `<s>` the cat ran . |
| 3 | `<s>` the dog sat . |

**Task:** build a model that, given the current token, gives a probability for every possible next token, and can generate new sentences.

> 📘 **Definition: Corpus.** The collection of text a language model is trained on. Ours has 3 sentences; GPT-3's had about 300 billion tokens; current frontier models are trained on well over 10 trillion.
>
> 📘 **Definition: Conditional probability.** $P(B\mid A) = P(A, B)/P(A)$: the probability of $B$ given that $A$ has happened. In language modelling, $P(\text{next token}\mid\text{context})$.

---

## Step 1 · Simplify: only look at the previous token

The [chain rule](02-vocabulary.md#language-model) says the probability of a sentence is a product of next-token probabilities, each conditioned on **everything before it**. That is too much to count, so we make a bold simplification: *the next token depends only on the current token.*

> 📘 **Definition: n-gram model.** A language model that assumes each token depends only on the previous $n-1$ tokens: $P(t_k\mid t_1,\dots,t_{k-1}) \approx P(t_k\mid t_{k-n+1},\dots,t_{k-1})$. A **bigram** model ($n=2$) uses just the previous token: $P(t_k\mid t_{k-1})$.
>
> 📘 **Definition: Markov assumption.** The assumption that the future depends on the past only through a fixed, short window of recent states. The n-gram model is a Markov model of order $n-1$.

## Step 2 · Count every adjacent pair

Go through the corpus and count how often each token $B$ comes straight after each token $A$:

![Bigram counts and probabilities](images/03_bigram_table.png)

| Current token $A$ | what came next (count) | row total |
|---|---|:-:|
| `<s>` | the (3) | 3 |
| the | cat (2), dog (1) | 3 |
| cat | sat (1), ran (1) | 2 |
| dog | sat (1) | 1 |
| sat | . (2) | 2 |
| ran | . (1) | 1 |

## Step 3 · Divide: counts become probabilities

The natural estimate of $P(B\mid A)$ is "how often $B$ followed $A$, out of all the times we saw $A$":

```math
P(B\mid A) = \frac{\text{count}(A\,B)}{\text{count}(A\,\cdot)}
```

> 📘 **Definition: Maximum-likelihood estimate (MLE).** The parameter values that make the observed training data as probable as possible. For a bigram model the MLE is exactly the count ratio above. (Neural LLMs are also trained by maximum likelihood, just with gradient descent instead of counting: [Example 6](08-example-6-training.md).)

| $P(\text{the}\mid\text{<s>})$ | $P(\text{cat}\mid\text{the})$ | $P(\text{dog}\mid\text{the})$ | $P(\text{sat}\mid\text{cat})$ | $P(\text{ran}\mid\text{cat})$ | $P(\text{sat}\mid\text{dog})$ | $P(.\mid\text{sat})$ | $P(.\mid\text{ran})$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 3/3 = **1** | **2/3** | **1/3** | **1/2** | **1/2** | **1** | **1** | **1** |

Each row adds up to 1, so for each current token we have a proper probability distribution over the next one. **That's a complete language model.** Its "parameters" are the numbers in this table.

## Step 4 · Score a sentence

By the chain rule (with the bigram simplification), the probability of a sentence is the product of its next-token probabilities:

```math
\begin{aligned}
P(\text{the cat sat .}) &= P(\text{the}\mid\text{<s>})\cdot P(\text{cat}\mid\text{the})\cdot P(\text{sat}\mid\text{cat})\cdot P(.\mid\text{sat})\\
&= 1\cdot\tfrac23\cdot\tfrac12\cdot 1 = \boxed{\tfrac13}
\end{aligned}
```

The tree of everything this model can ever say:

![All sentences the bigram model can generate](images/03_bigram_tree.png)

Three possible sentences, each with probability 1/3, and they add up to 1. ✓

## Step 5 · Generate text by sampling

To **write**, start at `<s>` and repeatedly draw the next token at random according to the current row:

1. After `<s>`: "the" (probability 1).
2. After "the": roll a die; 1–4 → "cat" (2/3), 5–6 → "dog" (1/3). Say we roll a 2: **cat**.
3. After "cat": flip a coin. Heads → **ran**.
4. After "ran": "." (probability 1). Stop.

We generated *"the cat ran ."*. This is exactly how ChatGPT writes, except that its probability table is computed by a neural network instead of looked up from counts.

> 📘 **Definition: Sampling.** Choosing the next token at random with probabilities $P(t\mid\text{context})$. **Greedy decoding** instead always takes the single most probable token. ([Example 7](09-example-7-from-predictor-to-chatgpt.md) covers temperature, top-k and top-p.)

## Step 6 · Measure how good the model is: cross-entropy and perplexity

A good model gives **high probability to real text**. Products of many probabilities get tiny, so we work with the average **negative log** probability per token:

> 📘 **Definition: Cross-entropy loss (per token).** For a text $t_1,\dots,t_N$ and a model $P$,
> ```math
> \mathcal L = -\frac1N\sum_{k=1}^{N}\ln P(t_k\mid t_1,\dots,t_{k-1}).
> ```
> It is 0 when the model gives every real token probability 1, and grows as the model is "more surprised". This is **the** loss every LLM is trained to minimise.
>
> 📘 **Definition: Perplexity.** $\text{PPL} = e^{\mathcal L}$, the exponential of the cross-entropy. It reads as "the model is as uncertain as if it had to choose uniformly among PPL tokens at every step". Lower is better; 1 is perfect.

For "the cat sat ." there are $N=4$ predictions:

| $k$ | prediction | $P$ | $-\ln P$ |
|:-:|---|:-:|:-:|
| 1 | the after `<s>` | 1 | 0 |
| 2 | cat after the | 2/3 | 0.405 |
| 3 | sat after cat | 1/2 | 0.693 |
| 4 | . after sat | 1 | 0 |
| | **average** $\mathcal L$ | | $1.099/4 = $ **0.275 nats** |

```math
\text{PPL} = e^{0.275} = \left(\tfrac{1}{1/3}\right)^{1/4} = 3^{1/4} \approx \boxed{1.316}
```

On average the model hesitates between about 1.3 choices per token. That's very confident, because our language is tiny. (GPT-2 small reaches a perplexity of roughly 20–30 on ordinary English web text; you'll measure it yourself in [notebook 03](notebooks/03_llm_real_world_gpt2.ipynb).)

## Verification table

| Quantity | Hand result | Notebook 01 |
|---|:-:|:-:|
| $P(\text{cat}\mid\text{the})$ | 2/3 | 0.6667 |
| $P(\text{the cat sat .})$ | 1/3 | 0.3333 |
| cross-entropy | 0.275 nats | 0.2747 |
| perplexity | $3^{1/4}$ | 1.3161 |
| $P(\text{the dog ran .})$ | 0 | 0.0 |

---

## The formula behind what we just did

Every language model in this folder, from this table to GPT-4, is the same object: a **conditional next-token distribution** plugged into the chain rule, trained to minimise **cross-entropy** on real text:

```math
\boxed{\;P(t_1,\dots,t_N)=\prod_{k=1}^{N}P_\theta(t_k\mid t_{<k}),\qquad
\theta^\star=\arg\min_\theta\; -\frac1N\sum_{k=1}^{N}\ln P_\theta(t_k\mid t_{<k})\;}
```

Here $\theta$ are the parameters (for us: the table entries) and $t_{<k}$ means "all tokens before position $k$". What changes from model to model is only **how $P_\theta(t_k\mid t_{<k})$ is computed**.

## ⚠️ Why counting won't scale

Three problems, each of which the next lessons fix:

**1. Unseen combinations get probability zero.** "the dog ran ." is a perfectly good sentence, but "dog → ran" never appeared, so

```math
P(\text{the dog ran .}) = 1\cdot\tfrac13\cdot 0\cdot 1 = 0.
```

The quick patch is **smoothing**, e.g. add 1 to every count: $P(\text{ran}\mid\text{dog}) = \dfrac{0+1}{1+6} = \tfrac17$ (6 possible next tokens). But that gives "dog → **the**" the same 1/7 as "dog → ran", which is clearly worse. The real problem is that the model has no idea that **a dog is like a cat**. Each word is just an unrelated row label.

> 📘 **Definition: Add-one (Laplace) smoothing.** $P(B\mid A) = \dfrac{\text{count}(A\,B)+1}{\text{count}(A\,\cdot)+|\mathcal V|}$: pretend every pair was seen once more than it was, so nothing has probability zero.

**2. One token of context is far too little.** To predict the last word of *"The keys that the man left on the table **are** / **is**"* you need to look back 7 words to "keys" (plural, so "are"). A bigram model only sees "table".

**3. Longer contexts explode.** Looking back $n-1$ tokens needs a table with $|\mathcal V|^{n}$ entries. With GPT-2's 50 257 tokens:

| context | table entries |
|:-:|:-:|
| 1 token (bigram) | $50\,257^2 \approx 2.5\times10^{9}$ |
| 2 tokens (trigram) | $\approx 1.3\times10^{14}$ |
| 4 tokens | $\approx 3.2\times10^{23}$ (more than all text ever written, by far) |

Almost every entry would be zero, because almost every 5-word combination never occurs. We need a model that can **share what it learns** between similar words and similar contexts. That means representing words as vectors ([Example 2](04-example-2-tokens-and-embeddings.md)) and computing probabilities with a neural network instead of a table.

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 1"*. It counts the bigrams, scores sentences, samples new ones and computes the perplexity, in a few lines of Python.

---

[⬅ Vocabulary](02-vocabulary.md) · [LLM home](README.md) · [Next: Example 2 ➡](04-example-2-tokens-and-embeddings.md)
