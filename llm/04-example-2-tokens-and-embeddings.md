# 4 · Example 2: Tokens and embeddings (solved by hand)

> **Goal of this page:** fix the first failure of counting, *"it doesn't know a dog is like a cat"*, by turning every token into a **vector**. First we decide what a token is (byte-pair encoding, by hand), then we compute next-token probabilities from vectors with a dot product and softmax, and watch the model assign a sensible probability to a sentence it has never seen.
>
> **New ideas:** tokenizer, byte-pair encoding, token ID, one-hot vector, embedding matrix, unembedding, dot product, cosine similarity, logits, softmax, parameter sharing, meaning as directions.

[⬅ Example 1](03-example-1-counting-language-model.md) · [LLM home](README.md) · [Next: Example 3 ➡](05-example-3-self-attention.md)

---

## Part A · What is a token?

Before we can turn tokens into vectors, we need to decide what counts as one token.

- **Whole words?** There are millions of them, including names, typos and new words like "rizz". Any word that isn't in the list can't be represented at all.
- **Single characters?** Only ~100 of them, and every word is representable. But texts become 4–5× longer, and since (as we'll see) the cost of attention grows with the square of the length, that's expensive. Each token also carries very little meaning.
- **Sub-words**, the compromise every modern LLM uses: frequent words are one token, rare words are built from a few frequent pieces.

> 📘 **Definition: Tokenizer.** The fixed algorithm that converts text into a sequence of token IDs (**encoding**) and back (**decoding**). It is built *before* the model is trained, and never changes afterwards.
>
> 📘 **Definition: Byte-pair encoding (BPE).** A tokenizer-building algorithm (Sennrich et al., 2016, adapted from a 1994 compression method). Start with single characters (or bytes) as the vocabulary. Repeatedly find the **most frequent pair of adjacent symbols** in the corpus, add the merged pair to the vocabulary as a new symbol, and replace it everywhere. Stop when the vocabulary reaches the desired size. GPT-2 used 50 000 merges on top of 256 bytes, plus one special token.

### BPE by hand

Our corpus has four words with these frequencies. We write `_` for "end of word", so that "est" at the end of a word can become a different token from "est" in the middle.

| word | low | lower | newest | widest |
|---|:-:|:-:|:-:|:-:|
| frequency | 5 | 2 | 6 | 3 |

**Merge 1.** Count every adjacent pair, weighted by word frequency. For example "e s" appears in *newest* (6) and *widest* (3): $6+3 = 9$.

| pair | e s | s t | t _ | w e | l o | o w | n e | … |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| count | **9** | 9 | 9 | 8 | 7 | 7 | 6 | … |

Several pairs tie at 9; we take the first one, **e+s → es**. Now *newest* is `n e w es t _`.

**Repeat** with the updated words:

![BPE merges](images/04_bpe_merges.png)

After 6 merges the vocabulary is the 11 starting symbols (`l o w e r n s t i d _`) plus `es`, `est`, `est_`, `lo`, `low`, `ne`.

**Now tokenise a word we never saw: "lowest".** Apply the merges in the order they were learned:

```text
l o w e s t _   →(e+s)  l o w es t _   →(es+t)  l o w est _   →(est+_)  l o w est_
                →(l+o)  lo w est_       →(lo+w)  low est_
```

Result: **[low] [est_]**, two meaningful pieces. A word-level tokenizer would have had to give up. Real tokenizers behave just like this: GPT-2 cuts "tokenization" into `token` + `ization`.

> 📘 **Definition: Token ID.** The integer index of a token in the vocabulary, $0 \le \text{id} < |\mathcal V|$. GPT-2 encodes "The cat sat" as the IDs 464, 3797, 3332.

> ⚠️ **Side effect you've probably seen:** the model never sees letters, only token IDs. GPT-2 sees `␣strawberry` as **one** token, ID 41236. To count the r's in it, the model would have to have memorised the spelling of that ID. That's why LLMs famously struggled with "how many r's are in strawberry?".

---

## Part B · From token IDs to vectors

A token ID is just a label: the number 3797 ("cat") is not "close to" 3290 ("dog") in any useful sense. So we give every token a **learned vector**.

> 📘 **Definition: One-hot vector.** For token ID $i$ in a vocabulary of size $V$, the vector $\mathbf 1_i\in\lbrace 0,1\rbrace^V$ with a 1 in position $i$ and 0 everywhere else.
>
> 📘 **Definition: Embedding matrix.** A parameter matrix $E\in\mathbb R^{V\times d}$ whose row $i$, written $e_i$ or $e[\text{token}]$, is the $d$-dimensional **embedding** of token $i$. Looking up an embedding is the same as multiplying a one-hot vector by $E$: $e_i = \mathbf 1_i^{\top}E$. ($d = 768$ in GPT-2 small.)
>
> 📘 **Definition: Embedding (distributed representation).** A dense vector of real numbers representing a discrete object. Meaning is *distributed* over all coordinates, and similar objects get nearby vectors.

## The data

We keep the three-sentence corpus of [Example 1](03-example-1-counting-language-model.md), but now each token has a 2-D **input embedding** $e$, and each possible next token has a 2-D **output vector** $u$. Assume training produced these values:

| input token | embedding $e$ | | output token | output vector $u$ |
|:-:|:-:|---|:-:|:-:|
| cat | (1, 0) | | sat | (1, 1) |
| dog | (1, 0.5) | | ran | (1, 0) |
| . | (−1, 0) | | . | (0, −1) |

![Embeddings and output vectors](images/04_embeddings.png)

**The model:** the score (logit) of next token $w$ after current token $c$ is the dot product $z_w = e[c]\cdot u[w]$, and the probabilities are the softmax of the scores.

> 📘 **Definition: Dot product.** $a\cdot b = \sum_j a_jb_j = \lVert a\rVert\,\lVert b\rVert\cos\theta$. Large and positive when the vectors point the same way, zero when perpendicular, negative when opposite.
>
> 📘 **Definition: Unembedding (output) matrix.** A parameter matrix $U\in\mathbb R^{d\times V}$ whose column $u_w$ turns a final hidden vector $h$ into logits: $z = hU$, i.e. $z_w = h\cdot u_w$. GPT-2 *ties* the two matrices: $U = E^\top$.

## Step 1 · Scores for "cat"

```math
\begin{aligned}
z_{\text{sat}} &= (1,0)\cdot(1,1) = 1, &
z_{\text{ran}} &= (1,0)\cdot(1,0) = 1, &
z_{.} &= (1,0)\cdot(0,-1) = 0.
\end{aligned}
```

## Step 2 · Softmax turns scores into probabilities

> 📘 **Definition: Softmax.** $\text{softmax}(z)_w = \dfrac{e^{z_w}}{\sum_u e^{z_u}}$. Exponentiating makes every score positive; dividing by the total makes them sum to 1. Adding the same constant to every score changes nothing.

With $e^1\approx 2.718$ and $e^0 = 1$, the total is $2.718 + 2.718 + 1 = 6.437$:

```math
P(\text{sat}\mid\text{cat}) = \frac{2.718}{6.437} = 0.422,\qquad P(\text{ran}\mid\text{cat}) = 0.422,\qquad P(.\mid\text{cat}) = \frac{1}{6.437} = 0.155.
```

## Step 3 · Scores for "dog", a sentence we have never seen

```math
z_{\text{sat}} = (1,0.5)\cdot(1,1) = 1.5,\qquad z_{\text{ran}} = (1,0.5)\cdot(1,0) = 1,\qquad z_{.} = (1,0.5)\cdot(0,-1) = -0.5
```

With $e^{1.5} = 4.482$, $e^{1} = 2.718$, $e^{-0.5} = 0.607$ and total $7.807$:

| next token | logit | probability |
|:-:|:-:|:-:|
| sat | 1.5 | **0.574** |
| ran | 1.0 | **0.348** ← never seen after "dog", yet clearly possible |
| . | −0.5 | 0.078 |

The counting model said $P(\text{ran}\mid\text{dog}) = 0$. The vector model says **0.348**, because **"dog" points in almost the same direction as "cat"**, and anything that pushes "cat" towards "ran" automatically pushes "dog" there too.

> 📘 **Definition: Cosine similarity.** $\cos(a,b) = \dfrac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}\in[-1, 1]$: the dot product with length removed. 1 means same direction, 0 unrelated, −1 opposite.

```math
\cos(\text{cat},\text{dog}) = \frac{1}{1\cdot\sqrt{1.25}} = 0.894,\qquad \cos(\text{cat},\,.\,) = \frac{-1}{1\cdot 1} = -1.
```

This is **parameter sharing**: similar tokens share statistical strength through similar vectors. Training ([Example 6](08-example-6-training.md)) moves the vectors of words that appear in similar contexts towards each other, because that lowers the loss.

> 📘 **Definition: Parameter sharing / generalisation.** Using the same parameters to make predictions in many different situations, so that what's learned in one situation transfers to similar unseen ones. Here: one vector per token is used for every context the token appears in.

## Verification table

| Quantity | Hand result | Notebook 01 |
|---|:-:|:-:|
| BPE merges 1–6 | es, est, est_, lo, low, ne | same |
| tokens of "lowest" | [low] [est_] | same |
| $P(\cdot\mid\text{cat})$ | (0.422, 0.422, 0.155) | (0.4223, 0.4223, 0.1554) |
| $P(\cdot\mid\text{dog})$ | (0.574, 0.348, 0.078) | (0.5741, 0.3482, 0.0777) |
| $\cos(\text{cat},\text{dog})$ | 0.894 | 0.8944 |

---

## Part C · How meaning is represented: directions

Look at the right half of the figure. Suppose training produced 2-D embeddings where dimension 1 happens to track "royalty" and dimension 2 "male vs female":

| word | king | queen | man | woman |
|---|:-:|:-:|:-:|:-:|
| vector | (1, 1) | (1, −1) | (0, 1) | (0, −1) |

```math
\text{king} - \text{man} + \text{woman} = (1,1) - (0,1) + (0,-1) = (1,-1) = \text{queen}.
```

The **difference** "woman − man" = (0, −2) is a *direction* that means "make it female", and it works for any word. This was first observed in word2vec (Mikolov et al., 2013) and is now known to hold, approximately, inside LLMs too: many concepts (gender, plural, past tense, "is a city", even "is true") correspond to **directions** in the model's vector space.

> 📘 **Definition: Linear representation hypothesis.** The hypothesis that neural networks represent many concepts (features) as directions in their activation space: a concept is present to the degree that the activation vector points along its direction. It's well supported by experiments, though not every feature is linear.

In real models the dimensions don't come with tidy labels. A direction is usually a mix of many coordinates, and there are far more concepts than dimensions. [Example 5](07-example-5-where-memory-lives.md) shows how that still works (superposition).

---

## The formula behind what we just did

A **neural bigram model**: embed the current token, take a dot product with every output vector, softmax.

```math
\boxed{\;P(t_{k}=w\mid t_{k-1}=c) = \text{softmax}\big(e_c\,U\big)_w = \frac{\exp(e_c\cdot u_w)}{\sum_{w'}\exp(e_c\cdot u_{w'})}\;}
```

Parameter count: $2Vd$ instead of $V^2$. With GPT-2's $V = 50\,257$ and $d = 768$, that's 77 million numbers instead of 2.5 billion, and every one of them is reused across many contexts.

**Every LLM ends exactly like this**: some hidden vector $h$ (instead of $e_c$) is dotted with every output vector to give logits, and softmax gives probabilities. Everything in between, the transformer, exists to compute a **better $h$** that summarises the whole context, not just the last token.

## ⚠️ Why this isn't enough

We still only use **one** token of context. The obvious fix is to average the embeddings of all previous tokens and use that as $h$. Try it:

- *"dog bites man"* → $h = \tfrac13(e_{\text{dog}} + e_{\text{bites}} + e_{\text{man}})$
- *"man bites dog"* → $h = \tfrac13(e_{\text{man}} + e_{\text{bites}} + e_{\text{dog}})$, **the same vector!**

An average is a "bag of words": it forgets **order**, and it gives every word the **same weight**, even though to predict the next word some earlier words matter far more than others. We need a way for each token to decide *which* earlier tokens to read, and how much. That's **attention** ([Example 3](05-example-3-self-attention.md)), plus a way to encode position ([Example 4](06-example-4-the-transformer-block.md)).

> 📘 **Definition: Bag of words.** A representation of a text that keeps only which tokens occur (and how often), discarding their order.

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 2"*. It runs the BPE merges, computes the probabilities above, and uses the real GPT-2 tokenizer on any text you type. [Notebook 03](notebooks/03_llm_real_world_gpt2.ipynb) looks for meaningful directions in GPT-2's own embeddings.

---

[⬅ Example 1](03-example-1-counting-language-model.md) · [LLM home](README.md) · [Next: Example 3 ➡](05-example-3-self-attention.md)
