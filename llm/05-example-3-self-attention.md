# 5 · Example 3: Self-attention, the heart of the transformer (solved by hand)

> **Goal of this page:** fix "averaging forgets who did what" by letting each token **choose** which earlier tokens to read. We compute one attention head completely by hand for the sentence *"the cat sat"*: queries, keys, values, scores, scaling, the causal mask, softmax and the weighted sum. Then we see what attention still can't do.
>
> **New ideas:** query, key, value, attention score, scaled dot-product attention, causal mask, attention weights, attention head, multi-head attention, context window.

[⬅ Example 2](04-example-2-tokens-and-embeddings.md) · [LLM home](README.md) · [Next: Example 4 ➡](06-example-4-the-transformer-block.md)

---

## The idea: a soft lookup

Think of a library. You walk in with a **question** ("books about cats"). Every book has a **label** on its spine. You compare your question with every label, and you take home the **contents** of the best-matching books, more of the better matches.

Attention does exactly this for every token, using three vectors computed from that token's embedding:

> 📘 **Definition: Query, key, value.** For a token with vector $x\in\mathbb R^{d}$, an attention head computes
> ```math
> q = xW_Q,\qquad k = xW_K,\qquad v = xW_V,
> ```
> with learned matrices $W_Q, W_K\in\mathbb R^{d\times d_k}$ and $W_V\in\mathbb R^{d\times d_v}$. The **query** $q$ says "what am I looking for?", the **key** $k$ says "what do I contain?", the **value** $v$ says "what I hand over if you pick me".
>
> 📘 **Definition: Self-attention.** Attention in which the queries, keys and values all come from the same sequence, so every token attends to the tokens of its own text.

## The data

| position | token | $x$ (already includes position info, see [Example 4](06-example-4-the-transformer-block.md)) |
|:-:|:-:|:-:|
| 1 | the | (1, 0) |
| 2 | cat | (0, 2) |
| 3 | sat | (1, 1) |

Read dimension 2 as "how noun-like am I" and dimension 1 as "I need a noun to make sense" (articles and verbs do). The head's weights are

```math
W_Q=\begin{pmatrix}0&1\\0&0\end{pmatrix},\qquad W_K = W_V = \begin{pmatrix}1&0\\0&1\end{pmatrix}\ (\text{identity}),\qquad d_k = 2.
```

$W_Q$ copies dimension 1 ("I need a noun") into dimension 2 of the query, so a token that needs a noun **asks for noun-ness**. This head is a "find my noun" head. Real heads learn their own jobs during training.

![Attention, computed by hand](images/05_attention_by_hand.png)

---

## Step 1 · Queries, keys and values

Multiply each $x$ (a row vector) by the matrices. For "sat": $q = (1,1)\begin{pmatrix}0&1\\0&0\end{pmatrix} = (1\cdot0+1\cdot0,\ 1\cdot1+1\cdot0) = (0, 1)$.

| token | query $q = xW_Q$ | key $k = x$ | value $v = x$ |
|:-:|:-:|:-:|:-:|
| the | (0, 1) | (1, 0) | (1, 0) |
| cat | (0, 0) | (0, 2) | (0, 2) |
| sat | (0, 1) | (1, 1) | (1, 1) |

## Step 2 · Scores: how well does each query match each key?

> 📘 **Definition: Attention score.** $s_{ij} = q_i\cdot k_j$, the dot product of the query of token $i$ with the key of token $j$. In matrix form $S = QK^{\top}$.

For the query of "sat", $q = (0, 1)$:

```math
q\cdot k_{\text{the}} = (0,1)\cdot(1,0) = 0,\qquad q\cdot k_{\text{cat}} = (0,1)\cdot(0,2) = 2,\qquad q\cdot k_{\text{sat}} = (0,1)\cdot(1,1) = 1.
```

"sat" asked for noun-ness, and "cat" has the most.

## Step 3 · Scale by $\sqrt{d_k}$

Divide by $\sqrt{d_k} = \sqrt2 \approx 1.414$: the scores become $0,\ 1.414,\ 0.707$.

**Why?** If the entries of $q$ and $k$ are random with variance 1, then $q\cdot k$ is a sum of $d_k$ terms and has variance $d_k$. In GPT-2, $d_k = 64$, so raw scores would be about 8× larger than intended, softmax would put almost all weight on one token, and its gradients would vanish. Dividing by $\sqrt{d_k}$ brings the variance back to 1.

> 📘 **Definition: Scaled dot-product attention.** $\text{Attention}(Q,K,V) = \text{softmax}\!\left(\dfrac{QK^{\top}}{\sqrt{d_k}} + M\right)V$, with softmax applied to each row and $M$ the mask below. (Vaswani et al., 2017.)

## Step 4 · The causal mask: no peeking at the future

When the model predicts what comes after "cat", the word "sat" must not be visible: at generation time it doesn't exist yet. So token $i$ may only attend to positions $j\le i$.

> 📘 **Definition: Causal mask.** The matrix $M$ with $M_{ij} = 0$ if $j\le i$ and $M_{ij} = -\infty$ if $j > i$. Adding it to the scores makes $e^{-\infty} = 0$, so future tokens get exactly zero weight. Models that use it are called **causal** or **decoder-only**.

For "sat" (the last token) nothing is masked. For "the" and "cat", the later tokens are.

## Step 5 · Softmax: scores become weights

> 📘 **Definition: Attention weights.** $a_{ij} = \text{softmax}_j(s_{ij}/\sqrt{d_k} + M_{ij})$: non-negative and summing to 1 over $j$ for each query $i$. $a_{ij}$ is "how much token $i$ reads from token $j$".

For "sat": $e^{0} = 1$, $e^{1.414} = 4.113$, $e^{0.707} = 2.028$; total $7.141$:

```math
a_{\text{sat}\to\text{the}} = \frac{1}{7.141} = 0.140,\qquad a_{\text{sat}\to\text{cat}} = \frac{4.113}{7.141} = \mathbf{0.576},\qquad a_{\text{sat}\to\text{sat}} = \frac{2.028}{7.141} = 0.284.
```

"sat" spends 57.6% of its attention on its subject "cat". ✓

## Step 6 · Weighted sum of the values

```math
\text{out}_{\text{sat}} = 0.140\,(1,0) + 0.576\,(0,2) + 0.284\,(1,1) = (0.140+0.284,\ \ 1.152+0.284) = \boxed{(0.424,\ 1.436)}
```

![The four stages for the query "sat"](images/05_attention_steps.gif)

## Step 7 · The other two rows

- **"the"** can only see itself: weight 1, output $v_{\text{the}} = (1, 0)$.
- **"cat"** has query $(0,0)$: it asks for nothing in particular, so both visible scores are 0 and softmax splits evenly, $(0.5, 0.5)$. Output $= 0.5(1,0) + 0.5(0,2) = (0.5, 1)$.

The full attention matrix (rows = queries, columns = keys):

| | the | cat | sat | output |
|:-:|:-:|:-:|:-:|:-:|
| **the** | 1 | 0 (masked) | 0 (masked) | (1, 0) |
| **cat** | 0.5 | 0.5 | 0 (masked) | (0.5, 1) |
| **sat** | 0.140 | 0.576 | 0.284 | (0.424, 1.436) |

## Verification table

| Quantity | Hand result | Notebook 01 (NumPy and PyTorch) |
|---|:-:|:-:|
| scores for "sat" | (0, 2, 1) | (0, 2, 1) |
| scaled | (0, 1.414, 0.707) | (0, 1.4142, 0.7071) |
| weights for "sat" | (0.140, 0.576, 0.284) | (0.1400, 0.5760, 0.2840) |
| output for "sat" | (0.424, 1.436) | (0.4240, 1.4359) |
| output for "cat" | (0.5, 1) | (0.5, 1) |

---

## Multi-head attention: several questions at once

One head asks one kind of question. A real layer runs $h$ heads **in parallel**, each with its own $W_Q, W_K, W_V$ of width $d_k = d/h$, then concatenates their outputs and mixes them with an output matrix $W_O$:

```math
\text{MultiHead}(X) = \text{Concat}\big(\text{head}_1,\ \text{head}_2,\ \dots,\ \text{head}_h\big)\,W_O,\qquad W_O\in\mathbb R^{d\times d}.
```

> 📘 **Definition: Attention head.** One independent set of $(W_Q, W_K, W_V)$ computing one attention pattern.
>
> 📘 **Definition: Multi-head attention.** $h$ attention heads run in parallel on the same input, with outputs concatenated and projected by $W_O$. GPT-2 small: $h = 12$ heads of size $d_k = 64$ in each of 12 layers, so 144 heads in total.

In trained models, researchers find heads with recognisable jobs: one looks at the previous token, one at the subject of the verb, one at the matching opening bracket, and **induction heads** that copy patterns ("Mr Dursley … Mr → Dursley"), the basic machinery of in-context learning ([Example 7](09-example-7-from-predictor-to-chatgpt.md)).

![Common attention patterns](images/05_attention_patterns.png)

---

## The formula behind what we just did

```math
\boxed{\;\text{Attention}(X) = \text{softmax}\!\left(\frac{(XW_Q)(XW_K)^{\top}}{\sqrt{d_k}} + M\right)XW_V\;}
```

- **Cost:** the score matrix is $n\times n$ for a text of $n$ tokens, so attention costs $O(n^2 d)$ time and (naively) $O(n^2)$ memory. Doubling the context quadruples the attention work. This is why the **context window** is limited, and why long contexts are expensive ([How computers run LLMs](11-how-computers-run-llms.md)).

> 📘 **Definition: Context window (context length).** The maximum number of tokens $n_{\max}$ the model can attend over at once: 1 024 for GPT-2, 2 048 for GPT-3, and from 128 000 to over a million tokens for current frontier models. Tokens beyond it are simply not visible.

## ⚠️ Why attention alone isn't enough

**1. It is blind to order.** Swap "the" and "cat": the query of "sat" sees exactly the same set of keys and values, the dot products don't change, and the output is still $(0.424, 1.436)$. Without extra information, attention treats the earlier tokens as an unordered set. *"dog bites man"* and *"man bites dog"* would look the same to the last token. We need to put **position** into the vectors.

> 📘 **Definition: Permutation invariance.** A function is permutation-invariant if reordering its inputs leaves the output unchanged. Attention without position information is permutation-invariant in the keys/values it reads.

**2. It only mixes; it doesn't think.** Every output is a weighted **average** of value vectors. It can move information from one token to another, but it can't compute something new from it, such as "if the subject is plural, then use *are*". It also can't recall facts that aren't somewhere in the text, like "Paris is in France". We need a per-token **non-linear** computation with its own stored knowledge: the **MLP**.

**3. One layer is shallow.** Real understanding needs many rounds of "gather, then process". Stacking dozens of layers needs two stabilisers, **residual connections** and **LayerNorm**.

All three fixes together make the **transformer block** ([Example 4](06-example-4-the-transformer-block.md)).

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 3"*. It reproduces every number above in NumPy, checks them against PyTorch's `scaled_dot_product_attention`, and demonstrates the permutation problem. [Notebook 03](notebooks/03_llm_real_world_gpt2.ipynb) plots the real attention patterns of GPT-2 and finds its induction heads.

---

[⬅ Example 2](04-example-2-tokens-and-embeddings.md) · [LLM home](README.md) · [Next: Example 4 ➡](06-example-4-the-transformer-block.md)
