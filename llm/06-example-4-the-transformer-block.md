# 6 · Example 4: Assembling a transformer block (solved by hand)

> **Goal of this page:** fix the three failures of bare attention and assemble the real thing. We add **positions** (so order matters), an **MLP** (so the model can compute and store), and the **residual stream** with **LayerNorm** (so dozens of layers can be stacked). Each piece gets a small hand calculation. At the end we count every one of GPT-2's 124 439 808 parameters by hand, and see what each layer does.
>
> **New ideas:** positional encoding (learned, sinusoidal, RoPE), MLP / feed-forward layer, ReLU and GELU, residual connection and residual stream, LayerNorm, transformer block, decoder-only stack.

[⬅ Example 3](05-example-3-self-attention.md) · [LLM home](README.md) · [Next: Example 5 ➡](07-example-5-where-memory-lives.md)

---

![One transformer block](images/06_transformer_block.png)

## Fix 1 · Positions: tell each token where it is

Attention can't see order, so we **add a position vector** to each token's embedding before the first layer:

```math
x_i^{(0)} = e[t_i] + p_i
```

> 📘 **Definition: Positional encoding.** A vector $p_i\in\mathbb R^d$ that depends only on the position $i$, added to (or otherwise combined with) the token representation so the model can tell positions apart. It can be **learned** (GPT-2 learns a $1024\times768$ table, one row per position) or **fixed** (sinusoidal), or applied inside attention (RoPE, below).

**Sinusoidal encoding, by hand.** The original transformer uses waves of different speeds:

```math
p_{i,\,2j} = \sin\!\left(\frac{i}{10000^{2j/d}}\right),\qquad p_{i,\,2j+1} = \cos\!\left(\frac{i}{10000^{2j/d}}\right).
```

With $d = 4$ the two speeds are $1$ and $1/10000^{2/4} = 1/100$:

| position $i$ | $\sin(i)$ | $\cos(i)$ | $\sin(i/100)$ | $\cos(i/100)$ |
|:-:|:-:|:-:|:-:|:-:|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.841 | 0.540 | 0.010 | 1.000 |
| 2 | 0.909 | −0.416 | 0.020 | 1.000 |

The fast waves distinguish neighbouring positions; the slow waves distinguish far-apart ones, like the second and hour hands of a clock.

![Sinusoidal positional encoding](images/06_positional_encoding.png)

Now "the cat sat" and "cat the sat" produce **different** vectors for "the" and "cat", so the keys differ, and the attention output of "sat" differs. Order is visible.

**RoPE (rotary position embedding).** Most current open models (Llama, Mistral, Qwen, …) instead **rotate** each query and key by an angle proportional to its position. For a pair of coordinates, rotating $q$ by $m\theta$ and $k$ by $n\theta$ gives

```math
\big(R_{m\theta}\,q\big)\cdot\big(R_{n\theta}\,k\big) = q\cdot\big(R_{(n-m)\theta}\,k\big),
```

so the attention score depends only on the **relative distance** $n - m$, which is what matters for language. (Rotations preserve lengths, and $R_a^{\top}R_b = R_{b-a}$.)

> 📘 **Definition: Rotary position embedding (RoPE).** A positional scheme (Su et al., 2021) that rotates each 2-D pair of query and key coordinates by an angle $i\,\theta_j$ (position $i$, a different frequency $\theta_j$ for each pair) before the dot product, making scores depend on relative position.

---

## Fix 2 · The MLP: think about each token, and remember

After attention has gathered information into each token's vector, a small two-layer neural network processes **each position independently**:

> 📘 **Definition: MLP (feed-forward) layer.** $\text{MLP}(x) = \phi(xW_1 + b_1)\,W_2 + b_2$ with $W_1\in\mathbb R^{d\times d_{ff}}$, $W_2\in\mathbb R^{d_{ff}\times d}$ and a non-linear activation $\phi$ applied element-wise. Usually $d_{ff} = 4d$ (GPT-2: $768\to3072\to768$). Each of the $d_{ff}$ hidden units is called a **neuron**.
>
> 📘 **Definition: ReLU and GELU.** $\text{ReLU}(u) = \max(0, u)$. $\text{GELU}(u) = u\,\Phi(u)$, where $\Phi$ is the standard normal CDF: a smooth ReLU (GPT-2, BERT). Many newer models use **SwiGLU**, $(\text{Swish}(xW_1)\odot xW_3)W_2$, a gated variant.

**Why non-linearity matters, by hand.** Suppose attention has put two features into a token's vector: $a$ = "the subject is plural" and $b$ = "the next word should be a verb". To predict "are" we need **both**. One ReLU neuron with weights $(1, 1)$ and bias $-1$ computes exactly that:

| $a$ | $b$ | $a + b - 1$ | $\text{ReLU}$ | meaning |
|:-:|:-:|:-:|:-:|---|
| 0 | 0 | −1 | **0** | |
| 1 | 0 | 0 | **0** | plural, but no verb expected |
| 0 | 1 | 0 | **0** | verb expected, but singular |
| 1 | 1 | 1 | **1** | plural subject **and** verb next → boost "are" |

That's logical AND. No weighted average of $a$ and $b$ can do this, because an average with non-negative weights summing to 1 always lies between its inputs. Then $W_2$ writes the neuron's output into the residual stream along a direction that raises the logit of "are". The MLP is where the network **computes new features** and, as [Example 5](07-example-5-where-memory-lives.md) shows, where it **stores facts**.

---

## Fix 3 · Residual stream and LayerNorm: make depth work

**Residual connections.** Each sub-layer doesn't *replace* the token's vector; it **adds** to it:

```math
x \leftarrow x + \text{Attention}(\text{LN}(x)),\qquad x \leftarrow x + \text{MLP}(\text{LN}(x)).
```

> 📘 **Definition: Residual connection.** Computing $x + f(x)$ instead of $f(x)$ (He et al., 2015). Its derivative is $I + f'(x)$, so gradients flow straight through even very deep stacks.
>
> 📘 **Definition: Residual stream.** The per-token vector $x_i$ that runs from the embedding to the output, which every attention and MLP sub-layer **reads from** (after LayerNorm) and **writes to** (by addition). It is the model's shared working memory for that position.

This changes how to think about the network: not a pipeline where each layer transforms the previous result, but a **shared bus**. Each component reads what it needs and adds its contribution. An early head might write "previous token was *Mr*", a later MLP reads that and writes "probably a surname next".

**LayerNorm, by hand.** Adding to the stream layer after layer makes the numbers drift in size. LayerNorm rescales each vector before it enters a sub-layer.

> 📘 **Definition: Layer normalisation (LayerNorm).** For $x\in\mathbb R^{d}$ with mean $\mu = \tfrac1d\sum_j x_j$ and variance $\sigma^2 = \tfrac1d\sum_j(x_j-\mu)^2$,
> ```math
> \text{LN}(x)_j = \gamma_j\,\frac{x_j-\mu}{\sqrt{\sigma^2+\varepsilon}} + \beta_j,
> ```
> with learned scale $\gamma$, shift $\beta$, and a tiny $\varepsilon$ (GPT-2: $10^{-5}$) to avoid dividing by 0. **RMSNorm** (Llama) skips the mean subtraction and $\beta$: $x_j\,\gamma_j/\sqrt{\tfrac1d\sum x^2+\varepsilon}$.

Take $x = (-3, 3, 3, 5)$ with $\gamma = 1$, $\beta = 0$, and ignore $\varepsilon$:

1. Mean: $\mu = (-3+3+3+5)/4 = 2$.
2. Deviations: $(-5, 1, 1, 3)$.
3. Variance: $(25+1+1+9)/4 = 9$, so the standard deviation is $3$.
4. Divide: $\text{LN}(x) = \left(-\tfrac53,\ \tfrac13,\ \tfrac13,\ 1\right)$.

![LayerNorm by hand](images/06_layernorm.png)

The direction (the pattern of which coordinates are big) is kept; the overall size is standardised.

---

## The whole block, and the whole model

> 📘 **Definition: Transformer block (pre-LN decoder block).** For the matrix $X$ of all token vectors,
> ```math
> \begin{aligned}
> X &\leftarrow X + \text{MultiHeadCausalAttention}\big(\text{LN}_1(X)\big)\\
> X &\leftarrow X + \text{MLP}\big(\text{LN}_2(X)\big)
> \end{aligned}
> ```
> GPT-2 and almost all current LLMs use this "pre-LN" arrangement (normalise *before* each sub-layer).
>
> 📘 **Definition: Decoder-only transformer (GPT architecture).** Token embedding + positions → $L$ transformer blocks → final LayerNorm → unembedding → softmax. "GPT" stands for **G**enerative **P**re-trained **T**ransformer.

```mermaid
flowchart LR
  T["token IDs"] --> E["embedding E<br/>+ positions"] --> B1["block 1"] --> B2["block 2"] --> D["⋯"] --> BL["block L"] --> N["final LN"] --> U["unembed U<br/>(logits)"] --> S["softmax"]
```

### What each layer does

| Component | Operates on | Job | Analogy |
|---|---|---|---|
| Tokenizer | text | cut into tokens, map to IDs | spelling → dictionary index |
| Embedding $E$ | one token | look up a meaning vector | dictionary entry |
| Positions $p$ / RoPE | one token | say *where* it is | page and line number |
| LayerNorm | one token | rescale the vector | volume control |
| Attention | **across tokens** | move information from earlier tokens to later ones | looking things up in your notes |
| MLP | one token | compute new features, recall stored facts | thinking, remembering |
| Residual stream | one token | carry everything forward; every layer adds to it | a shared whiteboard |
| Final LN + unembedding $U$ | last token | turn the final vector into a score per vocabulary token | saying the answer |

Researchers who probe trained models find a rough division of labour: **early layers** deal with tokens and local syntax (fixing up word pieces, the previous token), **middle layers** build up meaning and recall facts (many factual associations are found in middle-layer MLPs), and **late layers** turn that into a concrete next-token prediction. It's a tendency, not a strict rule.

## Counting GPT-2 small's parameters by hand

$V = 50\,257$, $n_{\max} = 1024$, $d = 768$, $L = 12$, $d_{ff} = 4d = 3072$.

| Part | Formula | Count |
|---|---|--:|
| token embedding $E$ (tied with $U$) | $Vd$ | 38 597 376 |
| learned positions | $n_{\max}d$ | 786 432 |
| **per block:** attention $W_Q,W_K,W_V$ + biases | $3d^2 + 3d$ | 1 771 776 |
| attention output $W_O$ + bias | $d^2 + d$ | 590 592 |
| MLP $W_1$ + bias | $4d^2 + 4d$ | 2 362 368 |
| MLP $W_2$ + bias | $4d^2 + d$ | 2 360 064 |
| two LayerNorms ($\gamma,\beta$ each) | $4d$ | 3 072 |
| **block total** | $12d^2 + 13d$ | **7 087 872** |
| 12 blocks | $\times 12$ | 85 054 464 |
| final LayerNorm | $2d$ | 1 536 |
| **total** | | **124 439 808** |

[Notebook 03](notebooks/03_llm_real_world_gpt2.ipynb) loads GPT-2 and gets exactly 124 439 808. Notice that **two thirds of each block's parameters are in the MLP**. Remember that when we ask where knowledge is stored.

## Verification table

| Quantity | Hand result | Notebooks |
|---|:-:|:-:|
| sinusoidal $p_1$ ($d=4$) | (0.841, 0.540, 0.010, 1.000) | (0.8415, 0.5403, 0.0100, 1.0000) |
| AND neuron on (1,1) / (1,0) | 1 / 0 | 1 / 0 |
| LN of $(-3,3,3,5)$ | $(-\tfrac53, \tfrac13, \tfrac13, 1)$ | (−1.6667, 0.3333, 0.3333, 1.0000) |
| GPT-2 small parameters | 124 439 808 | 124 439 808 |

---

## The formula behind what we just did

```math
\boxed{
\begin{aligned}
X^{(0)} &= E[t] + P\\
X^{(\ell)} &= X^{(\ell-1)} + \text{Attn}^{(\ell)}\big(\text{LN}(X^{(\ell-1)})\big) + \text{MLP}^{(\ell)}\big(\text{LN}(\,\cdot\,)\big),\quad \ell = 1,\dots,L\\
P(t_{n+1}\mid t_{\le n}) &= \text{softmax}\big(\text{LN}(x^{(L)}_n)\,U\big)
\end{aligned}}
```

(In the middle line, the MLP reads the stream *after* the attention update.) A rule of thumb for model size: about $12Ld^2$ parameters in the blocks, plus $Vd$ for the embeddings.

## ⚠️ What's still missing

We now have the complete architecture. But two big questions remain:

1. With **random** weights this machine outputs gibberish. All of its knowledge comes from training. How do the numbers get their values? ([Example 6](08-example-6-training.md))
2. Once trained, **where** in all these matrices is "Paris is the capital of France" actually kept, and how is it written down? ([Example 5](07-example-5-where-memory-lives.md), next.)

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 4"*. It builds a complete GPT forward pass in about 40 lines of NumPy and checks it against PyTorch. [Notebook 02](notebooks/02_llm_easy_dataset.ipynb) trains such a model on Shakespeare.

---

[⬅ Example 3](05-example-3-self-attention.md) · [LLM home](README.md) · [Next: Example 5 ➡](07-example-5-where-memory-lives.md)
