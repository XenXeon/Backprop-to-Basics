# 10 · LLM math cheat-sheet

> Every formula from the worked examples, in one place, in the order they build on each other. Each block links back to the example where it was introduced. The full definitions, with plain-English explanations, are on the [vocabulary page](02-vocabulary.md).

[⬅ Example 7](09-example-7-from-predictor-to-chatgpt.md) · [LLM home](README.md) · [Next: How computers run LLMs ➡](11-how-computers-run-llms.md)

---

## 0. Key definitions (exam-style, one line each)

| Term | Definition |
|---|---|
| [Language model](02-vocabulary.md#language-model) | $P(t_1..t_n) = \prod_k P_\theta(t_k\mid t_{<k})$. |
| [Cross-entropy](02-vocabulary.md#cross-entropy-loss) | $\mathcal L = -\frac1N\sum_k\ln P_\theta(t_k\mid t_{<k})$. |
| [Perplexity](02-vocabulary.md#perplexity) | $e^{\mathcal L}$. |
| [Softmax](02-vocabulary.md#softmax) | $\text{softmax}(z)_v = e^{z_v}/\sum_u e^{z_u}$. |
| [Embedding](02-vocabulary.md#embedding-and-embedding-matrix) | $e_i = \mathbf 1_i^{\top}E$, row $i$ of $E\in\mathbb R^{V\times d}$. |
| [Query / key / value](02-vocabulary.md#query-key-value) | $q = xW_Q$, $k = xW_K$, $v = xW_V$. |
| [Causal mask](02-vocabulary.md#causal-mask) | $M_{ij} = 0$ if $j\le i$, else $-\infty$. |
| [Residual stream](02-vocabulary.md#residual-stream) | per-token vector updated by $x\leftarrow x+f(\text{LN}(x))$. |
| [LayerNorm](02-vocabulary.md#layer-normalisation-layernorm-and-rmsnorm) | $\gamma\odot(x-\mu)/\sqrt{\sigma^2+\varepsilon}+\beta$. |
| [Key–value memory](02-vocabulary.md#keyvalue-memory-mlp-view) | $\text{MLP}(x) = \sum_i\phi(x\cdot k_i+b_i)v_i$. |
| [Superposition](02-vocabulary.md#superposition) | more features than dimensions, using nearly orthogonal directions. |
| [KV cache](02-vocabulary.md#kv-cache) | stored $K, V$ of past tokens: $2Ln_{kv}d_{\text{head}}$ numbers per token. |
| [Bradley–Terry](02-vocabulary.md#reward-model-and-bradleyterry) | $P(A\succ B) = \sigma(r_A - r_B)$. |
| [Temperature](02-vocabulary.md#temperature) | $p = \text{softmax}(z/T)$. |
| [Top-p](02-vocabulary.md#top-p-nucleus-sampling) | sample from the smallest top set with total probability $\ge p$. |

## 1. Counting model ([Example 1](03-example-1-counting-language-model.md))

```math
P(B\mid A) = \frac{\text{count}(A\,B)}{\text{count}(A\,\cdot)},\qquad
P_{\text{add-1}}(B\mid A) = \frac{\text{count}(A\,B)+1}{\text{count}(A\,\cdot)+V}
```

```math
\mathcal L = -\frac1N\sum_{k=1}^{N}\ln P(t_k\mid t_{<k}),\qquad \text{PPL} = e^{\mathcal L} = P(t_1..t_N)^{-1/N}
```

*Example:* $P(\text{the cat sat .}) = 1/3$, $\text{PPL} = 3^{1/4} = 1.316$.

## 2. Embeddings and output layer ([Example 2](04-example-2-tokens-and-embeddings.md))

```math
z_w = h\cdot u_w,\qquad z = hU,\qquad P(w\mid\cdot) = \text{softmax}(z)_w,\qquad \cos(a,b) = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}
```

*Example:* $e_{\text{dog}} = (1, 0.5)$ gives $P(\text{ran}\mid\text{dog}) = 0.348$; king − man + woman = queen.

## 3. Attention ([Example 3](05-example-3-self-attention.md))

```math
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V,\qquad Q = XW_Q,\ K = XW_K,\ V = XW_V
```

```math
\text{MultiHead}(X) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O,\qquad d_k = d/h
```

*Example:* query "sat" → weights (0.140, 0.576, 0.284), output (0.424, 1.436). Cost $O(n^2d)$.

## 4. The block ([Example 4](06-example-4-the-transformer-block.md))

```math
p_{i,2j} = \sin\!\left(\frac{i}{10000^{2j/d}}\right),\quad p_{i,2j+1} = \cos\!\left(\frac{i}{10000^{2j/d}}\right);\qquad (R_{m\theta}q)\cdot(R_{n\theta}k) = q\cdot R_{(n-m)\theta}\,k
```

```math
\text{MLP}(x) = \phi(xW_1+b_1)W_2+b_2,\qquad \text{GELU}(u) = u\,\Phi(u),\qquad \text{LN}(x)_j = \gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_j
```

```math
X\leftarrow X+\text{Attn}(\text{LN}_1X),\qquad X\leftarrow X+\text{MLP}(\text{LN}_2X),\qquad P(t_{n+1}\mid t_{\le n}) = \text{softmax}\big(\text{LN}(x^{(L)}_n)U\big)
```

```math
N_{\text{params}}\approx 12Ld^2 + Vd\qquad(\text{GPT-2 small: }124\,439\,808)
```

*Example:* $\text{LN}(-3,3,3,5) = (-\tfrac53,\tfrac13,\tfrac13,1)$.

## 5. Memory ([Example 5](07-example-5-where-memory-lives.md))

```math
\text{MLP}(x) = \sum_{i=1}^{d_{ff}}\phi(x\cdot k_i+b_i)\,v_i,\qquad \text{read-out of feature }f:\ \text{ReLU}(x\cdot f)
```

```math
\text{KV bytes per token} = 2\cdot L\cdot n_{kv}\cdot d_{\text{head}}\cdot b\qquad(\text{GPT-2 small, }b = 2:\ 36\,864\ \text{B})
```

*Example:* Paris key fires, $P(\text{France}) = e^2/(e^2+1) = 0.881$.

## 6. Training ([Example 6](08-example-6-training.md))

```math
\frac{\partial\mathcal L}{\partial z} = p - y,\qquad \frac{\partial\mathcal L}{\partial u_w} = (p_w-y_w)\,h,\qquad \frac{\partial\mathcal L}{\partial h} = \sum_w(p_w-y_w)\,u_w,\qquad \theta\leftarrow\theta-\eta\nabla_\theta\mathcal L
```

```math
C_{\text{train}}\approx 6ND,\qquad C_{\text{inference}}\approx 2N\ \text{per token},\qquad D_{\text{Chinchilla}}\approx 20N
```

```math
\mathcal L_{\text{RM}} = -\ln\sigma(r_w - r_l),\qquad
\max_\theta\ \mathbb E[r] - \beta\,\text{KL}(\pi_\theta\parallel\pi_{\text{ref}}),\qquad
\mathcal L_{\text{DPO}} = -\ln\sigma\!\Big(\beta\Big[\ln\tfrac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)}-\ln\tfrac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\Big]\Big)
```

```math
A_i^{\text{GRPO}} = \frac{r_i - \text{mean}(r)}{\text{std}(r)}
```

*Example:* logits (2, 1, 0) → loss 0.408 → one step → 0.258; $\sigma(2) = 0.881$; rewards (1,0,0,1) → advantages (+1,−1,−1,+1).

## 7. Generation ([Example 7](09-example-7-from-predictor-to-chatgpt.md))

```math
p = \text{softmax}(z/T);\qquad \text{top-}k:\ p_w\mapsto\frac{p_w[w\in\text{top }k]}{\sum_{u\in\text{top }k}p_u};\qquad \text{top-}p:\ S = \text{smallest top set with }\textstyle\sum_{S}p\ge p
```

*Example:* $T = 0.5$ on (2, 1, 0) → (0.867, 0.117, 0.016); top-p 0.8 on (0.5, 0.25, 0.15, 0.1) → $(\tfrac59, \tfrac5{18}, \tfrac16)$; induction head weight $e^5/(e^5+3) = 0.980$.

## 8. Shapes of one GPT forward pass

| Tensor | Shape | GPT-2 small |
|---|---|---|
| token IDs | $n$ | up to 1 024 |
| $X$ (residual stream) | $n\times d$ | $n\times768$ |
| $Q, K, V$ per head | $n\times d_k$ | $n\times64$, 12 heads |
| attention scores per head | $n\times n$ | $1024\times1024$ max |
| MLP hidden | $n\times 4d$ | $n\times3072$ |
| logits | $n\times V$ | $n\times50\,257$ |

---

[⬅ Example 7](09-example-7-from-predictor-to-chatgpt.md) · [LLM home](README.md) · [Next: How computers run LLMs ➡](11-how-computers-run-llms.md)
