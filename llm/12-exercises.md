# 12 · Exercises (with full solutions)

> Pencil and paper first, then open the solution. Each exercise mirrors one of the worked examples. You can check any numeric answer in the [from-scratch notebook](notebooks/01_llm_from_scratch.ipynb) by changing the numbers in the matching section.

[⬅ How computers run LLMs](11-how-computers-run-llms.md) · [LLM home](README.md) · [Next: A short history of LLMs ➡](13-history-and-timeline.md)

---

### Exercise 0 · Definitions (⭐, do this first)

Write the precise definition of each term, with its formula, without looking. Then compare with the solution (or the [vocabulary page](02-vocabulary.md)).

1. Language model (with the chain rule), and autoregressive generation
2. Cross-entropy loss and perplexity
3. Softmax
4. Scaled dot-product attention, including the causal mask
5. Residual stream, and a pre-LN transformer block
6. MLP as a key–value memory
7. KV cache, and its size per token
8. Temperature, top-k and top-p sampling
9. The Bradley–Terry model and the RLHF objective

<details><summary>Solution</summary>

1. A language model is a distribution over token sequences, $P(t_1..t_n) = \prod_k P_\theta(t_k\mid t_{<k})$. Autoregressive generation samples $t_{n+1}\sim P_\theta(\cdot\mid t_{\le n})$, appends it and repeats.
2. $\mathcal L = -\tfrac1N\sum_k\ln P_\theta(t_k\mid t_{<k})$; $\text{PPL} = e^{\mathcal L}$.
3. $\text{softmax}(z)_v = e^{z_v}/\sum_u e^{z_u}$.
4. $\text{softmax}\big(QK^{\top}/\sqrt{d_k}+M\big)V$, with $Q = XW_Q$, $K = XW_K$, $V = XW_V$, and $M_{ij} = 0$ for $j\le i$, $-\infty$ for $j>i$.
5. The residual stream is the per-token vector that every sub-layer reads (through LayerNorm) and adds its output to. Block: $X\leftarrow X+\text{Attn}(\text{LN}_1X)$, then $X\leftarrow X+\text{MLP}(\text{LN}_2X)$.
6. $\text{MLP}(x) = \sum_i\phi(x\cdot k_i+b_i)v_i$: column $k_i$ of $W_1$ is a key, row $v_i$ of $W_2$ is the value written when the key matches.
7. The stored keys and values of all previous tokens for every layer and KV head; $2\cdot L\cdot n_{kv}\cdot d_{\text{head}}\cdot b$ bytes per token ($b$ bytes per number).
8. Temperature: $p = \text{softmax}(z/T)$. Top-k: keep the $k$ most probable tokens and renormalise. Top-p: keep the smallest set of most probable tokens whose probabilities sum to at least $p$, and renormalise.
9. $P(A\succ B) = \sigma(r_A - r_B)$, with reward-model loss $-\ln\sigma(r_w - r_l)$. RLHF: $\max_\theta\mathbb E[r(x,y)] - \beta\,\text{KL}(\pi_\theta\parallel\pi_{\text{ref}})$.

</details>

---

### Exercise 1 · A bigram model (⭐)

Corpus: `<s> I like tea .` · `<s> I like coffee .` · `<s> you like tea .`
(a) Write the bigram probabilities. (b) Compute $P(\text{I like coffee .})$. (c) Compute the cross-entropy and perplexity of that sentence. (d) What is $P(\text{you like coffee .})$? Is that sensible?

<details><summary>Solution</summary>

(a) $P(\text{I}\mid\text{<s>}) = 2/3$, $P(\text{you}\mid\text{<s>}) = 1/3$, $P(\text{like}\mid\text{I}) = P(\text{like}\mid\text{you}) = 1$, $P(\text{tea}\mid\text{like}) = 2/3$, $P(\text{coffee}\mid\text{like}) = 1/3$, $P(.\mid\text{tea}) = P(.\mid\text{coffee}) = 1$.

(b) $\tfrac23\cdot1\cdot\tfrac13\cdot1 = \tfrac29\approx0.222$.

(c) $\mathcal L = -\tfrac14\ln\tfrac29 = \tfrac{1.504}{4} = 0.376$ nats; $\text{PPL} = (9/2)^{1/4} = 1.456$.

(d) $\tfrac13\cdot1\cdot\tfrac13\cdot1 = \tfrac19$. It is non-zero even though the sentence never occurred, because "like" forgets who is speaking. Here the bigram's short memory happens to help. In [Example 1](03-example-1-counting-language-model.md) it hurt ("dog ran" got 0, because "dog → ran" was an unseen pair).

</details>

---

### Exercise 2 · Byte-pair encoding (⭐⭐)

Word counts: hug ×10, pug ×5, pun ×12, bun ×4, hugs ×5 (no end-of-word marker). Perform the first 3 BPE merges. Then tokenise "bug" and "mug".

<details><summary>Solution</summary>

Merge 1: pair counts u g = 10+5+5 = **20**, p u = 17, u n = 16, h u = 15, g s = 5, b u = 4 → **u+g → ug**.
Merge 2: u n = **16**, h ug = 15, p u = 12, … → **u+n → un**.
Merge 3: h ug = **15**, p un = 12, … → **h+ug → hug**.

Words are now: `hug`, `p ug`, `p un`, `b un`, `hug s`.

"bug" → b u g → (u+g) → **[b] [ug]**. "mug" → "m" isn't in the vocabulary, so a character-level BPE would emit an unknown token for it: **[UNK] [ug]**. This is why GPT-2 and later models start from all 256 **bytes**: then every string can be encoded.

</details>

---

### Exercise 3 · Logits and softmax (⭐)

A final hidden vector is $h = (2, -1)$, and three output vectors are $u_a = (1, 0)$, $u_b = (0, 1)$, $u_c = (1, 1)$. Compute the logits and the probabilities. Which token's probability rises most if $h$ moves to $(2, 0)$?

<details><summary>Solution</summary>

Logits: $z = (2, -1, 1)$. $e^2 = 7.389$, $e^{-1} = 0.368$, $e^{1} = 2.718$, total 10.475 → $p = (0.705, 0.035, 0.259)$.

With $h = (2, 0)$: $z = (2, 0, 2)$ → $p = (0.468, 0.063, 0.468)$. Token $c$ rises the most (0.259 → 0.468): moving $h$ up the second axis raises both $u_b$'s and $u_c$'s logits by 1, and $c$ started much higher than $b$.

</details>

---

### Exercise 4 · One attention step (⭐⭐)

Two tokens with $x_1 = (1, 0)$ and $x_2 = (1, 1)$; $W_Q = W_K = W_V = I$; $d_k = 2$; causal mask. Compute the attention weights and output for both tokens. What would change without the mask?

<details><summary>Solution</summary>

Token 1 can only see itself: weight 1, output $(1, 0)$.

Token 2: $q = (1,1)$; scores $q\cdot k_1 = 1$, $q\cdot k_2 = 2$; scaled $0.707, 1.414$; $e^{0.707} = 2.028$, $e^{1.414} = 4.113$ → weights $(0.330, 0.670)$. Output $0.330(1,0) + 0.670(1,1) = (1, 0.670)$.

Without the mask, token 1 would also see token 2: scores $(1, 1)$ → weights $(0.5, 0.5)$ → output $(1, 0.5)$. During training that would let token 1 peek at the very token it's supposed to predict, so the model would learn to cheat and then fail at generation time, when that token doesn't exist yet.

</details>

---

### Exercise 5 · LayerNorm (⭐)

Compute $\text{LN}(x)$ for $x = (4, -4, 2, 2)$ with $\gamma = 1$, $\beta = 0$, $\varepsilon = 0$. Then compute it for $10x$. What do you notice?

<details><summary>Solution</summary>

Mean $1$; deviations $(3, -5, 1, 1)$; variance $(9+25+1+1)/4 = 9$; std 3. $\text{LN}(x) = (1, -\tfrac53, \tfrac13, \tfrac13)$.

For $10x$ the mean is 10, the deviations and std are 10× larger, and the result is **identical**. LayerNorm removes overall scale (and shift), keeping only the pattern.

</details>

---

### Exercise 6 · Counting parameters (⭐⭐)

GPT-2 medium has $d = 1024$, $L = 24$, $V = 50\,257$, context 1 024, $d_{ff} = 4d$, tied embeddings. Count its parameters exactly. What fraction is in the MLPs?

<details><summary>Solution</summary>

| part | count |
|---|--:|
| token embedding $Vd$ | 51 463 168 |
| positions $1024d$ | 1 048 576 |
| per block $12d^2+13d$ | 12 596 224 |
| 24 blocks | 302 309 376 |
| final LN $2d$ | 2 048 |
| **total** | **354 823 168** |

MLP per block: $8d^2+5d = 8\,393\,728$; × 24 = 201 449 472, i.e. **57%** of all parameters (two thirds of the block parameters). Notebook 03 confirms the total with `GPT2Config(n_embd=1024, n_layer=24, n_head=16)`.

</details>

---

### Exercise 7 · KV cache budget (⭐⭐)

A model has 32 layers, 32 attention heads of size 128 ($d = 4096$) and stores its KV cache in 16-bit. (a) How many bytes per token? (b) How much for an 8 192-token context? (c) And with grouped-query attention using 8 KV heads? (d) How many such 8k-token conversations fit in 40 GB of spare GPU memory, in each case?

<details><summary>Solution</summary>

(a) $2\times32\times(32\times128)\times2 = 524\,288$ bytes = 0.5 MiB per token.
(b) $\times8192 = 4$ GiB.
(c) With 8 KV heads: ¼ of that, **1 GiB**.
(d) 40 GB ≈ 37 GiB: about 9 conversations without GQA, about 37 with GQA. This is why nearly all recent models use GQA: the KV cache, not the weights, often limits how many users one GPU can serve.

</details>

---

### Exercise 8 · A training step (⭐⭐)

Logits $z = (0, 0, 0)$; the correct token is the first one. (a) Compute $p$, the loss, and $\partial\mathcal L/\partial z$. (b) Take one gradient step with learning rate $\eta = 3$. What are the new probabilities and the new loss? (c) Why does the gradient of the correct token's logit have the opposite sign to the others?

<details><summary>Solution</summary>

(a) $p = (\tfrac13,\tfrac13,\tfrac13)$; $\mathcal L = \ln3 = 1.099$; $\partial\mathcal L/\partial z = p - y = (-\tfrac23, \tfrac13, \tfrac13)$.

(b) $z\leftarrow z - 3(p-y) = (2, -1, -1)$. $p_1 = e^2/(e^2+2e^{-1}) = 7.389/8.125 = 0.909$; $p = (0.909, 0.045, 0.045)$; $\mathcal L = -\ln0.909 = 0.095$.

(c) $\partial\mathcal L/\partial z_w = p_w - y_w$. For the correct token $y_w = 1 > p_w$, so the gradient is negative and descent raises its logit. For the others $y_w = 0$, so the gradient equals $p_w>0$ and descent lowers them, each in proportion to the probability it wrongly claimed. The gradients always sum to 0.

</details>

---

### Exercise 9 · Decoding (⭐)

The next-token distribution is $(0.4, 0.3, 0.2, 0.1)$. (a) Apply top-k with $k = 3$. (b) Apply top-p with $p = 0.65$. (c) Show that temperature $T$ turns probabilities $p_w$ into $p_w^{1/T}$ (renormalised), and apply $T = 0.5$.

<details><summary>Solution</summary>

(a) Keep $(0.4, 0.3, 0.2)$, total 0.9 → $(\tfrac49,\tfrac39,\tfrac29) = (0.444, 0.333, 0.222)$.

(b) Running totals 0.4, **0.7** ≥ 0.65 → keep 2 tokens → $(\tfrac47,\tfrac37) = (0.571, 0.429)$.

(c) $p_w\propto e^{z_w}$, so $e^{z_w/T} = (e^{z_w})^{1/T}\propto p_w^{1/T}$. With $T = 0.5$: square and renormalise: $(0.16, 0.09, 0.04, 0.01)/0.30 = (0.533, 0.300, 0.133, 0.033)$. The top token gains and the tail shrinks.

</details>

---

### Exercise 10 · Memory and reasoning (⭐⭐⭐)

(a) **Store a fact.** Using the 3-D residual space of [Example 5](07-example-5-where-memory-lives.md) extended with a 4th dimension "subject is Berlin", write the key, bias and value of a new neuron that makes *"Berlin is the capital of"* predict "Germany", without disturbing the Paris and Tokyo facts. Check that it doesn't fire for Paris.

(b) **Rewards.** A reward model gives two answers equal scores. What preference probability does it predict? A GRPO group has rewards $(1, 1, 1, 0)$; compute the advantages. Which answer is pushed hardest, and why?

(c) **Thinking costs.** How many FLOPs does GPT-2 small spend writing a 100-token chain of thought? Why can't it simply spend the same amount of computation on a single token instead?

<details><summary>Solution</summary>

(a) Residual for "Berlin is the capital of": $x = (0, 0, 1, 1)$ (dims: Paris, Tokyo, country-question, Berlin). New neuron: key $k_3 = (0, 0, 1, 1)$, bias $-1$, value "+2 on the Germany logit". Berlin: $x\cdot k_3 - 1 = 2 - 1 = 1$, so it fires. Paris, $x = (1,0,1,0)$: $x\cdot k_3 - 1 = 1 - 1 = 0$, so it stays silent. The old neurons see $k_1\cdot x - 1 = 1 - 1 = 0$ and $k_2\cdot x - 1 = 0$ for Berlin, so they stay silent too. Each fact needs **both** parts of its key, which is why the bias threshold matters.

(b) $\sigma(0) = 0.5$, a coin flip. GRPO: mean 0.75, std $\sqrt{0.1875} = 0.433$, so the advantages are $(+0.577, +0.577, +0.577, -1.732)$. The single wrong answer gets the largest push (down): when most attempts succeed, the rare failure is the most informative.

(c) $\approx 2N$ per token $= 2\times124\times10^6\times100\approx2.5\times10^{10}$ FLOPs. A single token's computation is fixed by the architecture: exactly $L = 12$ layers of fixed width, the same for every token. The model has no way to "loop" internally. More tokens is the only way to get more serial steps, and each written token is also memory that later steps can read.

</details>

---

[⬅ How computers run LLMs](11-how-computers-run-llms.md) · [LLM home](README.md) · [Next: A short history of LLMs ➡](13-history-and-timeline.md)
