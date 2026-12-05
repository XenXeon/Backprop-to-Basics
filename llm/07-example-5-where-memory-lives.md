# 7 · Example 5: Where an LLM's memory lives, and how it is written down (solved by hand)

> **Goal of this page:** answer *"where is the knowledge stored, and in what form?"* with concrete numbers. We look up a fact in an MLP layer by hand, pack three concepts into two dimensions (superposition), size GPT-2's working memory (the KV cache) in bytes, and then look at the memory that lives *outside* the network.
>
> **New ideas:** parametric memory, key–value memory, feature, superposition, polysemantic neuron, sparse autoencoder, in-context memory, KV cache, statelessness, retrieval-augmented generation (RAG).

[⬅ Example 4](06-example-4-the-transformer-block.md) · [LLM home](README.md) · [Next: Example 6 ➡](08-example-6-training.md)

---

![Where does an LLM keep what it knows?](images/07_memory_map.png)

An LLM has **no database, no list of facts and no stored documents** inside it. It has exactly two kinds of numbers: the **weights**, fixed after training, and the **activations**, computed fresh for the tokens in front of it. Everything it "knows" or "remembers" lives in one of these, or in tools outside the model.

> 📘 **Definition: Parametric memory.** Knowledge stored in the model's weights. It's written only by training, is the same for every user and conversation, and is compressed and approximate.
>
> 📘 **Definition: Activations.** The intermediate vectors computed while processing a particular input: the residual stream, attention scores, MLP hidden units, keys and values. They exist only during that computation (or in the KV cache).

---

## Part A · Parametric memory: facts as key → value lookups in the MLP

Researchers (Geva et al., 2021, *"Transformer Feed-Forward Layers Are Key-Value Memories"*; Meng et al., 2022, *ROME*) found that MLP layers behave like **lookup tables**:

- each row of $W_1$ (each hidden neuron's input weights) is a **key**, a pattern to detect in the residual stream;
- the ReLU/GELU decides how strongly that key **fires**;
- the matching row of $W_2$ is a **value**, a vector added to the stream when the key fires, which pushes up the logits of related tokens.

> 📘 **Definition: Key–value memory (MLP view).** Writing $\text{MLP}(x) = \sum_{i=1}^{d_{ff}}\phi(x\cdot k_i + b_i)\,v_i$, where $k_i$ is column $i$ of $W_1$ and $v_i$ is row $i$ of $W_2$. Each neuron $i$ is a memory slot: if the input matches key $k_i$, value $v_i$ is written into the residual stream.

### The data

Prompt: *"Paris is the capital of"*. Assume attention has already moved information about the subject into the last token's residual stream. We use 3 interpretable dimensions:

| dimension | 1 | 2 | 3 |
|---|---|---|---|
| meaning | "subject is Paris" | "subject is Tokyo" | "asking for a country" |
| $x$ for *"Paris is the capital of"* | 1 | 0 | 1 |

The MLP has 2 neurons (2 facts) with bias $-1$ each:

| neuron | key $k_i$ (detects) | value $v_i$ (writes) |
|:-:|:-:|---|
| 1 | (1, 0, 1) = Paris **and** country-question | +2 to the logit of "France" |
| 2 | (0, 1, 1) = Tokyo **and** country-question | +2 to the logit of "Japan" |

![An MLP layer as a key-value memory](images/07_kv_memory.png)

### Step 1 · Match against every key

```math
x\cdot k_1 = 1\cdot1 + 0\cdot0 + 1\cdot1 = 2,\qquad x\cdot k_2 = 1\cdot0 + 0\cdot1 + 1\cdot1 = 1.
```

### Step 2 · Fire (ReLU with bias −1)

```math
h_1 = \text{ReLU}(2-1) = 1,\qquad h_2 = \text{ReLU}(1-1) = 0.
```

The bias acts as a threshold: half a match (only "country-question") is not enough. Both parts of the key must be present, the AND from [Example 4](06-example-4-the-transformer-block.md#fix-2--the-mlp-think-about-each-token-and-remember).

### Step 3 · Write the values

```math
\text{MLP}(x) = h_1v_1 + h_2v_2 = 1\cdot(+2\ \text{on France}) + 0 = (\text{France}: 2,\ \text{Japan}: 0)
```

### Step 4 · Read out the prediction

```math
P(\text{France}) = \frac{e^{2}}{e^{2}+e^{0}} = \frac{7.389}{8.389} = \boxed{0.881}
```

For *"Tokyo is the capital of"*, $x = (0, 1, 1)$, neuron 2 fires instead and $P(\text{Japan}) = 0.881$.

**Editing a memory.** Change $v_1$ to "+2 on Italy" and the model now confidently says *"Paris is the capital of Italy"*, while the Tokyo fact is untouched. ROME did essentially this to GPT-style models: it located a fact in a middle-layer MLP and rewrote it with a single low-rank weight update.

### What this looks like in a real model

- GPT-2 small has $12\times3072 = 36\,864$ MLP neurons; large models have millions. Facts are **not** one-neuron-per-fact. Each fact is spread over many neurons and layers, and each neuron takes part in many facts. The key/value picture is still the best simple mental model.
- Recalling a fact is a small circuit: early layers build up the subject ("Eiffel" + "Tower" → *Eiffel Tower*), middle-layer MLPs add attributes of the subject to its vector, and late attention heads copy the relevant attribute to the last position, where it becomes the prediction (Geva et al., 2023).
- How much fits? Controlled experiments (Allen-Zhu & Li, 2024) measured roughly **2 bits of factual knowledge per parameter**. Facts seen only once or twice in training are often not stored at all, which is one root of **hallucination**: the model produces the *kind* of answer that fits, without the specific fact behind it.

---

## Part B · How knowledge is represented: features, directions and superposition

> 📘 **Definition: Feature.** A property of the input that the model represents internally ("this token is French", "this is inside a code block", "the subject is plural"). Under the linear representation hypothesis, each feature corresponds to a **direction** $f$ in activation space, and its strength is read out by a dot product $x\cdot f$.

A 768-dimensional residual stream could hold 768 perfectly separate (orthogonal) features. But language involves far more concepts than that. Models get around this by storing features **almost** orthogonally, and accepting a little interference.

> 📘 **Definition: Superposition.** Representing more features than there are dimensions, by assigning them nearly-orthogonal directions (Elhage et al., 2022). It works because most features are **sparse**: rarely active at the same time.

### By hand: 3 features in 2 dimensions

Put three unit-length feature directions $120^\circ$ apart:

```math
f_A = (1, 0),\qquad f_B = \left(-\tfrac12, \tfrac{\sqrt3}{2}\right),\qquad f_C = \left(-\tfrac12, -\tfrac{\sqrt3}{2}\right),\qquad f_A\cdot f_B = f_A\cdot f_C = f_B\cdot f_C = -\tfrac12.
```

**Only A active**, $x = f_A$. Read out every feature with a dot product, then a ReLU:

| feature | $x\cdot f$ | after ReLU |
|:-:|:-:|:-:|
| A | 1 | **1** |
| B | −0.5 | **0** |
| C | −0.5 | **0** |

Perfect recovery: the interference is negative, and the ReLU deletes it.

![Superposition](images/07_superposition.png)

**A and B active together**, $x = f_A + f_B = (0.5, 0.866)$:

| feature | $x\cdot f$ | after ReLU | should be |
|:-:|:-:|:-:|:-:|
| A | $1 - 0.5 = 0.5$ | 0.5 | 1 |
| B | $-0.5 + 1 = 0.5$ | 0.5 | 1 |
| C | $-0.5 - 0.5 = -1$ | 0 | 0 |

Now the readings are degraded: superposition costs accuracy **when features co-occur**. Because most concepts are rare (a text is seldom about French cooking *and* Python code *and* tax law at once), the trade is worth it. In high dimensions it gets dramatically better: a 768-D space has room for an astronomically large number of directions that are all nearly perpendicular to each other.

> 📘 **Definition: Polysemantic neuron.** A single neuron that responds to several unrelated features, a side effect of superposition. Its opposite, a **monosemantic** neuron, responds to one interpretable feature.
>
> 📘 **Definition: Sparse autoencoder (SAE).** A tool for un-mixing superposition: a wide one-layer network trained to rewrite activations $x$ as a sparse combination $x\approx\sum_i c_i f_i$ of many learned directions $f_i$, most $c_i = 0$. Anthropic (2024) used SAEs to find millions of interpretable features in a production model, from "Golden Gate Bridge" to "code with a security bug". Turning a feature up made the model talk about it.

**So, "how is memory represented?"** As **directions in vector spaces**: in the residual stream (what the model is thinking about this token right now), in the MLP keys (which patterns trigger recall) and in the MLP values and unembedding (what gets recalled and said). Knowledge is a **geometry**, not a list.

---

## Part C · Working memory: the context window and the KV cache

What does a chatbot remember of your conversation? Exactly the tokens in its **context window**, and nothing else. The weights do not change while you chat.

> 📘 **Definition: In-context memory.** Information available to the model because it's in the current context (system prompt, previous messages, pasted documents, the model's own output so far). It's exact (the model can quote it word for word) but temporary, and limited by the context length.
>
> 📘 **Definition: Stateless model.** A model that keeps no information between calls. Each request to a chat API sends the **entire conversation so far**; the model reads it from scratch (or from a cache) and continues it.

### The KV cache

When generating token $n+1$, attention needs the keys and values of all $n$ earlier tokens in every layer. They don't change (earlier tokens can't see later ones), so they are computed once and **stored**:

![The KV cache](images/07_kv_cache.gif)

> 📘 **Definition: KV cache.** The stored key and value vectors of all previous tokens, for every layer and head. With it, each new token needs only its own $q, k, v$ plus one attention pass over the cache, instead of reprocessing the whole text.

**By hand: how big is GPT-2 small's working memory?** Per token, per layer, we store one key and one value, each of size $d = 768$:

```math
\text{numbers per token} = 2\ (\text{K and V}) \times 12\ (\text{layers}) \times 768 = 18\,432
```

```math
\text{bytes per token (16-bit)} = 18\,432\times2 = 36\,864\ \text{B} = 36\ \text{KiB},\qquad \text{full 1024-token context} = 36\ \text{MiB}.
```

A big model with **grouped-query attention** (several query heads share one K/V head), such as Llama-2-70B (80 layers, 8 KV heads × 128 dims):

```math
2\times80\times(8\times128)\times2\ \text{B} = 327\,680\ \text{B} = 320\ \text{KiB per token}.
```

A 100 000-token conversation would need about 30 GiB of KV cache **on top of** the 140 GB of weights. That's why long context is expensive, and why providers limit and charge for it ([How computers run LLMs](11-how-computers-run-llms.md)).

> 📘 **Definition: Grouped-query attention (GQA).** A variant of multi-head attention in which groups of query heads share a single key/value head, shrinking the KV cache by the group size with little loss in quality. (Multi-query attention is the extreme case: one K/V head for all.)

### Learning without changing weights

Put three examples in the prompt (*"sea otter → loutre de mer, cheese → fromage, peppermint → ___"*) and the model continues the pattern. Nothing was stored in the weights. Attention, especially **induction heads** ([Example 7](09-example-7-from-predictor-to-chatgpt.md)), reads the pattern out of the context. This is **in-context learning**, and it vanishes when the conversation ends.

---

## Part D · External memory: tools around the model

Anything a product "remembers" beyond one conversation is stored **outside** the network and fed back **into the context**:

> 📘 **Definition: Retrieval-augmented generation (RAG).** Before answering, search a document collection (often by comparing embedding vectors: *vector search*), paste the best-matching passages into the context, and let the model answer from them. It adds fresh or private knowledge without retraining, and lets the model quote sources.

- **Chat "memory" features.** ChatGPT and other assistants offer a memory that persists across chats. As the vendors describe it, the system saves short notes about you (or retrieves relevant past conversations) and **inserts them into the context** of later chats. The model's weights are not updated for you.
- **Web search, files, code execution.** The model writes a request, software runs it, and the result is pasted back into the context ([Example 7](09-example-7-from-predictor-to-chatgpt.md)).

---

## Summary: the four memories

| Memory | Where | Form | Size (GPT-2 small) | Written by | Lifetime | Typical failure |
|---|---|---|---|---|---|---|
| **Parametric** | weights (mostly MLPs; also embeddings, attention) | directions + key→value maps | 124 M params ≈ 0.5 GB (fp32) | training only | until retrained | hallucination, outdated facts |
| **Working** | KV cache of the context | one K and one V vector per token per layer | 36 KiB/token, 1 024 tokens max | reading the prompt, generating | one conversation | forgets beyond the window; "lost in the middle" |
| **Activations** | residual stream | sparse features in superposition | 768 numbers per token per layer | each forward pass | one forward pass | interference between features |
| **External** | databases, files, saved notes | plain text / embeddings | unlimited | the application | permanent | retrieval misses, wrong passage |

## Verification table

| Quantity | Hand result | Notebooks |
|---|:-:|:-:|
| neuron activations for "Paris" | (1, 0) | (1, 0) |
| $P(\text{France})$ | 0.881 | 0.8808 |
| superposition read-out, A only (after ReLU) | (1, 0, 0) | (1, 0, 0) |
| superposition read-out, A + B (after ReLU) | (0.5, 0.5, 0) | (0.5, 0.5, 0) |
| GPT-2 KV cache per token | 36 864 B | 36 864 B (measured in notebook 03) |

---

## The formula behind what we just did

```math
\boxed{\;\text{MLP}(x) = \sum_{i=1}^{d_{ff}}\underbrace{\phi(x\cdot k_i + b_i)}_{\text{does memory }i\text{ match?}}\ \underbrace{v_i}_{\text{what it recalls}},\qquad
\text{KV bytes per token} = 2\cdot L\cdot n_{kv}\cdot d_{\text{head}}\cdot\text{bytes}\;}
```

## ⚠️ What we haven't explained yet

All of this assumed the keys, values and feature directions already had **useful** values. Who chose them? Nobody. They were found automatically by minimising the next-token cross-entropy over trillions of tokens, and then reshaped to make the model a helpful assistant. That's [Example 6](08-example-6-training.md).

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 5"*. It reproduces the lookup, edits the fact, and plays with superposition. [Notebook 03](notebooks/03_llm_real_world_gpt2.ipynb) does it for real: it measures GPT-2's KV cache, finds which layers' MLPs matter for *"The Eiffel Tower is located in the city of"*, and watches the answer form layer by layer.

---

[⬅ Example 4](06-example-4-the-transformer-block.md) · [LLM home](README.md) · [Next: Example 6 ➡](08-example-6-training.md)
