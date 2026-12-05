# 11 · How computers really train and run LLMs

> The worked examples used 2-D vectors and 3 tokens. Real models have billions of parameters, thousands of dimensions and contexts of 100 000+ tokens. This page is about making that physically possible: the two resources that matter (**arithmetic** and **memory traffic**), back-of-the-envelope estimates you can do by hand, and the algorithms (KV caching, FlashAttention, batching, quantisation, mixture of experts, parallelism) that every production system uses.

[⬅ Math cheat-sheet](10-math-cheatsheet.md) · [LLM home](README.md) · [Next: Exercises ➡](12-exercises.md)

---

## 1. The two budgets: FLOPs and bytes

> 📘 **Definition: FLOP.** One floating-point operation (one multiply or one add). A matrix–vector product with a $d\times d$ matrix costs $2d^2$ FLOPs: $d^2$ multiplies and $d^2$ adds.
>
> 📘 **Definition: GPU / accelerator.** A processor with thousands of parallel arithmetic units plus special matrix-multiply units, attached to **high-bandwidth memory** (HBM). A current data-centre GPU (e.g. NVIDIA H100) does roughly $10^{15}$ dense 16-bit FLOPs per second and moves roughly $3\times10^{12}$ bytes per second to and from its 80 GB of memory.
>
> 📘 **Definition: Memory bandwidth.** Bytes per second that can move between memory and the compute units.

**Rule 1 (compute).** A forward pass costs about **2 FLOPs per parameter per token** (each weight is used in one multiply and one add). Training costs about **6** (forward 2 + backward 4):

```math
C_{\text{inference}}\approx 2N\ \text{per token},\qquad C_{\text{train}}\approx 6ND.
```

**Rule 2 (memory traffic).** To generate **one** token, every weight must be read from memory once.

### By hand: why chatbots are limited by memory, not maths

A 7B-parameter model in 16-bit (2 bytes per weight), generating for **one** user on an H100-class GPU:

| | per token | GPU capability | time per token |
|---|---|---|---|
| arithmetic | $2\times7\times10^{9} = 1.4\times10^{10}$ FLOPs | $\sim10^{15}$ FLOP/s | $\sim0.014$ ms |
| memory traffic | $7\times10^9\times2 = 1.4\times10^{10}$ bytes | $\sim3.3\times10^{12}$ B/s | $\sim4.2$ ms |

Reading the weights takes about **300× longer** than the maths. One user gets at most ~240 tokens/s, and the arithmetic units sit idle more than 99% of the time.

> 📘 **Definition: Arithmetic intensity.** FLOPs performed per byte loaded. Here it's $1.4\times10^{10}/1.4\times10^{10} = 1$ FLOP/byte, but the GPU needs about $10^{15}/3.3\times10^{12}\approx300$ FLOPs/byte to keep busy. Below that ratio an operation is **memory-bound**.

**The fix: batching.** Process 300 users' next tokens together. The weights are read once and used 300 times, so throughput rises ~300× at almost the same speed per user. This is why serving LLMs is cheap per user only at scale.

> 📘 **Definition: Batching / continuous batching.** Running many sequences through the model in the same forward pass. *Continuous* batching inserts new requests and removes finished ones at every step, so the batch always stays full.

**Prefill is different.** Reading a 2 000-token prompt processes 2 000 tokens per weight read, so prefill is compute-bound and fast per token. That's why input tokens are usually priced lower than output tokens.

## 2. The memory budget

![Memory budget](images/11_memory_budget.png)

| What | Formula | 7B model, 16-bit | 70B model, 16-bit |
|---|---|---|---|
| weights | $N\times b$ | 14 GB | 140 GB (≥ 2 GPUs) |
| weights, 4-bit quantised | $N\times0.5$ | 3.5 GB (a laptop) | 35 GB (one GPU) |
| KV cache per token | $2Ln_{kv}d_{\text{head}}b$ | 0.5 MB (32 layers, no GQA) | 0.31 MB (80 layers, GQA 8) |
| KV cache, 32k-token chat | × 32 768 | 16 GB | 10 GB |
| training state (Adam, mixed precision) | $\approx16N$ bytes | 112 GB | 1.1 TB |

> 📘 **Definition: Floating-point precision.** fp32 = 4 bytes, bf16/fp16 = 2 bytes, fp8 = 1 byte per number. Modern training uses bf16 for most maths and fp32 for the optimiser's master copy ("mixed precision").
>
> 📘 **Definition: Quantisation.** Storing weights in fewer bits (8, 4, sometimes fewer), each block of weights sharing a scale factor: $w\approx s\cdot q$, $q$ a small integer. A 4-bit model needs ¼ of the memory and decodes up to ~4× faster (memory-bound!), usually with a small quality loss.

**Where the 16 bytes per parameter in training come from:** bf16 weights (2) + bf16 gradients (2) + fp32 master weights (4) + Adam's first moment (4) + second moment (4) = 16. Activations for back-propagation come on top.

## 3. The algorithms that make it work

### KV cache ([Example 5](07-example-5-where-memory-lives.md#part-c--working-memory-the-context-window-and-the-kv-cache))

Without it, generating token $n$ re-processes all $n-1$ earlier tokens, so a 1 000-token answer costs $\sim\tfrac12\cdot1000^2$ token-passes. With it, each step processes one new token, and attention reads the cache. **Grouped-query attention** and **multi-latent attention** (DeepSeek) shrink the cache further.

### FlashAttention

> 📘 **Definition: FlashAttention.** An exact attention algorithm (Dao et al., 2022) that splits $Q, K, V$ into tiles small enough for the GPU's fast on-chip memory, and computes the softmax incrementally (an "online softmax"), so the $n\times n$ score matrix is never written to slow memory.

It computes **exactly the same numbers** as the formula, but memory use drops from $O(n^2)$ to $O(n)$ and attention runs several times faster. Long context windows depend on it.

**The online-softmax trick, by hand.** Softmax needs the sum of $e^{s_j}$ over all keys, but the keys arrive in tiles. Keep a running max $m$ and a running sum $\ell$; when a new tile raises the max from $m$ to $m'$, rescale the old sum by $e^{m-m'}$. Scores (0, 2) then (1): after tile 1, $m = 2$, $\ell = e^{-2}+e^{0} = 1.135$. Tile 2 doesn't raise the max, so $\ell = 1.135 + e^{1-2} = 1.503$. Same as computing $\sum e^{s_j - 2}$ all at once: $0.135 + 1 + 0.368 = 1.503$ ✓.

### Speculative decoding

> 📘 **Definition: Speculative decoding.** A small *draft* model proposes $k$ tokens; the big model scores all $k$ in **one** parallel pass (which costs about the same as one decode step, since decode is memory-bound) and accepts the longest prefix consistent with its own distribution, using a rejection-sampling rule that leaves the output distribution exactly unchanged.

If 3 of 4 drafted tokens are accepted on average, you get ~3–4 tokens per big-model weight read instead of 1.

### Mixture of experts (MoE)

> 📘 **Definition: Mixture of experts.** Replace each MLP by $E$ expert MLPs and a small **router** that sends each token to its top-$k$ experts (e.g. 2 of 8). Total parameters grow with $E$; compute per token grows only with $k$.

Mixtral 8×7B (published) has about 47 B parameters in total but uses about 13 B per token. Several frontier models are publicly known, or widely reported, to be MoEs. **Memory** still has to hold all experts.

### Parallelism (training and serving huge models)

> 📘 **Definition: Data, tensor and pipeline parallelism.** **Data:** every GPU holds the model and processes a different batch; gradients are averaged (with *sharding* such as ZeRO/FSDP, the weights and optimiser state are split across GPUs too). **Tensor:** each big matrix multiply is split across GPUs. **Pipeline:** different layers live on different GPUs and micro-batches flow through them like an assembly line.

**By hand: how long does pre-training take?** A 7B model on 2 trillion tokens: $C = 6\times7\times10^{9}\times2\times10^{12} = 8.4\times10^{22}$ FLOPs. On 1 000 GPUs at $10^{15}$ FLOP/s, achieving a realistic 40% utilisation:

```math
t = \frac{8.4\times10^{22}}{1000\times0.4\times10^{15}} = 2.1\times10^{5}\ \text{s}\approx 2.4\ \text{days}.
```

The same calculation for a model 10× larger trained on 10× more data takes 100× longer, which is why frontier training runs take months on tens of thousands of GPUs.

### Cheap fine-tuning: LoRA

> 📘 **Definition: LoRA (low-rank adaptation).** Freeze the pre-trained weights $W\in\mathbb R^{d\times d}$ and train only a low-rank update: $W' = W + BA$ with $B\in\mathbb R^{d\times r}$, $A\in\mathbb R^{r\times d}$ (Hu et al., 2021). With $d = 4096$ and $r = 16$ that's $2\cdot4096\cdot16 = 131\,072$ trainable numbers instead of $16.8$ million per matrix (0.8%). **QLoRA** does this on top of a 4-bit quantised base model.

## 4. Complexity summary

| Operation | Time | Memory | Bound by |
|---|---|---|---|
| prefill $n$ prompt tokens | $O(nN + n^2dL)$ | KV cache $O(nLd)$ | compute |
| decode one token (with KV cache) | $O(N + ndL)$ | read all weights + cache | memory bandwidth |
| attention, naive | $O(n^2d)$ | $O(n^2)$ scores | memory |
| attention, FlashAttention | $O(n^2d)$ (faster in practice) | $O(n)$ extra | compute |
| training step on $B$ tokens | $\approx 6NB$ FLOPs | $\approx16N$ bytes + activations | compute |
| full pre-training | $6ND$ FLOPs | spread over many GPUs | compute + communication |

---

## The practitioner's checklist

1. **Pick the smallest model that does the job.** Cost and latency scale with $N$. Try a small model, measure, and only move up if needed.

   > 📘 **Definition: Distillation.** Training a small *student* model to imitate the outputs (often the full probability distributions) of a large *teacher* model, transferring much of its ability at a fraction of the size.
2. **Prompt before you train.** A clear system prompt, a few examples (in-context learning) and asking for step-by-step reasoning solve most problems with no training at all.
3. **Need private or fresh knowledge? Use RAG, not fine-tuning.** Fine-tuning teaches style and format well, but it's an unreliable way to add facts. Retrieval gives up-to-date sources you can cite ([Example 5](07-example-5-where-memory-lives.md#part-d--external-memory-tools-around-the-model)).
4. **Need a specific style, format or task? Use LoRA/QLoRA fine-tuning** on a few hundred to a few thousand good examples.
5. **Decoding settings:** temperature 0–0.3 for extraction, code and maths; 0.7–1.0 with top-p 0.9–0.95 for creative writing ([Example 7](09-example-7-from-predictor-to-chatgpt.md#part-b--choosing-the-next-token-decoding-by-hand)).
6. **Running locally?** A 4-bit 7–8B model runs on a recent laptop; 70B needs ~40 GB of (GPU) memory.
7. **Evaluate on your own data.** Public benchmark scores don't predict performance on your task, and they may have leaked into training data. Build a small test set with known answers before you change anything.

   > 📘 **Definition: Benchmark contamination.** When test questions (or close variants) appear in a model's training data, inflating its benchmark scores.
8. **Never trust unverified output** for facts, code or numbers that matter. Check citations, run the code, recompute the maths ([Example 7, part F](09-example-7-from-predictor-to-chatgpt.md#part-f--honest-limits-where-next-token-reasoning-breaks)).

### Which tool should I use?

```mermaid
flowchart TD
  A{"What do you want to do?"} -->|"understand the internals"| B["NumPy from scratch (notebook 01)<br/>then nanoGPT / PyTorch (notebook 02)"]
  A -->|"inspect a real pretrained model"| C["Hugging Face transformers<br/>(notebook 03), TransformerLens"]
  A -->|"run a model on my laptop"| D["llama.cpp / Ollama<br/>with a 4-bit GGUF model"]
  A -->|"serve many users"| E["vLLM, SGLang, TensorRT-LLM<br/>(continuous batching, paged KV cache)"]
  A -->|"adapt a model to my task"| F["prompting → RAG → LoRA / QLoRA<br/>(Hugging Face PEFT, TRL)"]
  A -->|"use a frontier model"| G["a provider's API (OpenAI, Anthropic, Google, …)"]
```

| Library | Use it for | Notes |
|---|---|---|
| PyTorch | building and training models | what notebook 02 uses |
| Hugging Face `transformers` | loading thousands of pretrained models, tokenizers, chat templates | what notebook 03 uses |
| TransformerLens | interpretability: hooks into every activation | great for studying circuits |
| `peft`, `trl` | LoRA/QLoRA, SFT, DPO, GRPO | the standard fine-tuning stack |
| vLLM / SGLang | high-throughput serving | PagedAttention, continuous batching |
| llama.cpp / Ollama | local CPU/GPU inference | quantised GGUF files |

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/03_llm_real_world_gpt2.ipynb). It times generation with and without the KV cache, measures the cache's size, and compares greedy, temperature and nucleus sampling on GPT-2. Notebook 01 checks the online-softmax calculation.

---

[⬅ Math cheat-sheet](10-math-cheatsheet.md) · [LLM home](README.md) · [Next: Exercises ➡](12-exercises.md)
