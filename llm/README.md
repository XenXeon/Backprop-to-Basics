# Large Language Models (LLMs) and Transformers: from zero to ChatGPT

> Learn how ChatGPT-style models work the way you'd learn it from a patient tutor: **pictures first, then small examples solved by hand, then the formulas, then code on real models.** Every new idea is introduced because the previous example *needed* it. By the end you'll know what every layer of a transformer does, where an LLM's memory is stored and how it's represented, how it's trained, and what is really happening when it "reasons".

![An LLM writes one token at a time](images/01_next_token_loop.gif)

## 🗺️ Learning path

Work through these in order. Each page ends with a link to the next one.

| # | Lesson | What you'll learn | New ideas |
|:-:|---|---|---|
| 1 | [What is an LLM?](01-what-is-an-llm.md) | The "predict the next token" idea and the big picture | token, language model, autoregressive, transformer, logit |
| 2 | [Vocabulary](02-vocabulary.md) | The formal definition of every term, each with a plain-English explanation (a reference page) | ~120 terms |
| 3 | [Example 1: a counting language model](03-example-1-counting-language-model.md) | Build a working language model with a pencil | bigram, MLE, sampling, **cross-entropy**, **perplexity** |
| 4 | [Example 2: tokens and embeddings](04-example-2-tokens-and-embeddings.md) | Why words become vectors, and how meaning lives in directions | **BPE**, embedding, dot product, **softmax**, king − man + woman |
| 5 | [Example 3: self-attention](05-example-3-self-attention.md) | One attention head computed completely by hand | **query/key/value**, scaling, **causal mask**, multi-head |
| 6 | [Example 4: the transformer block](06-example-4-the-transformer-block.md) | What each layer does; counting GPT-2's 124 M parameters | positions, RoPE, **MLP**, **residual stream**, LayerNorm |
| 7 | [Example 5: where memory lives](07-example-5-where-memory-lives.md) | Where facts are stored and how knowledge is represented | **MLP key→value memory**, **superposition**, **KV cache**, RAG |
| 8 | [Example 6: training](08-example-6-training.md) | One gradient step by hand; pre-training → SFT → RLHF → RL for reasoning | **backprop**, Adam, scaling laws, **RLHF**, DPO, **GRPO** |
| 9 | [Example 7: from predictor to ChatGPT](09-example-7-from-predictor-to-chatgpt.md) | Sampling, the circuits behind "logic", chain of thought, tools, honest limits | temperature, top-p, **induction heads**, **chain of thought**, agents |
| 10 | [Math cheat-sheet](10-math-cheatsheet.md) | All formulas on one page | |
| 11 | [How computers run LLMs](11-how-computers-run-llms.md) | GPUs, FLOPs vs memory bandwidth, KV cache, FlashAttention, quantisation, MoE, LoRA | batching, speculative decoding, parallelism |
| 12 | [Exercises](12-exercises.md) | 11 problems with full solutions | |
| 13 | [A short history of LLMs](13-history-and-timeline.md) | A timeline from n-grams to today's frontier models, why each step made models better, and GPT-1 vs Claude Opus 5.5 / Fable 5.2 side by side | scaling laws, in-context learning, RLHF, reasoning models |

**Continue with [Agentic AI (LLMs continued)](../agents/README.md):** tools, agents, context windows, images and PDFs, skills and MCP.

## 💻 Notebooks (run them in your browser, nothing to install)

| Notebook | What it does | Run |
|---|---|---|
| [01 · LLM from scratch](notebooks/01_llm_from_scratch.ipynb) | Re-computes **every hand example** in NumPy (bigrams, BPE, attention, LayerNorm, the fact lookup, superposition, gradients, sampling, the induction head), checks them against PyTorch, and builds a **complete GPT forward pass in ~40 lines**. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb) |
| [02 · Train a tiny GPT on Shakespeare 🎭](notebooks/02_llm_easy_dataset.ipynb) | Pre-train a character-level transformer in a few minutes: watch gibberish become English, look at its attention maps and embeddings, and play with a temperature slider. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/02_llm_easy_dataset.ipynb) |
| [03 · Real world: inside GPT-2 🔬](notebooks/03_llm_real_world_gpt2.ipynb) | Open up a real pretrained LLM: count its parameters, measure its perplexity, watch the answer form layer by layer (logit lens), find **induction heads**, locate a **fact** in its MLP layers, measure the **KV cache**, and compare decoding strategies. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/03_llm_real_world_gpt2.ipynb) |

The notebooks are saved **with their outputs**, so you can also just read them here on GitHub. For notebook 02, Colab's free GPU (*Runtime → Change runtime type → T4 GPU*) makes training several times faster, but a CPU works too.

## 🧩 How the examples build on each other

```mermaid
flowchart TD
  E1["Example 1<br/>counting bigrams<br/><i>a complete language model</i>"] -->|"unseen pairs get 0;<br/>no notion of similar words"| E2["Example 2<br/>tokens and embeddings<br/><i>words as vectors</i>"]
  E2 -->|"one word of context;<br/>averaging forgets who did what"| E3["Example 3<br/>self-attention<br/><i>each token chooses what to read</i>"]
  E3 -->|"blind to order;<br/>only mixes, can't compute or store"| E4["Example 4<br/>transformer block<br/><i>positions, MLP, residual, LayerNorm</i>"]
  E4 -->|"where is the knowledge?"| E5["Example 5<br/>memory<br/><i>weights, KV cache, superposition</i>"]
  E5 -->|"who set the weights?"| E6["Example 6<br/>training<br/><i>backprop, SFT, RLHF, RL</i>"]
  E6 -->|"how does a chatbot answer and reason?"| E7["Example 7<br/>ChatGPT<br/><i>sampling, circuits, chain of thought, tools</i>"]
  E7 --> H["How computers run LLMs<br/><i>GPUs, quantisation, MoE</i>"]
  H --> R["Notebooks 02-03<br/><i>train a GPT, dissect GPT-2</i>"]
```

## 📦 What's in this folder

```
llm/
├── 01-what-is-an-llm.md … 13-history-and-timeline.md   ← lessons (read in order)
├── notebooks/                               ← Colab notebooks (saved with outputs)
├── images/                                  ← all figures and GIF animations
└── scripts/
    ├── make_figures.py                      ← regenerates every image from the lesson numbers
    └── build_notebooks.py                   ← regenerates (and optionally executes) the notebooks
```

## ✅ Prerequisites

- High-school algebra: vectors, dot products, multiplying small matrices, $e^x$ and $\ln x$. Every step is shown.
- Derivatives appear only in Example 6, and every step is written out.
- The [SVM folder](../svm/README.md) is **not** required, but its vocabulary of vectors, dot products and loss functions is a gentle warm-up.
- For the notebooks: basic Python. No installation is needed if you use Colab.

## 📚 Going further

- A. Vaswani et al., *Attention Is All You Need* (2017). The transformer.
- A. Radford et al., *Language Models are Unsupervised Multitask Learners* (2019, GPT-2), and T. Brown et al., *Language Models are Few-Shot Learners* (2020, GPT-3).
- L. Ouyang et al., *Training language models to follow instructions with human feedback* (2022, InstructGPT, the recipe behind the original ChatGPT).
- N. Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021), and C. Olsson et al., *In-context Learning and Induction Heads* (2022).
- M. Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories* (2021), and K. Meng et al., *Locating and Editing Factual Associations in GPT* (2022, ROME).
- N. Elhage et al., *Toy Models of Superposition* (2022), and A. Templeton et al., *Scaling Monosemanticity* (2024).
- J. Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022, Chinchilla).
- J. Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022), and DeepSeek-AI, *DeepSeek-R1* (2025).
- A. Karpathy, *nanoGPT* and the video *"Let's build GPT: from scratch, in code, spelled out"*. The best hands-on next step.
- J. Alammar, *The Illustrated Transformer*, and 3Blue1Brown's *Neural Networks* video series (chapters on transformers).

---

[⬅ Back to all topics](../README.md)
