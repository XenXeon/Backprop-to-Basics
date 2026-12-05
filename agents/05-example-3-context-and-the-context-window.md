# 05 · Example 3: context, the context window, and memory

> **Goal:** understand what actually sits in a model's context, why "just use a bigger context window" isn't enough, and the techniques agents use to put the *right* information in front of the model: progressive disclosure, retrieval, memory files and compaction.

[⬅ Example 2: the agent loop](04-example-2-the-agent-loop.md) · [Agents home](README.md) · [Next: Example 4, images and PDFs ➡](06-example-4-seeing-images-and-pdfs.md)

---

![What fills a context window, and how skills save space](images/05_context_budget.png)

## Step 1: what's in the context

In [Example 2](04-example-2-the-agent-loop.md) the context grew to 2,900 tokens. A real coding or research session is far bigger. Here is one long session with a 1,000,000-token window:

| Part | Tokens | Changes during the session? |
|---|--:|---|
| System prompt (who the agent is, rules, style) | 3,000 | no |
| 20 tool definitions × ~300 | 6,000 | no |
| 50 skill descriptions × ~100 ([Example 6](08-example-6-skills-subagents-and-mcp.md)) | 5,000 | no |
| Memory file (project notes, e.g. `CLAUDE.md`) | 2,000 | rarely |
| Conversation, tool calls and tool results | 600,000 | grows every step |
| **Free** | **384,000** | |

> 📘 **Definition: System prompt.** Instructions placed at the very start of the context by whoever built the application (the *operator*), before any user message: the agent's role, rules, tone, and how to use its tools. Plain English: the job description the agent reads before every single step.

> 📘 **Definition: Context engineering.** Deciding what information goes into the model's context, in what form and order, at each step: which tools, which documents, which past results, which instructions. Plain English: the model can only use what's on its desk, so someone has to decide what goes on the desk.

The fixed part (16,000 tokens) is put **first** and kept **identical** every call, so [prompt caching](04-example-2-the-agent-loop.md) can reuse it.

## Step 2: why a bigger window is not enough

**Cost grows with length.** Every call re-reads everything. Attention compares each token with every earlier one, so the attention work for a context of $n$ tokens grows like $n^2$: doubling the context quadruples that part of the work. And the KV cache that must sit in GPU memory grows linearly. For a model with GPT-2's shape ([LLM Example 5](../llm/07-example-5-where-memory-lives.md)), at 36,864 bytes per token:

```math
36{,}864\ \text{B/token} \times 1{,}000{,}000\ \text{tokens} \approx 36.9\ \text{GB}
```

for *one* conversation. A model shaped like Llama-2-70B (327,680 B/token) would need about 328 GB. Real frontier models use tricks such as grouped-query attention to shrink this, but long contexts are never free.

**Quality can drop.** The more irrelevant text sits in the context, the harder it is for attention to find what matters. Researchers have measured models missing facts placed in the middle of long inputs ("lost in the middle"), and engineers call the general effect *context rot*. Modern models are much better at this, but a focused context still beats a cluttered one.

So agents follow one rule: **put in the smallest set of tokens that contains what's needed.** The next steps are four ways to do that.

## Step 3: progressive disclosure (load details only when needed)

An agent might have 50 skills, each a ~5,000-token instruction file. Loading them all:

```math
50 \times 5{,}000 = 250{,}000\ \text{tokens}
```

Instead, keep only each skill's **name and one-line description** (~100 tokens) in the context, and let the model open a skill's full instructions when a task needs it. If a task uses 2 skills:

```math
50 \times 100 + 2 \times 5{,}000 = 5{,}000 + 10{,}000 = 15{,}000\ \text{tokens}
```

That's 17 times less. Anthropic's Agent Skills work exactly in these three levels: metadata (always loaded, ~100 tokens per skill), the `SKILL.md` body (loaded when triggered, under 5,000 tokens), and bundled files and scripts (loaded or run only as needed).

> 📘 **Definition: Progressive disclosure.** Showing the model a short summary of each resource up front and letting it request the full content only when needed. Plain English: a table of contents in the context, with the chapters on the shelf.

## Step 4: retrieval (find the relevant document)

A help-desk agent has thousands of policy documents; it can't read them all. **Retrieval** turns each document, and the question, into an **embedding** vector ([LLM Example 2](../llm/04-example-2-tokens-and-embeddings.md)) and fetches the documents pointing in the most similar direction.

![Retrieval by cosine similarity](images/05_retrieval.png)

Question *"refund policy for damaged items"* has embedding $q = (0.6,\ 0.8)$. Three documents, all unit length:

| Document | Embedding $d$ | $\cos(q,d) = q\cdot d$ |
|---|---|--:|
| A: shipping times | $(1,\ 0)$ | $0.6\cdot1 + 0.8\cdot0 = 0.60$ |
| B: returns overview | $(0,\ 1)$ | $0.6\cdot0 + 0.8\cdot1 = 0.80$ |
| C: damaged-item refunds | $(0.8,\ 0.6)$ | $0.6\cdot0.8 + 0.8\cdot0.6 = 0.96$ |

Document C wins and is pasted into the context. Real embeddings have hundreds of dimensions, and real agents also search by keywords, or just run `grep` over files, but the idea is the same.

> 📘 **Definition: Retrieval-augmented generation (RAG).** Answering with the help of documents fetched at question time (by embedding similarity, keyword search or a search tool) and placed into the context. Plain English: look it up, then answer, instead of answering from memory.

> 📘 **Definition: Cosine similarity.** $\cos(q,d) = \dfrac{q\cdot d}{\lVert q\rVert\,\lVert d\rVert}$: the cosine of the angle between two vectors, from −1 (opposite) to 1 (same direction). For unit vectors it's just the dot product. Plain English: how much two vectors point the same way, ignoring their lengths.

## Step 5: memory that outlives the context

The context is erased when a session ends. To remember things between sessions, agents **write notes to files** and read them back later.

| Kind of memory | Where it lives | Lifetime | Example |
|---|---|---|---|
| Weights | the model's parameters | until retrained | "Paris is the capital of France" ([LLM Example 5](../llm/07-example-5-where-memory-lives.md)) |
| Context (working memory) | the tokens in the current call | one session | the files read so far |
| Memory files | text files the harness loads at the start | across sessions | `CLAUDE.md`: "tests run with `pytest -q`" |
| External stores | databases, search indexes, a memory tool | permanent | past tickets, user preferences |

> 📘 **Definition: Agent memory.** Information saved outside the context (in files or a database) by the agent or the user, and loaded back into the context when relevant. Plain English: the notebook the agent keeps between conversations, because its working memory is wiped each time.

## Step 6: compaction (when the context fills up)

Sooner or later a long task approaches the window limit. The harness then **compacts**: it asks the model to summarise the conversation so far (decisions made, files changed, what's left to do), and replaces the old messages with that summary. Suppose a session hits 800,000 tokens and compaction keeps a 20,000-token summary: the agent continues with 780,000 tokens freed, at the price of forgetting details that didn't make the summary. Simpler harnesses also **clear old tool results** (a file read 50 steps ago can be re-read if needed).

> 📘 **Definition: Compaction.** Replacing older parts of the context with a model-written summary so that a long task can continue within the context window. Plain English: rewriting your messy notes as a one-page summary, then throwing the notes away.

## Verification

| Quantity | By hand | Notebook 01 |
|---|---|---|
| fixed context part | 16,000 | ✓ |
| skills: all vs progressive | 250,000 vs 15,000 | ✓ |
| cosine scores A, B, C | 0.60, 0.80, 0.96 | ✓ |
| KV cache for 1M tokens (GPT-2 shape / 70B shape) | 36.9 GB / 328 GB | ✓ |

## The formula behind it

Retrieval picks $\arg\max_d \cos(q, d)$. Attention work per layer grows like $n^2 d$; KV-cache memory grows like $2\, L\, n_{kv}\, d_{head}\, b \cdot n$ bytes ($L$ layers, $n_{kv}$ key/value heads of width $d_{head}$, $b$ bytes per number).

## Why this won't always work

- Retrieval finds what is *similar*, not necessarily what is *relevant*; a bad search means a confident wrong answer.
- A compaction summary can drop the one detail that mattered.
- None of this helps if the information is in a picture or a scanned PDF that the model cannot read as text. [Example 4](06-example-4-seeing-images-and-pdfs.md) shows how models read pixels.

**Try it yourself:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/01_agents_from_scratch.ipynb)

---

[⬅ Example 2: the agent loop](04-example-2-the-agent-loop.md) · [Agents home](README.md) · [Next: Example 4, images and PDFs ➡](06-example-4-seeing-images-and-pdfs.md)
