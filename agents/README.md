# Agentic AI (LLMs continued): from chatbot to agent

> The [LLM section](../llm/README.md) explained the model. This section explains **everything built around it** that lets today's frontier systems such as Claude work on real tasks: call tools, loop until a job is done, manage a million-token context, read images and PDFs, make files and media, load skills, plug into apps through MCP, delegate to sub-agents, and stay safe while doing it. Same style as before: **pictures first, small examples solved by hand, then formulas, then code with real models.**

![The agent loop](images/01_agent_loop.gif)

## 🗺️ Learning path

| # | Lesson | What you'll learn | New ideas |
|:-:|---|---|---|
| 1 | [What is an agent?](01-what-is-an-agent.md) | What changed between a 2022 chatbot and today's frontier agents | agent, harness, tool, context, context window |
| 2 | [Vocabulary](02-vocabulary.md) | Every term, formally and in plain English (a reference page) | 67 terms |
| 3 | [Example 1: tool calling](03-example-1-tool-calling.md) | How a text-only model ends up running a calculator | **tool definition**, **tool call**, JSON Schema, **constrained decoding** |
| 4 | [Example 2: the agent loop](04-example-2-the-agent-loop.md) | A complete multi-step task, token by token; why errors compound | **ReAct loop**, parallel calls, **prompt caching**, verification |
| 5 | [Example 3: context and memory](05-example-3-context-and-the-context-window.md) | What fills a 1M-token window and how agents choose what goes in | **context engineering**, progressive disclosure, **RAG**, memory files, **compaction** |
| 6 | [Example 4: images and PDFs](06-example-4-seeing-images-and-pdfs.md) | Turning pixels into tokens by hand; what an image or PDF page costs | **patches**, ViT, **vision-language model**, OCR, computer use |
| 7 | [Example 5: making files and media](07-example-5-making-files-and-media.md) | How a text model delivers spreadsheets, charts, images and audio | **code execution**, sandbox, **diffusion**, guidance, audio tokens |
| 8 | [Example 6: skills, MCP, sub-agents, safety](08-example-6-skills-subagents-and-mcp.md) | Scaling one agent to hundreds of capabilities, safely | **skills**, **MCP**, **sub-agents**, prompt injection, permissions, hooks |
| 9 | [Math cheat-sheet](09-math-cheatsheet.md) | All formulas on one page | |
| 10 | [How computers run agents](10-how-computers-run-agents.md) | Latency, cost, sandboxes, benchmarks, what to build with | pass@k, cost per task |
| 11 | [Exercises](11-exercises.md) | 12 problems with full solutions | |

## 💻 Notebooks (run them in your browser)

| Notebook | What it does | Run |
|---|---|---|
| [01 · Agents from scratch](notebooks/01_agents_from_scratch.ipynb) | Re-computes **every hand example** and builds the pieces in plain Python: a tool-call parser and schema checker, constrained decoding, an agent loop with token accounting, a reliability simulation, retrieval, a skill loader, an MCP-style server and client, image patches, and diffusion on a tiny image. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/01_agents_from_scratch.ipynb) |
| [02 · Do tools help? 🧮](notebooks/02_agents_easy_dataset.ipynb) | A real open model (Qwen2.5-1.5B-Instruct) answers 20 arithmetic word problems twice, once on its own and once with a calculator tool in an agent loop. Measures the accuracy gap and shows every transcript. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/02_agents_easy_dataset.ipynb) |
| [03 · Real world: a multimodal file agent 🔬](notebooks/03_agents_real_world.ipynb) | A small vision-language model reads photos, a chart and a PDF page; then real agents work on a folder of reports, PDFs and images, write a chart and a Markdown report, and get checked. Compares a 1.5B and a 3B model, and includes an optional section that runs the same agent on Claude through the API. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/03_agents_real_world.ipynb) |

The notebooks are saved **with their outputs**, so you can read them here on GitHub. Notebooks 02 and 03 download small open models from Hugging Face and run on a CPU in a few minutes each (faster on Colab's free GPU). The Claude section of notebook 03 runs only if you provide an API key.

## 🧩 How the examples build on each other

```mermaid
flowchart TD
  L["LLM section<br/><i>a model that predicts the next token</i>"] -->|"can't compute exactly<br/>or touch anything"| E1["Example 1<br/>tool calling<br/><i>the model asks, the harness acts</i>"]
  E1 -->|"one call isn't a task"| E2["Example 2<br/>the agent loop<br/><i>think, act, observe, repeat</i>"]
  E2 -->|"context grows every step"| E3["Example 3<br/>context and memory<br/><i>what goes on the desk</i>"]
  E3 -->|"information in pictures and PDFs"| E4["Example 4<br/>seeing<br/><i>patches become tokens</i>"]
  E4 -->|"how do you output a file or picture?"| E5["Example 5<br/>making things<br/><i>code execution, diffusion</i>"]
  E5 -->|"hundreds of tools and skills,<br/>and real-world risk"| E6["Example 6<br/>skills, MCP, sub-agents, safety"]
  E6 --> H["How computers run agents<br/><i>latency, cost, sandboxes, evals</i>"]
  H --> N["Notebooks 02-03<br/><i>real open models as agents</i>"]
```

## ✅ Prerequisites

- The [LLM section](../llm/README.md), or at least its first page: tokens, embeddings, attention and the KV cache are used throughout.
- High-school algebra. Every calculation is shown.
- For the notebooks: basic Python. No installation is needed on Colab.

## 📚 Going further

- S. Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022).
- T. Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* (2023).
- Anthropic, *Building effective agents* (2024) and *Effective context engineering for AI agents* (2025), engineering blog posts.
- Anthropic, *Agent Skills* documentation and the *Model Context Protocol* specification (modelcontextprotocol.io).
- A. Dosovitskiy et al., *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale* (2020, ViT), and H. Liu et al., *Visual Instruction Tuning* (2023, LLaVA).
- J. Ho et al., *Denoising Diffusion Probabilistic Models* (2020), and J. Ho and T. Salimans, *Classifier-Free Diffusion Guidance* (2022).
- N. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023).
- C. Jimenez et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* (2023).
- K. Greshake et al., *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection* (2023).

---

[⬅ Back to all topics](../README.md)
