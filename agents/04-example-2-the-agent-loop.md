# 04 · Example 2: the agent loop, step by step

> **Goal:** follow a small agent through a complete multi-step task, count exactly how its context grows, see why long tasks get expensive, and see why a 95%-reliable step is not good enough for a 20-step task.

[⬅ Example 1: tool calling](03-example-1-tool-calling.md) · [Agents home](README.md) · [Next: Example 3, context ➡](05-example-3-context-and-the-context-window.md)

---

![Context per call, and how errors compound](images/04_context_and_reliability.png)

## The task and the tools

> *"Which of the three regional reports has the highest revenue? Save a one-line summary to `summary.md`."*

| Tool | Input | Returns |
|---|---|---|
| `list_files()` | nothing | the names of the files in the workspace |
| `read_file(name)` | a file name | the file's text |
| `write_file(name, content)` | a name and the text | a confirmation |

The workspace holds `north.txt` (revenue 120), `south.txt` (95) and `east.txt` (143), in thousands of dollars.

## Step 1: the loop

The harness runs this loop. It's the core of every agent, from a 20-line script to Claude Code:

```python
context = [system_prompt, tool_definitions, user_task]
while True:
    reply = model(context)                 # one call: read everything, write text
    context.append(reply)
    calls = parse_tool_calls(reply)
    if not calls:                          # no tool call means "I'm done"
        break
    for call in calls:
        context.append(run_tool(call))     # results go back into the context
```

> 📘 **Definition: Agent loop (ReAct loop).** Repeat: the model *reasons* about the context and either *acts* (writes tool calls, whose results are appended) or stops with a final answer. The name ReAct comes from "reason + act" (Yao et al., 2022). Plain English: think, do, look, repeat.

> 📘 **Definition: Stop condition.** How the loop ends: normally, when the model replies without any tool call. Harnesses also stop on a maximum number of steps, a token or cost budget, or a user interrupt. Plain English: the agent decides it's finished, or a safety limit is reached.

## Step 2: trace the four model calls

Suppose the system prompt plus tool definitions take 1,000 tokens and the task takes 50. For each call, the table shows the tokens the model reads (the whole context), what it writes, and the result appended.

| Call | Model reads | Model writes | Tokens written | Result appended |
|:-:|--:|---|--:|--:|
| 1 | 1,000 + 50 = **1,050** | `list_files()` | 50 | file list: 100 |
| 2 | 1,050 + 50 + 100 = **1,200** | `read_file` × 3, **in parallel** | 150 | 3 × 400 = 1,200 |
| 3 | 1,200 + 150 + 1,200 = **2,550** | `write_file("summary.md", "East had the highest revenue: 143K …")` | 300 | confirmation: 50 |
| 4 | 2,550 + 300 + 50 = **2,900** | *"East has the highest revenue (143K); summary saved."* | 100 | (none: done) |

Each row's input is the previous input + what the model wrote + the result. In total:

```math
\text{input tokens} = 1050 + 1200 + 2550 + 2900 = 7{,}700, \qquad \text{output tokens} = 50+150+300+100 = 600
```

> 📘 **Definition: Parallel tool calls.** Several independent tool calls written in one model turn and run together; all their results come back before the next call. Plain English: asking for three files at once instead of one at a time. Here it saved two whole model calls, each of which would have re-read the context.

**Key observation:** the model is **stateless**. Every call re-reads the *entire* context from the start, so input tokens grow roughly like the *square* of the number of steps. A 100-step coding task can re-read millions of tokens.

> 📘 **Definition: Stateless model.** The model keeps nothing between calls; everything it "remembers" must be in the context it's given, or stored in its weights. Plain English: it has no memory of the previous call except what's written on the desk in front of it.

## Step 3: prompt caching makes re-reading cheap

Calls 2, 3 and 4 each start with exactly the context of the call before. A provider can keep the attention keys and values ([KV cache](../llm/07-example-5-where-memory-lives.md)) of that shared beginning, and skip recomputing them.

> 📘 **Definition: Prompt caching.** Storing the processed form (KV cache) of a prompt's beginning so that a later request starting with the *exact same* tokens can reuse it. Cached tokens are billed at a fraction of the normal input price. Plain English: don't re-read the pages you read a minute ago.

The cached part of each call is the previous call's whole input:

```math
\text{cached} = 1050 + 1200 + 2550 = 4{,}800, \qquad \text{fresh} = 7700 - 4800 = 2{,}900
```

If cached tokens cost 10% of fresh ones, the input cost is like reading $2900 + 0.1 \times 4800 = 3{,}380$ tokens instead of 7,700, a 56% saving. (Exact prices vary by provider and model; writing to the cache can cost a little extra. See [lesson 10](10-how-computers-run-agents.md).) This is why harnesses never edit the start of the context: one changed byte early on invalidates everything after it.

## Step 4: why a 95% step isn't good enough

Suppose each step is right with probability $p$, independently, and one wrong step ruins the task. For $n$ steps,

```math
P(\text{task succeeds}) = p^{\,n}, \qquad 0.95^{20} \approx 0.358
```

A model that's right 95% of the time per step finishes a 20-step task only about a third of the time. Two fixes:

1. **Better steps.** At $p = 0.99$: $0.99^{20} \approx 0.818$. This is a big reason training now uses reinforcement learning on whole multi-step tasks.
2. **Check and retry.** If the agent *verifies* each step (runs the tests, re-reads the file it wrote, checks a calculation) and redoes failures once, a step fails only if both attempts fail:

```math
p_{\text{step}} = 1-(1-0.95)^2 = 0.9975, \qquad 0.9975^{20} \approx 0.951
```

From 36% to 95%, with the same model. This is why good agents run tests, read back what they wrote, and why harness tools return *clear* error messages.

> 📘 **Definition: Verification.** Any check the agent runs on its own work: tests, linters, re-reading output, comparing with the task. Plain English: proofreading, but automatic and done at every step.

## Step 5: what a real small model did

[Notebook 03](notebooks/03_agents_real_world.ipynb) runs this exact task with two open models on a CPU.

- **Qwen2.5-3B-Instruct** listed the files, read `east.txt` and `north.txt` (one per step), wrote `summary.md` and stopped: five model calls, with its context growing 347 → 445 → 573 → 667 → 792 tokens. It never opened `south.txt`; the answer (East, 143 thousand) happened to be right anyway, but only by luck.
- **Qwen2.5-1.5B-Instruct** listed the files and then, **without reading a single one**, replied *"East and South have the highest revenue."* It never called `write_file`, so no summary existed.

The second failure is typical: a model can *say* it did something it didn't do. A good harness doesn't take the model's word for it; it checks the world (does `summary.md` exist?) and frontier models are trained specifically to verify their claims.

## Verification

| Quantity | By hand | Notebook 01 |
|---|---|---|
| inputs per call | 1,050 · 1,200 · 2,550 · 2,900 | ✓ (simulated loop) |
| total input / output | 7,700 / 600 | ✓ |
| cached / fresh / effective | 4,800 / 2,900 / 3,380 | ✓ |
| $0.95^{20}$, $0.99^{20}$, $0.9975^{20}$ | 0.358, 0.818, 0.951 | ✓ (and a Monte Carlo simulation) |

## The formula behind it

If call $k$ reads $C_k$ tokens, writes $o_k$ and gets back a result of $r_k$ tokens,

```math
C_{k+1} = C_k + o_k + r_k, \qquad \text{total input} = \sum_{k} C_k
```

Reliability of $n$ independent steps, each tried up to $a$ times with success $p$: $\left(1-(1-p)^a\right)^n$.

## Why this won't always work

- Context grows every step, and a long task would overflow even a 1M window. What goes in, and what gets dropped? [Example 3](05-example-3-context-and-the-context-window.md).
- Steps aren't really independent: one bad early decision (misreading the task) poisons every later step. Planning and asking clarifying questions help.
- The loop can only use what the tools can see. For images and PDFs the model needs a way to *read* pixels: [Example 4](06-example-4-seeing-images-and-pdfs.md).

**Try it yourself:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/01_agents_from_scratch.ipynb) runs this loop with a scripted stand-in for the model; [notebook 03](notebooks/03_agents_real_world.ipynb) runs it with real models.

---

[⬅ Example 1: tool calling](03-example-1-tool-calling.md) · [Agents home](README.md) · [Next: Example 3, context ➡](05-example-3-context-and-the-context-window.md)
