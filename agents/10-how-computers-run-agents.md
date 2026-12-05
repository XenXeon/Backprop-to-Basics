# 10 · How computers really run agents

> The worked examples counted tokens on paper. A real agent runs on GPUs in a data centre, calls tools in sandboxes, and costs real money and time. This page covers where the seconds and dollars go, how harnesses are built, how agents are evaluated, and which tools to reach for when you build one.

[⬅ Math cheat-sheet](09-math-cheatsheet.md) · [Agents home](README.md) · [Next: Exercises ➡](11-exercises.md)

---

## 1. The pieces and where they run

| Piece | Runs where | Examples |
|---|---|---|
| Model | GPU/accelerator clusters at the provider, behind an API | Claude Opus 5.5, Claude Fable 5.2 |
| Harness (the loop) | your laptop, a server, or the provider's cloud | Claude Code, the Claude apps, your own script, Managed Agents |
| Tools | in the harness process, in a **sandbox**, or on a remote **MCP server** | file editing, shell, code execution, web search, GitHub |
| Memory | files and databases the harness can read | `CLAUDE.md`, a vector index |

The model call is an HTTP request: the harness sends the whole context (system prompt, tools, messages), and receives the model's reply, including any tool calls. Everything else is ordinary software. (This section of the repository was itself written by Claude Code, an agent harness, running in a cloud container: it ran Python, generated the figures, executed the notebooks and pushed the result with git.)

## 2. Where an agent's time goes

![A timeline of five agent steps](images/10_step_latency.png)

Each step has three parts:

1. **Prefill:** the model reads the context. Thousands of tokens are processed in parallel, so this is fast, and with prompt caching most of it is skipped.
2. **Decode:** the model writes its reply one token at a time. Each token needs a full pass through the model, limited by memory bandwidth ([LLM lesson 11](../llm/11-how-computers-run-llms.md)). At a typical 50 tokens per second, 300 tokens take 6 seconds.
3. **Tool time:** running tests, fetching a web page, executing code.

In the figure (five steps; decoding 300, 500, 200, 600 and 150 tokens at 50 tokens/s), prefill totals 3 s, decoding 35 s and tools 12.5 s: about 50 s. **Writing is the bottleneck**, which is why:

- concise outputs and *parallel* tool calls speed agents up more than shorter prompts do;
- tasks with many independent parts use sub-agents in parallel ([Example 6](08-example-6-skills-subagents-and-mcp.md));
- some providers offer faster (and pricier) decoding modes for latency-sensitive work.

## 3. What it costs

Providers charge per million tokens, with output much more expensive than input, and cached input much cheaper. Anthropic's list price for Claude Opus 5.5 (December 2026) is \$4 per million input tokens, \$20 per million output tokens, and \$0.20 per million cached input tokens read. For the task of [Example 2](04-example-2-the-agent-loop.md) (7,700 input tokens of which 4,800 cacheable, 600 output tokens):

| | Without caching | With caching |
|---|--:|--:|
| fresh input | 7,700 × \$4/M = \$0.0308 | 2,900 × \$4/M = \$0.0116 |
| cached input | — | 4,800 × \$0.20/M = \$0.00096 |
| output | 600 × \$20/M = \$0.0120 | \$0.0120 |
| **total** | **\$0.0428** | **\$0.0246** |

(Writing to the cache costs a little more than normal input; that is ignored here.) A long coding session with millions of cached tokens and tens of thousands of output tokens costs dollars, not cents. Prices change often; check the provider's pricing page.

**The real metric is cost per completed task.** A cheaper model that needs three attempts, or a human to fix its work, isn't cheaper.

## 4. Sandboxes and permissions

Tools that run code or touch files run in isolation:

| Isolation | Strength | Typical use |
|---|---|---|
| A process with restricted permissions | weak | local tools you trust |
| A container (e.g. Docker) | medium | code execution, coding agents in the cloud |
| A virtual machine | strong | untrusted code, computer use |
| Network allow-lists | complements all of the above | only reach the package registry and the APIs the task needs |

The harness also enforces **permission modes** (ask before writing files, never delete outside the project...) and runs **hooks** ([Example 6](08-example-6-skills-subagents-and-mcp.md)). Secrets such as API keys are best injected by the infrastructure at the network edge, so the model never sees them in its context.

## 5. How tools are connected

- **Built-in tools** are functions inside the harness (read, write, edit, shell, search).
- **Server-side tools** run at the model provider (web search, code execution); the result arrives with the model's reply.
- **MCP servers** run as a local process (talking over standard input/output) or as a remote web service (over HTTP), and any MCP-capable harness can use them.

## 6. Measuring agents

Single questions are no longer enough; agent benchmarks score whole tasks:

| Benchmark | The agent must... |
|---|---|
| SWE-bench Verified | fix real GitHub issues so the project's hidden tests pass |
| Terminal-Bench | complete tasks in a Linux terminal |
| OSWorld | operate desktop apps through screenshots (computer use) |
| τ-bench | serve simulated customers while following a company's policy |

Two ways to summarise $k$ attempts at a task each succeeding with probability $p$:

```math
\text{pass@}k = 1-(1-p)^k, \qquad \text{pass}^k = p^k
```

With $p = 0.4$ and $k = 3$: pass@3 $= 1 - 0.6^3 = 0.784$ (useful when a person can pick the best of three), but pass^3 $= 0.4^3 = 0.064$ (all three succeed, which is what you need from an unattended agent). Reliability, not just peak ability, is what separates a demo from a product.

## 7. Complexity at a glance

| Quantity | Grows like | Lever |
|---|---|---|
| input tokens over a task of $n$ steps | $\sim n^2$ (each step re-reads a growing context) | prompt caching, compaction, sub-agents |
| attention work per call | $\sim(\text{context})^2$ | shorter contexts, efficient attention |
| KV-cache memory per conversation | $\sim$ context | grouped-query attention, quantised caches |
| wall-clock time | $\sim$ output tokens + tool time | concise outputs, parallel tools, parallel sub-agents |
| success over $n$ steps | $p^n$ | better models, verification, retries |

## 8. Practitioner's checklist

1. **Start simple.** One model call → a fixed workflow → a full agent, only as the task demands.
2. **Write tools for a model to read**: clear names, descriptions that say *when* to use them, strict input schemas, and error messages that say how to fix the problem.
3. **Make verification easy**: tests, linters, type checkers, a way to view the output.
4. **Keep the start of the context stable** (system prompt, tools) so it caches; put changing content at the end.
5. **Give the least privilege needed**, sandbox code execution, require approval for irreversible actions.
6. **Log every step** (tool calls, results, tokens) so you can see where a run went wrong.
7. **Evaluate on whole tasks**, many times, and track cost per completed task.

## 9. What to use

| You want... | Reach for |
|---|---|
| a model call with your own tools and loop | the Claude API's tool use (a manual loop, or the SDK's tool runner) |
| a ready-made coding/file agent you host | the Claude Agent SDK (the harness behind Claude Code, as a library) |
| a hosted agent with a managed sandbox | Claude Managed Agents |
| to expose your service to any agent | an MCP server (official SDKs in several languages) |
| local experiments with open models | Hugging Face `transformers` (as in notebooks 02–03), or open-source agent frameworks |

---

[⬅ Math cheat-sheet](09-math-cheatsheet.md) · [Agents home](README.md) · [Next: Exercises ➡](11-exercises.md)
