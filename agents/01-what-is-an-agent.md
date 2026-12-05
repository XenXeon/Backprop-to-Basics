# 01 · What is an AI agent?

> The [LLM section](../llm/README.md) ended with a model that reads tokens and predicts the next one. That model alone can't check a fact, run a calculation, open your spreadsheet or save a file. Today's frontier systems (Claude, ChatGPT, Gemini) can do all of that and work on a task for hours. **This section explains what was added around the model to make that possible**, one worked example at a time.

[⬅ LLM: a short history](../llm/13-history-and-timeline.md) · [Agents home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)

---

![The agent loop: think, act, observe, repeat](images/01_agent_loop.gif)

## The one-sentence idea

> **An agent is an LLM running in a loop: it reads its context, decides on an action, a program called the *harness* carries the action out with a *tool*, the result is added to the context, and the loop repeats until the task is done.**

> 📘 **Definition: Agent.** A system in which a language model repeatedly chooses actions (tool calls) based on its context, observes their results, and decides when the task is finished. Plain English: an LLM that can *do* things, not just say things, and keeps going until the job is done.

> 📘 **Definition: Harness.** The ordinary program that runs the loop around the model: it builds the context, sends it to the model, parses tool calls out of the model's text, runs the tools, appends the results, enforces permissions, and stops when the model is done. Plain English: the model is the brain; the harness is the body and the rules.

> 📘 **Definition: Tool.** A function the harness can run on the model's behalf, described to the model by a name, a description and a schema for its inputs, for example `read_file(name)`, `run_python(code)` or `web_search(query)`. Plain English: an action the model is allowed to ask for.

## The same model, two ways of using it

![A plain LLM versus an agent](images/01_llm_vs_agent.png)

Ask both systems: *"Which of my three regional reports has the highest revenue? Save a one-line summary to `summary.md`."*

| | Plain LLM (2022) | Agent (today) |
|---|---|---|
| Can it see your files? | No; you must paste them in | Yes: it calls `list_files`, then `read_file` |
| Arithmetic | Predicts digits; often wrong on big numbers | Calls a calculator or runs code |
| Can it save `summary.md`? | No; it can only *print* text | Yes: it calls `write_file` |
| Images, PDFs | Text only | Reads them natively, as tokens ([Example 4](06-example-4-seeing-images-and-pdfs.md)) |
| Charts, documents, images | Can only describe them | Writes code that makes them, or calls a generation model ([Example 5](07-example-5-making-files-and-media.md)) |
| Long tasks | One answer, then stops | Loops for tens to thousands of steps, checking its own work |
| How it knows how to do a specialised job | Whatever is in its weights | Loads **skills**: instruction files and scripts ([Example 6](08-example-6-skills-subagents-and-mcp.md)) |

The neural network inside is the *same kind* of transformer you built in the LLM section. What changed is everything around it.

## What makes today's frontier models so much better?

Five ingredients. Each gets a worked example.

1. **Tool use** ([Example 1](03-example-1-tool-calling.md)). Models are trained to write structured *tool calls* instead of guessing. The harness runs them and returns exact results.
2. **The loop** ([Example 2](04-example-2-the-agent-loop.md)). Calling tools over and over, reading each result before deciding the next step, lets a model do tasks of any length. Models are now trained with reinforcement learning *on whole agentic tasks* (did the tests pass? was the file right?), so they learn to plan, check their work and recover from mistakes.
3. **Context engineering** ([Example 3](05-example-3-context-and-the-context-window.md)). A 1-million-token context window, plus techniques for deciding *what goes into it*: retrieval, memory files, compaction, and skills that load only when needed.
4. **Multimodal input** ([Example 4](06-example-4-seeing-images-and-pdfs.md)). Images and PDF pages are cut into patches that become tokens, so the same transformer can read a chart, a screenshot or a scanned form.
5. **Making things** ([Example 5](07-example-5-making-files-and-media.md)) and **scaling up** ([Example 6](08-example-6-skills-subagents-and-mcp.md)). Code execution produces real files; specialised generators make images and audio; skills, MCP connectors and sub-agents let one agent use hundreds of capabilities without drowning in them.

> 📘 **Definition: Context.** Everything the model reads in one call: the system prompt, tool definitions, skill descriptions, the conversation so far, and every tool result. Plain English: the model's working memory. It knows nothing else except what is stored in its weights.

> 📘 **Definition: Context window.** The maximum number of tokens the model can read in one call. Current Claude models have a 1,000,000-token window. Plain English: the size of the desk the model works on; anything not on the desk is invisible to it.

## What hasn't changed

Every step of an agent is still the model from the [LLM section](../llm/README.md): a transformer that turns the tokens in its context into a probability for the next token. A tool call is just text in an agreed format. The model never runs anything itself: it *asks*, and the harness decides whether to do it. That separation matters for safety ([Example 6](08-example-6-skills-subagents-and-mcp.md)).

## Takeaways

- An **agent** = model + **harness** + **tools** + **context**, in a **loop**.
- The model only ever writes text; the harness turns some of that text into actions.
- Frontier models are better at this because they're *trained on* agentic tasks, have huge context windows, can see images and PDFs, and come with a harness full of tools, skills and safety rules.
- Errors compound over long tasks, so verification and recovery matter as much as raw intelligence.

---

[⬅ LLM: a short history](../llm/13-history-and-timeline.md) · [Agents home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)
