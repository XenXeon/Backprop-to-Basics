# 02 · Agents vocabulary: definitions of every term

> **How to use this page.** Every term gets a **📘 Definition** (the precise statement), an **💬 In plain English** explanation, and where it's **first used**. Skim it once, then come back whenever a word in a lesson is unclear. Terms from the [LLM section](../llm/02-vocabulary.md) are repeated briefly in section A.

[⬅ What is an agent](01-what-is-an-agent.md) · [Agents home](README.md) · [Next: Example 1, tool calling ➡](03-example-1-tool-calling.md)

---

## Index

| Section | Terms |
|---|---|
| [A · Foundations (from the LLM section)](#a--foundations-from-the-llm-section) | [token](#token), [LLM](#large-language-model-llm), [softmax](#logit-and-softmax), [embedding](#embedding), [cosine similarity](#cosine-similarity), [KV cache](#kv-cache), [prefill/decode](#prefill-and-decode) |
| [B · Agents and harnesses](#b--agents-and-harnesses) | [agent](#agent), [agentic AI](#agentic-ai), [harness](#harness), [agent loop](#agent-loop-react-loop), [stop condition](#stop-condition), [workflow](#workflow), [orchestrator](#orchestrator), [sub-agent](#sub-agent), [planning](#planning-and-to-do-list), [long-horizon task](#long-horizon-task), [computer use](#computer-use) |
| [C · Tools](#c--tools) | [tool](#tool), [tool definition](#tool-definition), [JSON Schema](#json-and-json-schema), [tool call](#tool-call-function-call), [tool result](#tool-result), [parallel tool calls](#parallel-tool-calls), [constrained decoding](#constrained-decoding-structured-output), [code execution](#code-execution-tool), [server-side tool](#server-side-tool), [verification](#verification) |
| [D · Context and memory](#d--context-and-memory) | [context](#context), [context window](#context-window), [system prompt](#system-prompt), [operator/user](#operator-and-user), [context engineering](#context-engineering), [stateless](#stateless-model), [prompt caching](#prompt-caching), [progressive disclosure](#progressive-disclosure), [RAG](#retrieval-augmented-generation-rag), [agent memory](#agent-memory), [compaction](#compaction), [context rot](#context-rot-lost-in-the-middle) |
| [E · Seeing: images, PDFs, audio](#e--seeing-images-pdfs-audio) | [multimodal](#multimodal), [patch](#patch), [patch embedding](#patch-embedding), [ViT](#vision-transformer-vit), [VLM](#vision-language-model-vlm), [projector](#projector), [OCR](#ocr), [audio tokens](#audio-codec-tokens) |
| [F · Making things](#f--making-things) | [sandbox](#sandbox), [diffusion model](#diffusion-model), [guidance](#classifier-free-guidance), [codebook](#vector-quantisation-codebook), [TTS/ASR](#text-to-speech-and-speech-recognition) |
| [G · Scaling up: skills, MCP, connectors](#g--scaling-up-skills-mcp-connectors) | [skill](#skill-agent-skill), [MCP](#model-context-protocol-mcp), [JSON-RPC](#json-rpc), [connector](#connector) |
| [H · Safety and control](#h--safety-and-control) | [prompt injection](#prompt-injection), [permission mode](#permission-mode), [hook](#hook), [human in the loop](#human-in-the-loop), [least privilege](#least-privilege), [hallucination](#hallucination) |
| [I · Measuring and running agents](#i--measuring-and-running-agents) | [pass@k](#passk-and-passk), [benchmark](#agent-benchmark), [cost per task](#cost-per-completed-task), [latency](#latency) |

---

## A · Foundations (from the LLM section)

#### Token
📘 **Definition.** The unit of text a language model reads and writes: a whole word, part of a word, a punctuation mark or a special marker, identified by an integer ID. Images and audio can also be turned into tokens.

💬 **In plain English:** the 'letters' of the model's alphabet; roughly ¾ of an English word on average.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Large language model (LLM)
📘 **Definition.** A transformer with billions of parameters trained to predict the next token, $P_\theta(t_k\mid t_{<k})$, then fine-tuned to follow instructions. See the [LLM section](../llm/README.md).

💬 **In plain English:** the text-predicting brain inside every agent.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Logit and softmax
📘 **Definition.** Logits $z_v$ are the model's raw scores for each possible next token; softmax turns them into probabilities, $p_v = e^{z_v}/\sum_u e^{z_u}$.

💬 **In plain English:** scores become percentages that add up to 100%.

**First used in:** [Example 1](03-example-1-tool-calling.md).

#### Embedding
📘 **Definition.** A learned vector representing a token, a patch, a document or a query; similar meanings get vectors pointing in similar directions.

💬 **In plain English:** turning anything into a list of numbers that captures what it means.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Cosine similarity
📘 **Definition.** $\cos(q,d) = \dfrac{q\cdot d}{\lVert q\rVert\,\lVert d\rVert} \in [-1, 1]$; for unit vectors, just the dot product.

💬 **In plain English:** how much two vectors point the same way.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### KV cache
📘 **Definition.** The stored attention keys and values of every past token, in every layer, kept in GPU memory so generation doesn't recompute them; size $2\,L\,n_{kv}\,d_h\,b$ bytes per token.

💬 **In plain English:** the model's scratch notes on everything it has read so far in this call.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

#### Prefill and decode
📘 **Definition.** Prefill processes the whole input in parallel (fast, compute-bound); decode generates output tokens one at a time (slow, limited by memory bandwidth).

💬 **In plain English:** reading is fast; writing is one word at a time.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

## B · Agents and harnesses

#### Agent
📘 **Definition.** A system in which a language model repeatedly chooses actions (tool calls) based on its context, observes their results, and decides when the task is finished.

💬 **In plain English:** an LLM that can *do* things, and keeps going until the job is done.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Agentic AI
📘 **Definition.** AI systems that pursue multi-step goals with some autonomy: planning, using tools, checking results and adapting, rather than answering a single prompt.

💬 **In plain English:** AI that works on a task, not just a question.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Harness
📘 **Definition.** The program around the model that builds the context, calls the model, parses tool calls, runs tools, appends results, enforces permissions and decides when to stop.

💬 **In plain English:** the model is the brain; the harness is the body and the rules.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Agent loop (ReAct loop)
📘 **Definition.** Repeat: the model reasons about the context and either acts (writes tool calls whose results are appended) or stops with a final answer. ReAct = reason + act (Yao et al., 2022).

💬 **In plain English:** think, do, look, repeat.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

#### Stop condition
📘 **Definition.** The rule that ends the loop: normally a reply with no tool call; also a step limit, a token or cost budget, or a user interrupt.

💬 **In plain English:** how the agent knows (or is told) that it's finished.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

#### Workflow
📘 **Definition.** A fixed sequence of model calls and code, where the *program* decides the steps; contrast with an agent, where the *model* decides.

💬 **In plain English:** a recipe the computer follows, with the model doing some of the steps.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

#### Orchestrator
📘 **Definition.** The agent or program that splits a task, hands pieces to sub-agents, and combines their results.

💬 **In plain English:** the project manager.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Sub-agent
📘 **Definition.** A separate agent instance, with its own fresh context and often fewer tools, started by another agent to handle one sub-task and return a result.

💬 **In plain English:** an assistant you delegate to, who reports back with a summary.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Planning and to-do list
📘 **Definition.** Writing an explicit plan (often a checklist the harness tracks) before acting, then updating it as steps complete.

💬 **In plain English:** making a list before you start, and ticking it off.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Long-horizon task
📘 **Definition.** A task needing many steps (tens to thousands) and often hours, during which the agent must keep track of its goal and progress.

💬 **In plain English:** a project, not a question.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Computer use
📘 **Definition.** An agent whose tools are mouse and keyboard actions and whose observations are screenshots.

💬 **In plain English:** the model looks at the screen and clicks, like a person.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

## C · Tools

#### Tool
📘 **Definition.** A function the harness can run for the model, described by a name, a description and an input schema.

💬 **In plain English:** an action the model is allowed to ask for.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Tool definition
📘 **Definition.** The name, natural-language description and JSON Schema of a tool, placed in the context so the model knows the tool exists and how to call it.

💬 **In plain English:** the tool's instruction label, written for the model to read.

**First used in:** [Example 1](03-example-1-tool-calling.md).

#### JSON and JSON Schema
📘 **Definition.** JSON is a text format for nested data (objects, lists, strings, numbers). JSON Schema describes which fields a JSON value must have, and their types.

💬 **In plain English:** a form, and the template the form must fit.

**First used in:** [Example 1](03-example-1-tool-calling.md).

#### Tool call (function call)
📘 **Definition.** Text the model writes, in a format agreed with the harness, that names a tool and gives its arguments.

💬 **In plain English:** the model filling in a request slip.

**First used in:** [Example 1](03-example-1-tool-calling.md).

#### Tool result
📘 **Definition.** The output of a tool (or an error message), appended to the context and linked to the call that produced it.

💬 **In plain English:** the reply slip.

**First used in:** [Example 1](03-example-1-tool-calling.md).

#### Parallel tool calls
📘 **Definition.** Several independent tool calls written in one model turn and run together, with all results returned before the next model call.

💬 **In plain English:** asking for three files at once instead of one at a time.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

#### Constrained decoding (structured output)
📘 **Definition.** Generating with a mask that allows only tokens consistent with a grammar or schema: $p'_v = m_v e^{z_v}/\sum_u m_u e^{z_u}$.

💬 **In plain English:** the model can only write text that fits the form.

**First used in:** [Example 1](03-example-1-tool-calling.md).

#### Code execution tool
📘 **Definition.** A tool that runs code the model wrote and returns its output and any files it created.

💬 **In plain English:** the model gets a computer to try things on.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

#### Server-side tool
📘 **Definition.** A tool run by the model provider (e.g. web search, code execution) rather than by your harness; its results come back inside the model's reply.

💬 **In plain English:** a tool the provider runs for you.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

#### Verification
📘 **Definition.** Any check an agent runs on its own work: tests, linters, re-reading output, viewing a generated image.

💬 **In plain English:** automatic proofreading at every step.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

## D · Context and memory

#### Context
📘 **Definition.** Everything the model reads in one call: system prompt, tool definitions, skill descriptions, conversation and tool results.

💬 **In plain English:** the model's working memory, its desk.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### Context window
📘 **Definition.** The maximum number of tokens the model can read in one call (1,000,000 for current Claude models).

💬 **In plain English:** the size of the desk.

**First used in:** [What is an agent](01-what-is-an-agent.md).

#### System prompt
📘 **Definition.** Instructions placed at the very start of the context by the application's operator: role, rules, tone, how to use tools.

💬 **In plain English:** the job description the agent reads before every step.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Operator and user
📘 **Definition.** The operator builds and configures the application (system prompt, tools); the user talks to it. Their instructions can carry different authority.

💬 **In plain English:** the company that set up the assistant, and the person using it.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Context engineering
📘 **Definition.** Deciding what information goes into the context, in what form and order, at each step.

💬 **In plain English:** deciding what goes on the desk.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Stateless model
📘 **Definition.** A model that keeps nothing between calls; everything it remembers must be in its context or its weights.

💬 **In plain English:** no memory of the last call except what's written in front of it.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

#### Prompt caching
📘 **Definition.** Storing the processed form (KV cache) of a prompt's beginning so later requests that start with the exact same tokens reuse it, at a reduced price.

💬 **In plain English:** don't re-read the pages you just read.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

#### Progressive disclosure
📘 **Definition.** Showing only a short summary of each resource up front and loading the full content when needed.

💬 **In plain English:** a table of contents on the desk, the chapters on the shelf.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Retrieval-augmented generation (RAG)
📘 **Definition.** Answering with documents fetched at question time (by embedding similarity, keyword search or a search tool) and placed into the context.

💬 **In plain English:** look it up, then answer.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Agent memory
📘 **Definition.** Information saved outside the context (files, databases, a memory tool) and loaded back when relevant, e.g. a `CLAUDE.md` project file.

💬 **In plain English:** the notebook the agent keeps between conversations.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Compaction
📘 **Definition.** Replacing older parts of the context with a model-written summary so a long task can continue within the window.

💬 **In plain English:** rewriting messy notes as a one-page summary.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

#### Context rot (lost in the middle)
📘 **Definition.** The drop in a model's ability to find or use information as the context gets longer and more cluttered, especially in the middle.

💬 **In plain English:** the more junk on the desk, the harder it is to find the one page you need.

**First used in:** [Example 3](05-example-3-context-and-the-context-window.md).

## E · Seeing: images, PDFs, audio

#### Multimodal
📘 **Definition.** Able to take in or produce more than one kind of data: text, images, audio, video.

💬 **In plain English:** not just words.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### Patch
📘 **Definition.** A small square of pixels (e.g. 16×16 or 28×28) cut from an image; the image becomes a grid of patches.

💬 **In plain English:** an image's version of a word.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### Patch embedding
📘 **Definition.** $e_i = W\,\text{vec}(P_i) + b + p_i$: a linear projection of the flattened patch plus a position embedding.

💬 **In plain English:** turning a little square of pixels into a vector.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### Vision transformer (ViT)
📘 **Definition.** A transformer whose input tokens are image patches (Dosovitskiy et al., 2020).

💬 **In plain English:** a transformer that reads pictures.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### Vision-language model (VLM)
📘 **Definition.** A language model whose input can include image tokens produced by a vision encoder and a projector.

💬 **In plain English:** an LLM with eyes.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### Projector
📘 **Definition.** A small network (often an MLP) mapping vision-encoder outputs to the language model's embedding width.

💬 **In plain English:** an adapter between the eyes and the brain.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### OCR
📘 **Definition.** Optical character recognition: turning pictures of text into characters.

💬 **In plain English:** reading text out of a picture.

**First used in:** [Example 4](06-example-4-seeing-images-and-pdfs.md).

#### Audio codec tokens
📘 **Definition.** A compressed sequence of discrete codes, a few dozen per second, from which audio can be reconstructed.

💬 **In plain English:** turning sound into a short sequence of 'words'.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

## F · Making things

#### Sandbox
📘 **Definition.** An isolated environment (container or virtual machine) where code runs without access to anything it shouldn't touch.

💬 **In plain English:** a locked room for running untrusted code.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

#### Diffusion model
📘 **Definition.** A network trained to predict the noise added to data, $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$; generation starts from noise and removes it step by step.

💬 **In plain English:** learn to clean noisy pictures, then 'clean' pure static into a new picture.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

#### Classifier-free guidance
📘 **Definition.** $\hat\varepsilon = \hat\varepsilon_u + w(\hat\varepsilon_c - \hat\varepsilon_u)$ with $w > 1$, steering generation towards the prompt.

💬 **In plain English:** whatever the prompt changes, change it more.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

#### Vector quantisation (codebook)
📘 **Definition.** Replacing a vector by the index of its nearest entry in a learned list (the codebook), $\arg\min_j \lVert x - c_j\rVert^2$, so images or audio become discrete tokens.

💬 **In plain English:** rounding each patch to the closest item in a fixed catalogue.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

#### Text-to-speech and speech recognition
📘 **Definition.** Text-to-speech (TTS) turns text into audio; automatic speech recognition (ASR) turns audio into text.

💬 **In plain English:** talking and listening.

**First used in:** [Example 5](07-example-5-making-files-and-media.md).

## G · Scaling up: skills, MCP, connectors

#### Skill (Agent Skill)
📘 **Definition.** A folder with a `SKILL.md` (name, description, instructions) plus optional scripts and resources, loaded by progressive disclosure: metadata always, instructions when triggered, files as needed.

💬 **In plain English:** a how-to binder on a shelf, title visible on the spine.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Model Context Protocol (MCP)
📘 **Definition.** An open standard for connecting AI applications to tools and data: MCP servers expose tools, resources and prompts; MCP clients discover them (`tools/list`) and call them (`tools/call`) over JSON-RPC.

💬 **In plain English:** a USB port for AI agents.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### JSON-RPC
📘 **Definition.** A simple protocol in which requests and responses are JSON objects with a method name, parameters and an id.

💬 **In plain English:** a standard envelope for 'please run this' and 'here's the answer'.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Connector
📘 **Definition.** A ready-made link from an AI application to an outside service, often an MCP server.

💬 **In plain English:** what you click 'connect' on to let the assistant see your files.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

## H · Safety and control

#### Prompt injection
📘 **Definition.** Instructions hidden in data the agent reads (web pages, emails, files, tool results) that try to make it act against its user.

💬 **In plain English:** a forged note slipped into the agent's paperwork.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Permission mode
📘 **Definition.** The harness's policy for which tool calls run automatically and which need a person's approval.

💬 **In plain English:** what the agent may do alone, and what it must ask about.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Hook
📘 **Definition.** A user-defined script the harness runs at a fixed point in the loop (before or after a tool call, at stop) that can allow, block or modify the action.

💬 **In plain English:** a rule enforced every time, whatever the model decides.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Human in the loop
📘 **Definition.** A design in which a person reviews or approves certain actions before they happen.

💬 **In plain English:** the agent asks before doing anything hard to undo.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Least privilege
📘 **Definition.** Giving each agent only the tools, data and permissions its job needs.

💬 **In plain English:** don't hand over keys to rooms it never needs to enter.

**First used in:** [Example 6](08-example-6-skills-subagents-and-mcp.md).

#### Hallucination
📘 **Definition.** Confident output that isn't supported by the input or by fact, including claiming an action happened when it didn't.

💬 **In plain English:** making things up, sincerely.

**First used in:** [Example 2](04-example-2-the-agent-loop.md).

## I · Measuring and running agents

#### pass@k and pass^k
📘 **Definition.** With per-attempt success $p$: $\text{pass@}k = 1-(1-p)^k$ (at least one of $k$ attempts succeeds) and $\text{pass}^k = p^k$ (all $k$ succeed).

💬 **In plain English:** best-of-$k$ versus reliable every time.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

#### Agent benchmark
📘 **Definition.** A set of whole tasks with automatic checks (e.g. SWE-bench Verified, Terminal-Bench, OSWorld, τ-bench) used to score agents end to end.

💬 **In plain English:** an exam made of real jobs.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

#### Cost per completed task
📘 **Definition.** Total spend (all calls, retries and tools) divided by the number of tasks actually finished correctly.

💬 **In plain English:** what a finished job really costs.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

#### Latency
📘 **Definition.** The time from request to result; for agents, roughly the sum over steps of prefill, decode and tool time.

💬 **In plain English:** how long you wait.

**First used in:** [How computers run agents](10-how-computers-run-agents.md).

---

[⬅ What is an agent](01-what-is-an-agent.md) · [Agents home](README.md) · [Next: Example 1, tool calling ➡](03-example-1-tool-calling.md)
