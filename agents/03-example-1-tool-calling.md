# 03 · Example 1: tool calling, by hand

> **Goal:** see exactly how a model that can only write text ends up running a calculator, and why that makes it far more reliable than doing the arithmetic "in its head".

[⬅ Vocabulary](02-vocabulary.md) · [Agents home](README.md) · [Next: Example 2, the agent loop ➡](04-example-2-the-agent-loop.md)

---

![A tool call travels from the model to the harness to the tool and back](images/03_tool_call_flow.png)

## The task

> *"What is 4729 × 863?"*

The right answer is $4729 \times 863 = 4{,}081{,}127$.

## Step 1: why the model alone is unreliable

A plain LLM writes the answer one token at a time ([LLM Example 7](../llm/09-example-7-from-predictor-to-chatgpt.md)). Each digit is a prediction, and the model gets a fixed amount of computation per token. Suppose it gets each of the 7 digits right with probability 0.9, independently. Then

```math
P(\text{all 7 digits right}) = 0.9^{7} \approx 0.478
```

Worse than a coin flip, for a sum a calculator does perfectly. Big multiplications, dates, exact counts and anything that changes after training (prices, weather, your files) all have this problem.

## Step 2: describe a tool to the model

The harness puts a **tool definition** into the context, before the conversation:

```json
{
  "name": "calculator",
  "description": "Evaluate an arithmetic expression exactly. Use it for any multiplication of numbers with more than two digits.",
  "input_schema": {
    "type": "object",
    "properties": { "expression": { "type": "string", "description": "e.g. 23*47" } },
    "required": ["expression"]
  }
}
```

> 📘 **Definition: Tool definition.** A name, a natural-language description and a **JSON Schema** for the inputs. It is placed in the model's context so the model knows the tool exists and how to call it. Plain English: the tool's instruction label. The description is read by the model, so writing it well matters as much as writing a good prompt.

> 📘 **Definition: JSON Schema.** A standard way of describing the shape of JSON data: which fields exist, their types, and which are required. Plain English: a form template that a tool's inputs must fit.

## Step 3: the model writes a tool call

The model reads the question *and* the tool definition, and writes, as ordinary tokens:

```text
<tool_call>
{"name": "calculator", "arguments": {"expression": "4729*863"}}
</tool_call>
```

> 📘 **Definition: Tool call (function call).** Text the model writes, in a format agreed with the harness, that names a tool and gives its arguments. The exact wrapping differs by model family (special tokens, XML tags or JSON blocks). Plain English: the model filling in a request slip.

This is still next-token prediction. The model has been fine-tuned on many examples where writing this kind of text, rather than guessing, was the right move. (The output above is what the open model Qwen2.5-1.5B-Instruct actually wrote for this question; see [notebook 02](notebooks/02_agents_easy_dataset.ipynb).)

## Step 4: the harness parses, checks and runs it

The harness stops generation at the closing tag, then:

1. **parses** the JSON between the tags;
2. **validates** it against the schema (is `expression` present? is it a string?);
3. **checks permissions** (a calculator is harmless; deleting files might need your approval);
4. **runs** the tool: `calculator("4729*863")` returns `4081127`;
5. **appends** the result to the context as a *tool result* message, and calls the model again.

> 📘 **Definition: Tool result.** The output of a tool, added to the context as a new message linked to the call that produced it. Errors are returned as results too ("ERROR: file not found"), so the model can react to them. Plain English: the reply slip.

The model now sees `tool result: 4081127` and writes the final answer: *4729 × 863 = 4,081,127*. The probability of a correct answer is now about the probability of writing a *valid call*, which for a trained model is close to 1, times the probability the tool is right, which is 1.

## Step 5: guaranteeing valid JSON with constrained decoding

What if the model writes broken JSON? Some harnesses make that impossible. Suppose the model has written

```text
{"name": "calculator", "arguments": {"expression": "4729*863"
```

and its next-token logits for four candidate tokens are:

| token | `Hello` | `"` | `}` | `,` |
|---|---|---|---|---|
| logit $z$ | 2 | 1 | 0 | 0 |
| keeps the JSON valid? | ❌ | ✅ | ✅ | ❌ |

(Here `"` closes the string; in a real tokenizer the closing quote and braces are often fused into one token, but the idea is identical.)

**Free decoding** uses the softmax over all four:

```math
p(\texttt{Hello}) = \frac{e^{2}}{e^{2}+e^{1}+e^{0}+e^{0}} = \frac{7.389}{12.107} = 0.610
```

so 61% of the time the JSON breaks. **Constrained decoding** sets the logits of invalid tokens to $-\infty$ before the softmax, which leaves only the two valid ones:

```math
p(\texttt{"}) = \frac{e^{1}}{e^{1}+e^{0}} = \frac{2.718}{3.718} = 0.731, \qquad p(\rbrace) = \frac{e^{0}}{e^{1}+e^{0}} = 0.269
```

![Constrained decoding masks tokens that would break the format](images/03_constrained_decoding.png)

> 📘 **Definition: Constrained decoding (structured output).** Generating with a mask that allows only tokens consistent with a grammar or JSON Schema, then renormalising the probabilities over the allowed tokens. Plain English: the model can only write text that fits the form. (A trained model rarely puts this much weight on a wrong token; the numbers are exaggerated to make the effect visible.)

## Step 6: several tools, and several calls at once

Real agents get dozens of tools. The model picks one by *reading the descriptions*, so a good description says what the tool does *and when to use it*. A model can also write several calls in one turn when they don't depend on each other: reading three files at once is one step, not three. This is a **parallel tool call** ([Example 2](04-example-2-the-agent-loop.md)).

## Verification

| Quantity | By hand | Notebook 01 |
|---|---|---|
| $4729\times863$ | 4,081,127 | 4,081,127 |
| $0.9^7$ | 0.478 | 0.4783 |
| free decoding $p$ (Hello, ", }, ,) | 0.610, 0.225, 0.083, 0.083 | ✓ |
| constrained $p$ (", }) | 0.731, 0.269 | ✓ |

## The formula behind it

A tool call turns "predict the answer" into "predict a *request* for the answer":

```math
P(\text{correct}) \approx \underbrace{P(\text{model decides to call the tool})\cdot P(\text{valid arguments})}_{\text{trained, and enforced by constrained decoding}} \cdot \underbrace{P(\text{tool is right})}_{=1\ \text{for a calculator}}
```

Constrained decoding: $p'_v = \dfrac{m_v\, e^{z_v}}{\sum_u m_u\, e^{z_u}}$, where $m_v = 1$ if token $v$ is allowed and $0$ otherwise.

## Why this won't always work

- The model must **notice** it needs the tool. A small model may still guess the answer (see [notebook 02](notebooks/02_agents_easy_dataset.ipynb)).
- **Valid JSON isn't the same as correct arguments**: `"4729+863"` is valid and wrong.
- A tool can fail, time out or return something huge. The model must read the result and react, which needs a loop. That's [Example 2](04-example-2-the-agent-loop.md).

**Try it yourself:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/01_agents_from_scratch.ipynb) reproduces every number here; [notebook 02](notebooks/02_agents_easy_dataset.ipynb) measures how much a calculator tool helps a real small model.

---

[⬅ Vocabulary](02-vocabulary.md) · [Agents home](README.md) · [Next: Example 2, the agent loop ➡](04-example-2-the-agent-loop.md)
