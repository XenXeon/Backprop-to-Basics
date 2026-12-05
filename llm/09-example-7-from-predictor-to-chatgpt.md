# 9 · Example 7: From next-token predictor to ChatGPT: generation, logic and reasoning (solved by hand)

> **Goal of this page:** follow one ChatGPT-style message from your keyboard back to your screen, and open up the "logic and reasoning" box. By hand we compute temperature, top-k and top-p sampling, run an **induction head** (the circuit behind in-context learning) on a tiny sequence, see why **chain of thought** gives the model more computation, and do a majority vote over sampled answers. Then we look honestly at where the reasoning breaks.
>
> **New ideas:** system prompt, prefill and decode, temperature, top-k, top-p, stop token, induction head, in-context learning, chain of thought, test-time compute, self-consistency, tool / function calling, agent, hallucination, prompt injection.

[⬅ Example 6](08-example-6-training.md) · [LLM home](README.md) · [Next: Math cheat-sheet ➡](10-math-cheatsheet.md)

---

## Part A · The life of one message

The exact internals of ChatGPT, Claude or Gemini aren't public. But the overall design is the same in every documented system and open model, and it looks like this:

```mermaid
sequenceDiagram
  participant U as You
  participant A as Chat app
  participant T as Tokenizer
  participant M as Transformer (GPU)
  U->>A: "What's 23 × 47?"
  A->>A: build the context: system prompt + saved memories + tool descriptions + whole conversation so far
  A->>T: chat-templated text
  T->>M: token IDs
  M->>M: PREFILL: process all prompt tokens in parallel, fill the KV cache
  loop DECODE: one token at a time
    M->>M: logits for the next token → sample → append (and extend the KV cache)
    M-->>U: stream the token (decoded to text)
  end
  M->>A: stop token reached
```

> 📘 **Definition: System prompt.** Instructions placed at the start of the context by the developer or operator ("You are a helpful assistant… today's date is…"). To the model it's just more tokens, marked with a special role. It has influence only because training taught the model to follow it.
>
> 📘 **Definition: Prefill and decode.** The two phases of generation. **Prefill** runs the whole prompt through the model in one parallel pass, computing the KV cache. It's limited by raw compute. **Decode** generates one token per forward pass, reusing the cache. It's limited by memory bandwidth, because all the weights must be read for every single token. ([How computers run LLMs](11-how-computers-run-llms.md))
>
> 📘 **Definition: Stop token.** A special token (e.g. `<|end|>` or `<|endoftext|>`) that the model learned, during SFT, to produce when its answer is complete. Generation stops when it's sampled, or when a maximum length is reached.

---

## Part B · Choosing the next token (decoding), by hand

The model gives us probabilities. How we **pick** from them changes the text a lot.

### Temperature

> 📘 **Definition: Temperature.** A number $T>0$ that divides the logits before softmax: $p_w = \text{softmax}(z/T)_w$. $T<1$ sharpens the distribution (more predictable), $T>1$ flattens it (more varied), and $T\to0$ is **greedy decoding** (always the top token).

Logits $z = (2, 1, 0)$ for three tokens:

| $T$ | $z/T$ | probabilities |
|:-:|:-:|:-:|
| 1 | (2, 1, 0) | (0.665, 0.245, 0.090) |
| 0.5 | (4, 2, 0) | (0.867, 0.117, 0.016) |
| 2 | (1, 0.5, 0) | (0.506, 0.307, 0.186) |

![Temperature on GPT-2's real distribution](images/09_temperature.gif)

### Top-k and top-p (nucleus) sampling

Even at $T=1$, the tail of 50 000 unlikely tokens holds a lot of total probability, and one unlucky draw from it can derail a sentence. So we cut the tail off:

> 📘 **Definition: Top-k sampling.** Keep only the $k$ most probable tokens, renormalise their probabilities to sum to 1, and sample.
>
> 📘 **Definition: Top-p (nucleus) sampling.** Keep the smallest set of most-probable tokens whose total probability is at least $p$, renormalise, and sample (Holtzman et al., 2019). The set is small when the model is confident and large when it isn't.

Distribution: mat 0.5, floor 0.25, bed 0.15, moon 0.10.

- **Top-k, k = 2:** keep {mat, floor}, total 0.75 → $(0.5/0.75,\ 0.25/0.75) = (0.667, 0.333)$.
- **Top-p, p = 0.8:** running totals 0.5, 0.75, **0.90** ≥ 0.8, so keep {mat, floor, bed}, total 0.9 → $\left(\tfrac59, \tfrac5{18}, \tfrac16\right) = (0.556, 0.278, 0.167)$.

![Top-k and top-p](images/09_top_k_top_p.png)

This is why the same question gives different answers each time you ask: the chatbot is **sampling**. It also means that every word of an answer was chosen with some probability, including wrong ones.

---

## Part C · Where the "logic" comes from: circuits

A transformer has no rule engine, no if-then statements and no symbolic logic module. Its "logic" is made of **learned circuits**: attention heads that route information and MLPs that transform it, composed across layers. The best-understood one is the induction head (Elhage et al., 2021; Olsson et al., 2022).

> 📘 **Definition: Induction head.** A two-step attention circuit that implements "if the current token appeared earlier, predict the token that came after it then": $[A][B]\dots[A]\to[B]$. A **previous-token head** in an earlier layer writes "my previous token was $A$" into the stream of token $B$. A later head at the second $A$ then queries for "previous token was $A$", finds $B$, and copies $B$ forward.

![An induction head at work](images/09_induction_head.gif)

### By hand: an induction head on "A B C A"

Tokens are one-hot over $\lbrace A, B, C\rbrace$. After the previous-token head, each position's key holds **its previous token**; its value holds **its own token**:

| position | 1 | 2 | 3 | 4 |
|---|:-:|:-:|:-:|:-:|
| token | A | B | C | **A** (now) |
| key = previous token | (0,0,0) | A = (1,0,0) | B = (0,1,0) | C = (0,0,1) |
| value = own token | A | B | C | A |

The induction head at position 4 uses the **current token** as its query, scaled by a learned sharpness of 5: $q = 5\cdot A = (5, 0, 0)$.

**Scores:** $q\cdot k = (0,\ 5,\ 0,\ 0)$, "whose previous token was A? Position 2's."

**Softmax:** $e^5 = 148.4$, so the weights are $\dfrac{(1, 148.4, 1, 1)}{151.4} = (0.007,\ \mathbf{0.980},\ 0.007,\ 0.007)$.

**Output:** $0.98\cdot B + 0.007\cdot(A + C + A)$, overwhelmingly **B**, so the model predicts B. It has continued a pattern it saw for the first time a moment ago.

> 📘 **Definition: In-context learning.** A model improving at a task from examples or instructions given in its context, with no change to its weights. Induction heads are one of its basic mechanisms; they appear abruptly during training, at the same time as a jump in in-context learning ability.

Real "logical" behaviour is built from many such pieces: heads that find the subject of a verb, track which name is the indirect object, match brackets or copy a variable's value, and MLPs that hold "if X then Y" associations, like the AND neuron of [Example 4](06-example-4-the-transformer-block.md). A syllogism such as *"All men are mortal. Socrates is a man. So Socrates is ___"* is completed by recognising and continuing a **pattern of inference** seen many thousands of times in training, using these circuits. Not by a proof engine.

### The depth limit

Each token gets a fixed number of serial steps: $L$ layers (12 in GPT-2, about 100 in the largest models). A question that needs several **dependent** steps must fit all of them into those layers. *"What is the capital of the country where the Eiffel Tower is?"* needs hop 1 (Eiffel Tower → France), then hop 2 (France → Paris). Studies find that models often do the first hop internally but complete the second much less reliably when they have to answer immediately (Yang et al., 2024). Arithmetic is worse: 23 × 47 involves partial products and carries.

---

## Part D · Chain of thought: thinking with tokens

The fix is surprisingly simple: **let the model write intermediate steps.**

> 📘 **Definition: Chain of thought (CoT).** Generating intermediate reasoning steps in text before the final answer (Wei et al., 2022). It can be triggered by prompting ("Let's think step by step", Kojima et al., 2022) or trained in (reasoning models).

![Why chain of thought helps](images/09_chain_of_thought.png)

**Why it works: computation per token is fixed.** A forward pass costs about $2N$ FLOPs per token, no matter how hard the question is. For GPT-2 small that's $2\times124\times10^6\approx 2.5\times10^8$ operations. Writing more tokens buys more computation, and every written token goes back into the context, where attention can read it as **memory**:

| Answer at once | Chain of thought |
|---|---|
| `23 × 47 =` → must produce `1081` in one pass (GPT-2 even splits it into tokens `10`, `81`) | `23 × 47 = 23 × 40 + 23 × 7` |
| all partial products and carries hidden inside 12 layers | `= 920 + 161` (two easy products, each needing a few layers) |
| | `= 1081` (one easy addition, reading both numbers from the context) |

Each step is small enough to fit into one forward pass, and the scratchpad holds the intermediate results.

> 📘 **Definition: Test-time compute.** Computation spent while answering, rather than during training: longer chains of thought, several samples, search. Reasoning models are trained (with RL, [Example 6](08-example-6-training.md#part-e--reinforcement-learning-for-reasoning)) to use it well. Accuracy on hard maths and coding problems rises steadily as they're allowed to think longer.
>
> 📘 **Definition: Self-consistency.** Sample several independent chains of thought and output the **most common final answer** (Wang et al., 2022). Mistakes tend to scatter, while correct reasoning paths agree.

**By hand: majority vote.** Five sampled solutions end in 1081, 1081, 1071, 1081, 981. Counts: 1081 → 3, 1071 → 1, 981 → 1. Answer: **1081**. Even if each chain is right only 60% of the time, the vote is right more often, provided the wrong answers don't agree with each other.

**"Reasoning models"** (OpenAI o1/o3, DeepSeek-R1, Claude with extended thinking, Gemini thinking models, …) do exactly this, built in. They first generate a long hidden or summarised "thinking" section, often thousands of tokens of trying, checking and backtracking, then a final answer. Underneath it's the same next-token loop; the difference is in the training.

---

## Part E · Tools and agents: the model asks, the software acts

An LLM can't browse the web or run code. It can only write text. So it is trained to write **requests**, in a strict format, that the surrounding software carries out:

> 📘 **Definition: Tool use (function calling).** The application describes available tools in the context (name, purpose, JSON schema of arguments). When useful, the model outputs a structured call instead of an answer. The application runs it and inserts the result into the context as a new message, and the model continues.

```text
<|user|>What's the weather in Paris?<|end|>
<|assistant|>{"tool": "get_weather", "arguments": {"city": "Paris"}}<|end|>
<|tool|>{"temp_c": 14, "sky": "light rain"}<|end|>
<|assistant|>It's 14 °C in Paris with light rain.<|end|>
```

> 📘 **Definition: Agent.** A system that runs an LLM in a loop (think → call a tool → read the result → think again) until a task is done. Coding assistants, deep-research tools and computer-use agents are LLM agents.

Web search, a code interpreter, image generation and "memory" are all wired in this way, through the context.

---

## Part F · Honest limits: where next-token reasoning breaks

> 📘 **Definition: Hallucination.** Fluent, confident output that is false or unsupported, such as invented citations, wrong dates or non-existent functions. It happens because training rewards producing *plausible* continuations, and the model has no built-in way to tell "I know this" from "this sounds like what goes here".

| Failure | Why it happens (in terms of this folder) |
|---|---|
| Hallucination | Sampling from a distribution over *plausible* text; rare facts weren't stored (Example 5); no internal "source" to check |
| Arithmetic slips, letter counting | Fixed depth per token; numbers and words are opaque token IDs (Example 2) |
| Reversal curse: trained on "A's mother is B", can't answer "B's son is?" | Facts are stored as directional key → value lookups keyed on the subject (Example 5) (Berglund et al., 2023) |
| Forgetting long conversations | Only the context window is memory; attention over very long contexts is imperfect (Example 5) |
| Knowledge cutoff | Parametric memory is frozen at the end of training; only tools add fresh facts |
| A stated chain of thought isn't always the real cause of the answer | The text is a generated artefact; the actual computation happens in activations (Turpin et al., 2023) |
| Prompt injection | Instructions and data share **one** token stream, so text inside a web page or document can pose as instructions |

> 📘 **Definition: Prompt injection.** An attack in which untrusted text that enters the context (a web page, email or file) contains instructions that the model follows as if they came from the user or developer.

So, does an LLM "reason"? It reliably carries out many patterns of inference that it absorbed from text. Given room to write intermediate steps, and RL training on checkable problems, it solves multi-step problems that most people can't. But it does all of this by **predicting tokens with learned circuits**, not by applying guaranteed-correct rules. That's why it is powerful and fallible at the same time, and why checking its output matters.

## Verification table

| Quantity | Hand result | Notebooks |
|---|:-:|:-:|
| $T = 0.5$ on (2, 1, 0) | (0.867, 0.117, 0.016) | (0.8668, 0.1173, 0.0159) |
| $T = 2$ | (0.506, 0.307, 0.186) | (0.5065, 0.3072, 0.1863) |
| top-k, k = 2 | (0.667, 0.333) | same |
| top-p, p = 0.8 | (0.556, 0.278, 0.167) | (0.5556, 0.2778, 0.1667) |
| induction-head weight on position 2 | 0.980 | 0.9802 |
| majority vote | 1081 | 1081 |
| FLOPs per token, GPT-2 small | ≈ 2.5 × 10⁸ | ≈ 2.5 × 10⁸ |

---

## The formula behind what we just did

```math
\boxed{\;t_{n+1}\sim\text{Renormalise}_{\,\text{top-}k\,/\,\text{top-}p}\Big(\text{softmax}\big(z_{n}/T\big)\Big),\qquad z_n = \text{LN}\big(x^{(L)}_n\big)\,U\;}
```

Every capability on this page, from following instructions to tools and reasoning, is this one line, run in a loop over a carefully constructed context, with weights shaped by the training of [Example 6](08-example-6-training.md).

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 7"*: the sampling numbers, the induction head and the vote. [Notebook 02](notebooks/02_llm_easy_dataset.ipynb) has a temperature slider for your own Shakespeare model. [Notebook 03](notebooks/03_llm_real_world_gpt2.ipynb) finds induction heads inside GPT-2 and compares decoding strategies on real text.

---

[⬅ Example 6](08-example-6-training.md) · [LLM home](README.md) · [Next: Math cheat-sheet ➡](10-math-cheatsheet.md)
