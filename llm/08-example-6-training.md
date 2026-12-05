# 8 · Example 6: How the numbers get their values: training (solved by hand)

> **Goal of this page:** see exactly how a transformer's parameters are learned. We do one full gradient-descent step on a next-token prediction by hand, push the gradient back through the unembedding (backpropagation), and then follow the three training stages that turn a text predictor into ChatGPT: **pre-training**, **supervised fine-tuning** and **reinforcement learning from feedback**, each with a small calculation.
>
> **New ideas:** gradient of softmax cross-entropy, gradient descent, learning rate, backpropagation, teacher forcing, Adam, base model, supervised fine-tuning, chat template, reward model, Bradley–Terry, RLHF, KL penalty, PPO, DPO, verifiable rewards, GRPO.

[⬅ Example 5](07-example-5-where-memory-lives.md) · [LLM home](README.md) · [Next: Example 7 ➡](09-example-7-from-predictor-to-chatgpt.md)

---

```mermaid
flowchart LR
  R["random weights<br/><i>gibberish</i>"] -->|"pre-training<br/>trillions of tokens<br/>next-token cross-entropy"| B["base model<br/><i>continues any text</i>"]
  B -->|"supervised fine-tuning<br/>~10⁴–10⁶ example chats"| S["SFT model<br/><i>answers in chat format</i>"]
  S -->|"RLHF / DPO<br/>human or AI preferences"| H["assistant<br/><i>helpful, harmless, polite</i>"]
  H -->|"RL with verifiable rewards<br/>math, code, puzzles"| Q["reasoning model<br/><i>thinks step by step</i>"]
```

---

## Part A · One gradient step by hand

### The data

The model has read *"the"* and must predict the next token. Its final hidden vector is $h = (1, 1)$, and the three candidate tokens have output vectors

| token | $u$ | logit $z = h\cdot u$ |
|:-:|:-:|:-:|
| cat | (1, 1) | 2 |
| dog | (1, 0) | 1 |
| sat | (0, 0) | 0 |

The real next token in the training text is **cat**.

### Step 1 · Forward: probabilities and loss

$e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$; total $11.107$:

```math
p = (0.665,\ 0.245,\ 0.090),\qquad \mathcal L = -\ln p_{\text{cat}} = -\ln 0.665 = \mathbf{0.408}.
```

### Step 2 · Backward: the gradient with respect to the logits

> 📘 **Definition: Gradient.** The vector of partial derivatives $\nabla_\theta\mathcal L = \left(\frac{\partial\mathcal L}{\partial\theta_1},\dots\right)$. It points in the direction in which the loss increases fastest.

Write the loss as $\mathcal L = -z_c + \ln\sum_w e^{z_w}$ (target $c$). Differentiate:

```math
\frac{\partial\mathcal L}{\partial z_w} = -[w = c] + \frac{e^{z_w}}{\sum_{w'}e^{z_{w'}}} = p_w - y_w,
```

where $y$ is the one-hot target. **The gradient of softmax + cross-entropy is just "predicted minus true"**, one of the most useful formulas in deep learning:

```math
\frac{\partial\mathcal L}{\partial z} = p - y = (0.665 - 1,\ 0.245 - 0,\ 0.090 - 0) = (-0.335,\ 0.245,\ 0.090).
```

### Step 3 · Update: gradient descent

> 📘 **Definition: Gradient descent.** Repeatedly update parameters against the gradient: $\theta\leftarrow\theta - \eta\,\nabla_\theta\mathcal L$, where the **learning rate** $\eta>0$ sets the step size. **Stochastic** (mini-batch) gradient descent estimates the gradient on a small random batch of training text at each step.

Pretend the logits themselves were the parameters, with $\eta = 1$:

```math
z \leftarrow z - (p - y) = (2.335,\ 0.755,\ -0.090)\ \Rightarrow\ p = (0.773,\ 0.159,\ 0.068),\quad \mathcal L = 0.258.
```

The loss fell from 0.408 to 0.258. The correct token went **up**, the others went **down**, each in proportion to how much probability it had wrongly claimed.

![Gradient descent on one prediction](images/08_gradient_steps.gif)

### Step 4 · Backpropagation: pass the blame further back

The logits aren't parameters; they're computed as $z_w = h\cdot u_w$. The **chain rule** sends the gradient to everything that produced them:

> 📘 **Definition: Backpropagation.** Computing the gradient of the loss with respect to every parameter by applying the chain rule backwards through the network, layer by layer, reusing intermediate results. It costs about twice a forward pass. (This repository is named after it.)

```math
\frac{\partial\mathcal L}{\partial u_w} = (p_w - y_w)\,h,\qquad \frac{\partial\mathcal L}{\partial h} = \sum_w (p_w - y_w)\,u_w.
```

| gradient | calculation | result |
|---|---|:-:|
| $\partial\mathcal L/\partial u_{\text{cat}}$ | $-0.335\cdot(1,1)$ | (−0.335, −0.335) |
| $\partial\mathcal L/\partial u_{\text{dog}}$ | $0.245\cdot(1,1)$ | (0.245, 0.245) |
| $\partial\mathcal L/\partial u_{\text{sat}}$ | $0.090\cdot(1,1)$ | (0.090, 0.090) |
| $\partial\mathcal L/\partial h$ | $-0.335(1,1) + 0.245(1,0) + 0.090(0,0)$ | **(−0.090, −0.335)** |

Gradient descent moves $u_{\text{cat}}$ **towards** $h$ and $u_{\text{dog}}$ **away** from it. The gradient $\partial\mathcal L/\partial h$ then flows down into the last transformer block, through its MLP and attention, to every earlier block, and finally to the embedding of *"the"*. Every one of the billions of parameters receives its share of the blame and moves a tiny bit. Repeat this some $10^{5}$–$10^{6}$ times on batches of millions of tokens and the keys, values and feature directions of [Example 5](07-example-5-where-memory-lives.md) appear on their own.

> 📘 **Definition: Adam (AdamW).** The optimiser used for almost all LLMs: gradient descent where each parameter gets its own adaptive step size, based on running averages of its recent gradients (first moment) and squared gradients (second moment). AdamW adds weight decay (shrinking weights slightly each step).

---

## Part B · Pre-training: predict the internet

> 📘 **Definition: Pre-training.** Training a randomly initialised model on a huge, general text corpus (web pages, books, code, papers) with the next-token cross-entropy loss. The result is a **base model**.
>
> 📘 **Definition: Teacher forcing.** During training, the model always conditions on the **real** previous tokens, not its own guesses. Thanks to the causal mask, one forward pass over a text of $n$ tokens produces all $n$ next-token predictions at once, and the loss averages over all of them.

How big is "huge"? Training compute is about

```math
C \approx 6ND\ \text{FLOPs}\qquad(N\text{ parameters},\ D\text{ training tokens}),
```

because each token needs ≈ $2N$ operations forward and ≈ $4N$ backward. For GPT-3 ($N = 175\times10^9$, $D = 300\times10^9$): $C\approx 6\times175\times10^9\times300\times10^9 = 3.15\times10^{23}$ FLOPs. That's months on thousands of GPUs. The **Chinchilla** study (Hoffmann et al., 2022) found that for a fixed compute budget, the loss is lowest with about **20 training tokens per parameter**. Today's models are often trained far beyond that (e.g. Llama 3 8B on 15 trillion tokens, about 1 900 tokens per parameter), because a smaller model that's been trained longer is cheaper to run.

> 📘 **Definition: Scaling laws.** Empirical power laws (Kaplan et al., 2020; Hoffmann et al., 2022) relating the loss to model size $N$, data $D$ and compute $C$, of the form $\mathcal L(N, D)\approx E + A/N^{\alpha} + B/D^{\beta}$. They let labs predict a large model's loss from small experiments.

**A base model is not an assistant.** It continues text in the most *probable* way. Ask GPT-2 *"What is the capital of France?"* and it may continue with a list of more quiz questions, because on the internet that's what often follows such a line. [Notebook 03](notebooks/03_llm_real_world_gpt2.ipynb) shows this.

---

## Part C · Supervised fine-tuning (SFT): learn the format of a helpful answer

> 📘 **Definition: Supervised fine-tuning (SFT, instruction tuning).** Continuing training of a base model on a curated set of example conversations (prompt → ideal response) written or checked by people. Same cross-entropy loss, but usually computed **only on the assistant's tokens**, so the model learns to *produce* answers, not to imitate users.
>
> 📘 **Definition: Chat template.** The fixed text format that turns a conversation into one token sequence, using special tokens to mark the roles, for example
> ```text
> <|system|>You are a helpful assistant.<|end|>
> <|user|>What is the capital of France?<|end|>
> <|assistant|>The capital of France is Paris.<|end|>
> ```
> The exact tokens differ between model families. The model only ever sees, and continues, this single sequence.

**By hand: which tokens count?** In the conversation above, suppose the assistant reply is 8 tokens long (7 for the text plus `<|end|>`) and everything before it is 20 tokens. The SFT loss averages $-\ln P$ over **only those 8 positions**. The 20 prompt tokens are visible as context but are **masked out of the loss**. Learning to stop (predicting `<|end|>`) is part of the job.

---

## Part D · Learning from preferences: RLHF and DPO

It's easy for people to say which of two answers is better, and hard to write the perfect answer. RLHF (Christiano et al., 2017; Ouyang et al., 2022, *InstructGPT*, the recipe behind the original ChatGPT) turns that into training:

1. Sample two answers $A$, $B$ to a prompt; a person marks the better one.
2. Train a **reward model** $r(\text{prompt}, \text{answer})\in\mathbb R$ (an LLM with a single-number output) to agree with the people.
3. Fine-tune the chatbot (the **policy**) with reinforcement learning to produce answers with high reward.

> 📘 **Definition: Bradley–Terry preference model.** The probability that answer $A$ is preferred to $B$ is $P(A\succ B) = \sigma\big(r(A) - r(B)\big)$, where $\sigma(u) = 1/(1+e^{-u})$ is the logistic sigmoid. The reward model is trained by minimising $-\ln\sigma\big(r(\text{chosen}) - r(\text{rejected})\big)$.

**By hand.** The reward model scores the chosen answer $r(A) = 2$ and the rejected one $r(B) = 0$:

```math
P(A\succ B) = \sigma(2) = \frac{1}{1+e^{-2}} = \frac{1}{1.135} = \mathbf{0.881},\qquad \text{loss} = -\ln 0.881 = 0.127.
```

If it had scored them equally, the loss would be $-\ln 0.5 = 0.693$. Training widens the gap in the right direction.

![Preference and reward calculations](images/08_preferences_and_rewards.png)

> 📘 **Definition: RLHF (reinforcement learning from human feedback).** Optimising the policy $\pi_\theta$ to maximise $\mathbb E\big[r(x, y)\big] - \beta\,\text{KL}\big(\pi_\theta\parallel \pi_{\text{ref}}\big)$: high reward, but without drifting too far from the SFT model $\pi_{\text{ref}}$. The **KL penalty** stops the model from finding weird text that fools the reward model (*reward hacking*). The classic optimiser is **PPO** (proximal policy optimisation), which takes small, clipped policy-gradient steps.
>
> 📘 **Definition: Kullback–Leibler (KL) divergence.** $\text{KL}(P\parallel Q) = \sum_y P(y)\ln\frac{P(y)}{Q(y)}\ge0$, a measure of how different distribution $P$ is from $Q$; zero only when they're equal.
>
> 📘 **Definition: DPO (direct preference optimisation).** A simpler alternative (Rafailov et al., 2023) that skips the separate reward model and RL loop, and trains directly on preference pairs $(y_w \succ y_l)$:
> ```math
> \mathcal L_{\text{DPO}} = -\ln\sigma\!\left(\beta\left[\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right]\right).
> ```
> It's the Bradley–Terry loss with the "reward" defined as how much more likely the new model makes an answer than the reference model did.

Preferences can also come from an AI judging answers against a written set of principles (**RLAIF**, e.g. Anthropic's *Constitutional AI*, 2022). This stage is where most of the "personality" of a chatbot comes from: tone, refusals, formatting, how much it hedges.

---

## Part E · Reinforcement learning for reasoning

For maths and code, the reward doesn't need a human: you can **check** the answer.

> 📘 **Definition: RL with verifiable rewards (RLVR).** Reinforcement learning where the reward is computed by a program: 1 if the final answer matches the known solution (or the code passes the tests), else 0.
>
> 📘 **Definition: GRPO (group relative policy optimisation).** A policy-gradient method (Shao et al., 2024, DeepSeekMath; used for DeepSeek-R1, 2025). For each prompt, sample a **group** of $G$ answers, score them, and give each answer the advantage $A_i = \dfrac{r_i - \text{mean}(r)}{\text{std}(r)}$. Then increase the log-probability of every token of answers with $A_i>0$ and decrease it for $A_i<0$ (with PPO-style clipping and a KL penalty).

**By hand.** Four sampled solutions to one maths problem; answers 1 and 4 are correct:

| answer | 1 | 2 | 3 | 4 |
|---|:-:|:-:|:-:|:-:|
| reward $r_i$ | 1 | 0 | 0 | 1 |
| $r_i - \bar r$ ($\bar r = 0.5$) | +0.5 | −0.5 | −0.5 | +0.5 |
| advantage $A_i$ (std = 0.5) | **+1** | **−1** | **−1** | **+1** |

Every token of answers 1 and 4, **including the intermediate reasoning that led to the right answer**, is made more likely; every token of answers 2 and 3 less likely. If all four were right (or all wrong), the advantages would all be 0 and nothing would be learned from that prompt. The useful problems are the ones the model sometimes gets right.

When this is run for long enough on hard problems, models learn on their own to write **longer** chains of thought, double-check, backtrack (*"wait, that's wrong…"*) and try alternatives. The DeepSeek-R1 paper reports this emergent behaviour in detail. OpenAI has described its o1 model (2024) as trained with large-scale reinforcement learning to think in a chain of thought before answering. These are the "reasoning" or "thinking" models.

## Verification table

| Quantity | Hand result | Notebook 01 (PyTorch autograd) |
|---|:-:|:-:|
| $p$ before | (0.665, 0.245, 0.090) | (0.6652, 0.2447, 0.0900) |
| loss before | 0.408 | 0.4076 |
| $\partial\mathcal L/\partial z$ | (−0.335, 0.245, 0.090) | (−0.3348, 0.2447, 0.0900) |
| loss after one step | 0.258 | 0.2582 |
| $\partial\mathcal L/\partial h$ | (−0.090, −0.335) | (−0.0900, −0.3348) |
| $\sigma(2)$, BT loss | 0.881, 0.127 | 0.8808, 0.1269 |
| GRPO advantages | (+1, −1, −1, +1) | (1, −1, −1, 1) |

---

## The formula behind what we just did

```math
\boxed{
\begin{aligned}
\textbf{pre-training / SFT:}\quad & \min_\theta\ -\tfrac1N\textstyle\sum_k \ln\pi_\theta(t_k\mid t_{<k}),\qquad \nabla_z = p - y\\
\textbf{reward model:}\quad & \min_\phi\ -\ln\sigma\big(r_\phi(y_w) - r_\phi(y_l)\big)\\
\textbf{RL:}\quad & \max_\theta\ \mathbb E_{y\sim\pi_\theta}\big[r(y)\big] - \beta\,\text{KL}(\pi_\theta\parallel \pi_{\text{ref}})
\end{aligned}}
```

## ⚠️ What training doesn't give you

Training produces one thing: a function from a context to a next-token distribution. It doesn't produce a chatbot that searches the web, uses a calculator, follows a system prompt, or decides how random to be. Those are built **around** the model, at generation time. And we still haven't looked closely at what "reasoning" means for a next-token predictor. Both are next: [Example 7](09-example-7-from-predictor-to-chatgpt.md).

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/llm/notebooks/01_llm_from_scratch.ipynb), section *"Example 6"*. It checks every gradient above with PyTorch autograd. [Notebook 02](notebooks/02_llm_easy_dataset.ipynb) runs the whole pre-training loop on Shakespeare and watches gibberish turn into English.

---

[⬅ Example 5](07-example-5-where-memory-lives.md) · [LLM home](README.md) · [Next: Example 7 ➡](09-example-7-from-predictor-to-chatgpt.md)
