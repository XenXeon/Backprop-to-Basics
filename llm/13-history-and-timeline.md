# 13 · A short history of LLMs: from GPT-1 to today's frontier models

> Every idea in this course was invented by someone, at some point, to fix a problem with what came before. This page puts them in order: **what changed, when, and why it made models better**. It ends with a side-by-side comparison of the first GPT and today's frontier models, such as Claude Opus and Claude Fable.

[⬅ Exercises](12-exercises.md) · [LLM home](README.md) · [Next: Agentic AI ➡](../agents/README.md)

---

![Timeline of language models, 2003 to 2026](images/13_timeline.png)

The story has four eras. Each one starts when the previous one hits a wall.

| Era | Years | The big idea | The wall it hit |
|---|---|---|---|
| ⚪ Before transformers | –2017 | Count words, then learn word vectors, then read text with recurrent networks | Recurrent networks read one word at a time, so they were slow to train and forgot long contexts |
| 🔵 Pre-training and scale | 2017–2021 | Transformers + "predict the next token" on huge amounts of text | The models were brilliant at continuing text, but didn't follow instructions |
| 🟠 Assistants | 2022–2024 | Fine-tune on conversations and human preferences (RLHF) | Each answer gets a fixed amount of computation per token, so multi-step problems failed |
| 🟢 Reasoning and agents | late 2024–today | RL that rewards correct answers, so models learn to think step by step; tools and long tasks | Still open: reliability, cost, honest uncertainty |

---

## 1. Before transformers (up to 2017)

**n-gram models (1948–2000s).** Claude Shannon estimated English text with letter and word statistics in 1948. For decades, speech recognisers and spell-checkers used exactly the counting model of [Example 1](03-example-1-counting-language-model.md). *The wall:* a pair of words never seen in training gets probability 0, and the table explodes as the context grows.

**Neural language models (2003).** Yoshua Bengio and colleagues gave every word a learned vector and predicted the next word with a small neural network. Similar words got similar vectors, so knowledge transferred between them. This is the core idea of [Example 2](04-example-2-tokens-and-embeddings.md).

**word2vec (2013).** Tomas Mikolov and colleagues at Google trained word vectors fast enough to use billions of words, and found that directions carry meaning: king − man + woman ≈ queen.

**Recurrent networks and attention (2014).** Sequence-to-sequence models used recurrent networks (LSTMs) to read a sentence one word at a time into a single vector, then write a translation. Bahdanau, Cho and Bengio added **attention**: the decoder could look back at every input word instead of one squashed summary. *The wall:* reading one word at a time can't be parallelised on a GPU, and information from far back still faded.

## 2. The transformer and the scale era (2017–2021)

**The Transformer (June 2017).** Vaswani and colleagues at Google asked: what if we keep *only* attention and drop the recurrence? Every token can then be processed in parallel during training, which is perfect for GPUs. This is the block of [Example 3](05-example-3-self-attention.md) and [Example 4](06-example-4-the-transformer-block.md), and it is still the core of every model on this page.

**GPT-1 (June 2018, 117M parameters).** OpenAI showed that pre-training a transformer to predict the next token on ~7,000 unpublished books, then fine-tuning it briefly for each task, beat hand-designed systems. **BERT** (Google, October 2018) did the same with a fill-in-the-blank objective and dominated language *understanding* benchmarks.

**GPT-2 (February 2019, 1.5B parameters).** Ten times bigger, trained on 40 GB of web pages linked from Reddit (WebText). It could do some tasks with *no* fine-tuning at all ("zero-shot") just from how the prompt was written. You can dissect its small version in [notebook 03](notebooks/03_llm_real_world_gpt2.ipynb).

**Scaling laws (January 2020).** Kaplan and colleagues at OpenAI measured that loss falls as a smooth power law in parameters, data and compute. This turned "make it bigger" from a gamble into an engineering plan.

> 📘 **Definition: [Scaling law](02-vocabulary.md#scaling-laws).** An empirical formula predicting a model's loss from its size $N$, training tokens $D$ and compute $C$. Plain English: if you know how much you'll spend, you can predict how good the model will be *before* training it.

**GPT-3 (May 2020, 175B parameters, ~300B tokens).** Over 100× bigger than GPT-2. The surprise was **in-context learning**: show it three examples of a task in the prompt, and it does the fourth, with no change to its weights.

> 📘 **Definition: [In-context learning](02-vocabulary.md#in-context-learning).** Learning a task from examples written in the prompt, with the weights frozen. Plain English: the "learning" happens in the activations and the KV cache, not in the parameters. [Induction heads](09-example-7-from-predictor-to-chatgpt.md) are one mechanism behind it.

*The wall:* GPT-3 was a *continuation machine*. Ask it "How do I bake bread?" and it might continue with three more questions, as if writing a forum page. Getting useful behaviour required clever prompt-writing.

## 3. Assistants (2022–2024)

**Chinchilla (March 2022).** DeepMind showed that GPT-3-era models were *under-trained*: for a fixed compute budget, it's better to use a smaller model and much more data, about **20 tokens per parameter**. Chinchilla (70B parameters, 1.4T tokens) beat the 280B-parameter Gopher with the same compute.

**InstructGPT (March 2022) and ChatGPT (30 November 2022).** OpenAI fine-tuned GPT-3 on example conversations (SFT), then on human preference rankings with reinforcement learning (**RLHF**, [Example 6](08-example-6-training.md)). A 1.3B InstructGPT was preferred by people over the 175B GPT-3. ChatGPT put this in a free chat window and reached about 100 million users in two months.

**GPT-4 and Claude (March 2023).** GPT-4 accepted images as well as text and passed many professional exams. Anthropic released the first **Claude** the same month, trained with RLHF plus *Constitutional AI* (the model critiques and revises its own answers against a written set of principles). **Llama** (Meta, February 2023) made strong open-weight models available to everyone.

**Longer context.** Claude 2 (July 2023) read 100K tokens, Claude 3 (March 2024) 200K, and Gemini 1.5 (February 2024) 1M. FlashAttention and RoPE ([lesson 11](11-how-computers-run-llms.md), [Example 4](06-example-4-the-transformer-block.md)) made this affordable.

**Mixture of experts (December 2023).** Mistral's open Mixtral model used a [mixture of experts](02-vocabulary.md#mixture-of-experts-moe): many MLPs per layer, with only a couple active per token, so the model holds lots of knowledge but runs cheaply.

*The wall:* the model spends the **same computation on every token** ([Example 7](09-example-7-from-predictor-to-chatgpt.md)). A hard maths problem answered in one line gets no more thought than "hello".

## 4. Reasoning and agents (late 2024–today)

**Thinking before answering (September 2024).** OpenAI's o1 was trained with reinforcement learning to write a long [chain of thought](02-vocabulary.md#chain-of-thought-cot) before its answer, rewarded only when the final answer was *correct*. More thinking tokens means more computation, and accuracy on maths and code rose sharply.

**DeepSeek-R1 (January 2025).** An open model whose paper showed the recipe publicly: RL with verifiable rewards and GRPO ([Example 6](08-example-6-training.md)). The model taught itself to re-check and backtrack without being shown how.

**Extended thinking and agents (2025).** Claude 3.7 Sonnet (February 2025) let one model either answer quickly or think at length. Claude 4 (May 2025) focused on long **agentic** work: using tools, editing code, running tests and correcting itself over many steps. Claude Code brought this to programmers' terminals.

**The Claude 5 generation (2026).** Anthropic introduced **Claude Fable 5** in June 2026, then Fable 5.1 (September), **Opus 5.5** (22 September) and **Fable 5.2** (9 November). According to Anthropic's model documentation, the current models all have a **1-million-token context window**, write up to **128K tokens** in one response, accept text and images, use tools, and decide for themselves how much to think (*adaptive thinking*). Anthropic recommends Opus 5.5 for most work and Fable 5.2 for the most demanding reasoning and long agentic tasks.

---

## 5. Why did they get so much better?

![Training compute and context window over time](images/13_growth.png)

**1. Scale.** Training compute grew about **10,000×** from GPT-2 (~$1.9\times10^{21}$ FLOP) to GPT-4 (~$2.1\times10^{25}$, an outside estimate), and has kept growing since. You can check the GPT-3 number yourself with the rule from [Example 6](08-example-6-training.md):

```math
C \approx 6ND = 6 \times (175\times10^{9}) \times (300\times10^{9}) \approx 3.15\times10^{23}\ \text{FLOP}
```

which matches the $3.14\times10^{23}$ reported in the GPT-3 paper.

**2. Better data, used better.** GPT-3 saw $300\text{B} / 175\text{B} \approx 1.7$ tokens per parameter; Chinchilla showed ~20 is better, and modern models go far beyond that. Data also got cleaner: deduplicated, filtered for quality, with much more code and maths, and with synthetic data written by earlier models.

**3. Post-training.** SFT, RLHF and Constitutional AI turned a text predictor into an assistant; RL on checkable answers turned it into a reasoner. A *smaller* model with good post-training routinely beats a bigger one without it.

**4. Engineering.** FlashAttention, RoPE, grouped-query attention, mixture of experts and quantisation ([lesson 11](11-how-computers-run-llms.md)) let the context window grow about **2,000×**, from 512 tokens to 1,000,000, and made huge models affordable to run.

**5. More computation at answer time.** Thinking tokens, tools (search, code execution) and multi-step agent loops let a model spend more effort on hard problems, instead of a fixed amount per token.

### What *didn't* change

The block you computed by hand in [Example 4](06-example-4-the-transformer-block.md) is still recognisable inside today's models. The tweaks, as published for open models such as Llama, are small:

| Part | Original transformer / GPT-1 | Typical modern open model |
|---|---|---|
| Objective | predict the next token | predict the next token |
| Position | learned or sinusoidal vectors | RoPE (rotation) |
| Normalisation | LayerNorm after each sub-layer | RMSNorm before each sub-layer |
| MLP activation | ReLU / GELU | SwiGLU (a gated variant) |
| Attention | full multi-head | grouped-query attention, sometimes sliding windows |
| MLP | one per layer | sometimes a mixture of experts |

---

## 6. The first GPT vs today's frontier

| | GPT-1 (2018) | GPT-2 (2019) | GPT-3 (2020) | ChatGPT (2022) | Claude Opus 5.5 / Fable 5.2 (2026) |
|---|---|---|---|---|---|
| Parameters | 117M | 1.5B | 175B | Not published (GPT-3.5 series) | Not published |
| Training data | ~7,000 books | 40 GB web text | ~300B tokens | GPT-3.5 + conversations + human ratings | Not published |
| Context window | 512 tokens | 1,024 | 2,048 | ~4K | **1,000,000** |
| Longest reply | — | — | — | ~4K shared with input | **128,000 tokens** |
| Input | text | text | text | text | text and images |
| Follows instructions | no, needs fine-tuning | barely | with careful prompts | yes (SFT + RLHF) | yes |
| Reasoning | none | none | shallow, one step | short | adaptive thinking trained with RL |
| Tools and agents | no | no | no | no (at launch) | yes: code, search, files, long multi-step tasks |
| How you used it | research code | research code | text-completion API | chat window | chat, API, coding agents |

> ⚠️ **Why so many "not published"?** Since GPT-4, the major labs (OpenAI, Anthropic, Google) no longer publish parameter counts, training data or exact architectures for their frontier models. Numbers you see online for them are guesses. Everything in the right-hand column comes from Anthropic's own announcements and model documentation.

### What the difference looks like

Ask each model: *"What is 23 × 47? Explain."*

- **GPT-1 / GPT-2** continue the text. In [notebook 03](notebooks/03_llm_real_world_gpt2.ipynb), base GPT-2 answers questions by repeating phrases and drifting off topic. It was never trained to answer.
- **GPT-3** might produce a number, often wrong, because it must output the answer in a single forward pass per digit ([Example 7](09-example-7-from-predictor-to-chatgpt.md)).
- **ChatGPT (2022)** answers politely, and gets it right more often if it writes out the steps.
- **A 2026 frontier model** works it out step by step (23 × 47 = 23 × 40 + 23 × 7 = 920 + 161 = **1081**), and for a harder version could write and run code to check itself.

### What's still the same

Underneath, every one of these is a transformer that turns the tokens so far into a probability for the next token, one token at a time. That's why the limits in [Example 7](09-example-7-from-predictor-to-chatgpt.md) (hallucination, sensitivity to wording, prompt injection) have shrunk but not disappeared.

---

## 7. Check yourself

**(a)** Chinchilla had 70B parameters and was trained on 1.4T tokens. Estimate its training compute, and its tokens per parameter.

<details><summary>Solution</summary>

$C \approx 6 \times (70\times10^9) \times (1.4\times10^{12}) = 5.88\times10^{23}$ FLOP, about twice GPT-3's, from a model 2.5× smaller. Tokens per parameter: $1.4\times10^{12} / 70\times10^9 = 20$.

</details>

**(b)** A 1M-token context window holds how many times more text than GPT-1's? Roughly how many pages, at ~750 tokens per page?

<details><summary>Solution</summary>

$1{,}000{,}000 / 512 \approx 1{,}950$ times more. $1{,}000{,}000 / 750 \approx 1{,}300$ pages, while GPT-1 saw less than one page at a time.

</details>

**(c)** Why did "thinking before answering" need *reinforcement learning* rather than more pre-training?

<details><summary>Solution</summary>

Pre-training only imitates text that already exists, and the internet has few long, careful, self-correcting solutions. RL with a checkable reward (is the final answer right?) rewards *whatever* reasoning leads to correct answers, so the model can discover strategies such as re-checking and backtracking that it rarely saw written down.

</details>

---

## Sources

- Vaswani et al., *Attention Is All You Need* (2017); Radford et al., *Improving Language Understanding by Generative Pre-Training* (GPT-1, 2018); Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019); Brown et al., *Language Models are Few-Shot Learners* (GPT-3, 2020).
- Bengio et al., *A Neural Probabilistic Language Model* (2003); Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (2013); Bahdanau et al., *Neural Machine Translation by Jointly Learning to Align and Translate* (2014); Devlin et al., *BERT* (2018).
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020); Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla, 2022); Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT, 2022); Bai et al., *Constitutional AI* (2022).
- DeepSeek-AI, *DeepSeek-R1* (2025).
- Training-compute estimates for GPT-2 and GPT-4: [Epoch AI](https://epoch.ai/data/ai-models). Llama 3.1 405B: Meta's *The Llama 3 Herd of Models* (2024).
- Claude release dates and specifications: [Anthropic news](https://www.anthropic.com/news), [Claude Opus](https://www.anthropic.com/claude/opus), [Claude Fable](https://www.anthropic.com/claude/fable), and the [models overview](https://platform.claude.com/docs/en/about-claude/models/overview) (checked December 2026).

---

[⬅ Exercises](12-exercises.md) · [LLM home](README.md) · [Next: Agentic AI ➡](../agents/README.md)
