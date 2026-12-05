# 1 · What is a Large Language Model?

> **Goal of this page:** build the intuition. No heavy math yet, just pictures and one big idea that everything else in this folder grows from.

[⬅ LLM home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)

---

## The problem: continue the text

Type *"The cat sat on the"* into ChatGPT, Claude, Gemini or any other chatbot, and somewhere inside it a very large function answers one question:

> **Which piece of text is most likely to come next?**

That is the entire job of a **language model**. Here is a real one, GPT-2 small (124 million numbers, published by OpenAI in 2019), answering that question again and again:

![An LLM writes one token at a time](images/01_next_token_loop.gif)

It never plans the sentence in advance. It produces a probability for **every** possible next piece, picks one, glues it to the end of the text, and asks the same question again. A chatbot's whole answer, however long or clever, comes out of this loop.

> 📘 **Definition: Token.** The unit of text a language model reads and writes: a whole word, a piece of a word, a punctuation mark or a single byte. GPT-2 splits *"unbelievable strawberry"* into the tokens `␣unbelievable` and `␣strawberry`, and *"tokenization"* into `token` + `ization`. ([Example 2](04-example-2-tokens-and-embeddings.md))
>
> 📘 **Definition: Vocabulary.** The fixed, finite set $\mathcal V$ of all tokens a model knows. GPT-2's vocabulary has $|\mathcal V| = 50\,257$ tokens.
>
> 📘 **Definition: Language model.** A probability distribution over sequences of tokens. Every modern LLM factorises it, by the chain rule of probability, into next-token predictions:
> ```math
> P(t_1, t_2, \dots, t_n) = P(t_1)\,P(t_2\mid t_1)\,P(t_3\mid t_1,t_2)\cdots P(t_n\mid t_1,\dots,t_{n-1}).
> ```
> So a language model is a machine that, given the tokens so far (the **context**), outputs a probability for each token of the vocabulary.
>
> 📘 **Definition: Autoregressive generation.** Producing text by repeatedly sampling one token from $P(t_{n+1}\mid t_1,\dots,t_n)$, appending it to the context and repeating. "Auto-regressive" means the model's outputs become its own inputs.
>
> ([All definitions](02-vocabulary.md))

## The LLM idea: a huge function, learned by guessing the next word

> **LLM in one sentence:** *A Large Language Model is a neural network with billions of adjustable numbers, trained on trillions of words to predict the next token. Doing that well forces it to absorb grammar, facts, and patterns of reasoning.*

> 📘 **Definition: Large Language Model (LLM).** A language model implemented as a deep neural network, almost always a **transformer**, with a very large number of parameters (from hundreds of millions to trillions), trained on a very large text corpus with the next-token-prediction objective.
>
> 📘 **Definition: Parameter (weight).** One adjustable real number inside the network. Training changes the parameters; using the model does not. "A 7B model" has about 7 billion parameters.

Why does next-word prediction lead to something that seems to understand? Because to guess the next word **well** you must know things:

| To predict the next token of… | you need to know… |
|---|---|
| *"The Eiffel Tower is in the city of ___"* | a fact about the world (Paris) |
| *"She gave him the book and he thanked ___"* | grammar and who is who (her) |
| *"17 + 25 = ___"* | arithmetic (42) |
| *"def add(a, b):\n    return ___"* | programming (a + b) |
| *"All men are mortal. Socrates is a man. So Socrates is ___"* | a pattern of logical inference (mortal) |

Billions of parameters, trillions of examples, and one simple goal: the only way to lower the error on all of that text is to store the patterns that produce it.

## What happens inside, for one token

![What happens inside an LLM](images/01_llm_pipeline.png)

1. **Tokenise:** cut the text into tokens and look up each token's ID number. ([Example 2](04-example-2-tokens-and-embeddings.md))
2. **Embed:** replace every ID by a vector, a list of numbers (768 in GPT-2 small; over 10 000 in the largest models) that encodes its meaning. ([Example 2](04-example-2-tokens-and-embeddings.md))
3. **Transformer blocks:** pass those vectors up through a stack of identical blocks. Each block has two parts:
   - **attention** lets every token *look at the earlier tokens* and copy useful information from them ([Example 3](05-example-3-self-attention.md));
   - an **MLP** (a small neural network applied to each token separately) *processes* that information and *recalls stored knowledge* ([Example 4](06-example-4-the-transformer-block.md), [Example 5](07-example-5-where-memory-lives.md)).
4. **Predict:** turn the final vector of the **last** token into one score (a **logit**) per vocabulary token, and turn the scores into probabilities with **softmax**.
5. **Choose and repeat:** pick a token (the most likely one, or a random one weighted by the probabilities), append it, go back to step 1. ([Example 7](09-example-7-from-predictor-to-chatgpt.md))

> 📘 **Definition: Transformer.** A neural-network architecture (Vaswani et al., 2017, *"Attention Is All You Need"*) built from repeated blocks of **self-attention** and **MLP** layers, connected by **residual connections** and **layer normalisation**. GPT-style LLMs use the *decoder-only* variant, in which each token may only attend to earlier tokens.
>
> 📘 **Definition: Logit.** An unnormalised score $z_v\in\mathbb R$ that the model gives to token $v$. Higher means more likely. Logits become probabilities through softmax.
>
> 📘 **Definition: Softmax.** The function that turns a vector of scores $z$ into probabilities: $\text{softmax}(z)_v = \dfrac{e^{z_v}}{\sum_{u} e^{z_u}}$. All outputs are positive and they sum to 1.

## So where is the "memory"? And how does it "reason"?

These are the questions this folder answers in detail. The short version:

| Question | Short answer | Where we work it out |
|---|---|---|
| Where are facts stored? | Spread across the **weights**, especially the MLP layers, which behave like giant key → value lookup tables. | [Example 5](07-example-5-where-memory-lives.md) |
| How is knowledge represented? | As **directions** in a high-dimensional vector space, with many more concepts than dimensions packed in (superposition). | [Example 2](04-example-2-tokens-and-embeddings.md), [Example 5](07-example-5-where-memory-lives.md) |
| What does it remember during a chat? | Only the tokens in its **context window**, cached as keys and values (the KV cache). Nothing is learned during a conversation. | [Example 5](07-example-5-where-memory-lives.md) |
| How does it follow instructions? | It is fine-tuned on example conversations and then on human (or automatic) preferences. | [Example 6](08-example-6-training.md) |
| How does it "reason"? | Attention circuits copy and combine information; writing out intermediate steps gives it more computation per answer; "reasoning models" are trained with reinforcement learning to do that well. | [Example 7](09-example-7-from-predictor-to-chatgpt.md) |

## What we will build (preview of the whole folder)

Each example fixes a failure of the one before it, exactly as the history of language models went:

| Situation | What we use | Where we learn it |
|---|---|---|
| Predict the next word from the previous word | **counting** (a bigram model) | [Example 1](03-example-1-counting-language-model.md) |
| Counting can't generalise ("dog ran" never seen) | **tokens and embeddings** (words as vectors) | [Example 2](04-example-2-tokens-and-embeddings.md) |
| One word of context isn't enough, and averaging loses who-did-what | **self-attention** | [Example 3](05-example-3-self-attention.md) |
| Attention only mixes; it can't compute or store facts, and ignores order | **positions, MLP, residual stream, LayerNorm** = the transformer block | [Example 4](06-example-4-the-transformer-block.md) |
| Where does the knowledge actually live? | **weights, KV cache, context, external tools** | [Example 5](07-example-5-where-memory-lives.md) |
| How do the numbers get their values? | **cross-entropy, gradient descent, backprop; SFT, RLHF, RL** | [Example 6](08-example-6-training.md) |
| How does a chatbot turn this into answers and reasoning? | **chat templates, sampling, chain of thought, tools** | [Example 7](09-example-7-from-predictor-to-chatgpt.md) |
| Billions of parameters on real hardware | **GPUs, FLOPs, KV cache, quantisation, scaling laws** | [How computers run LLMs](11-how-computers-run-llms.md) |

## Key takeaways

- An LLM is a **next-token predictor**: given the text so far, it outputs a probability for every token in its vocabulary.
- It generates text **one token at a time**, feeding each output back in as input.
- Inside, it is a **transformer**: embeddings → a stack of (attention + MLP) blocks → logits → softmax.
- Everything it "knows" was squeezed into its **parameters** during training by trying to predict the next token in an enormous amount of text.

---

[⬅ LLM home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)
