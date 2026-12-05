# 06 · Example 4: how models see images and read PDFs

> **Goal:** turn a tiny image into tokens by hand, see how a vision-language model feeds those tokens to the same transformer that reads text, and work out what an image or a PDF page costs in tokens.

[⬅ Example 3: context](05-example-3-context-and-the-context-window.md) · [Agents home](README.md) · [Next: Example 5, making files and media ➡](07-example-5-making-files-and-media.md)

---

![A 4×4 image cut into patches and turned into vectors](images/06_image_patches.png)

## The idea in one sentence

> A transformer only needs a **sequence of vectors**. Text gives one vector per token; an image gives one vector per **patch**. After that, attention doesn't care which is which.

## Step 1: cut the image into patches

Our image is 4×4 grayscale pixels (1 = dark, 0 = light):

```text
1 0 | 1 1
1 0 | 1 1
----+----
0 0 | 0 1
0 0 | 1 0
```

Cut it into four 2×2 patches and flatten each, reading row by row:

| Patch | pixels | flattened $x$ |
|---|---|---|
| TL (top-left) | `1 0 / 1 0` | $(1, 0, 1, 0)$ |
| TR (top-right) | `1 1 / 1 1` | $(1, 1, 1, 1)$ |
| BL (bottom-left) | `0 0 / 0 0` | $(0, 0, 0, 0)$ |
| BR (bottom-right) | `0 1 / 1 0` | $(0, 1, 1, 0)$ |

> 📘 **Definition: Patch.** A small square of pixels (e.g. 16×16 or 28×28) cut from an image; the image becomes a grid of patches, read in order like words. Plain English: an image's version of a word.

## Step 2: project each patch to an embedding

A learned matrix $W$ turns each flattened patch into an embedding, exactly as an embedding matrix turns a token ID into a vector. We choose a $2\times4$ matrix whose rows mean something:

```math
W = \begin{bmatrix} \tfrac14 & \tfrac14 & \tfrac14 & \tfrac14 \\ \tfrac12 & -\tfrac12 & \tfrac12 & -\tfrac12 \end{bmatrix}
\qquad
\begin{aligned}
&\text{row 1: average brightness}\\
&\text{row 2: left column minus right column (a vertical edge)}
\end{aligned}
```

```math
W x_{TL} = \begin{bmatrix} \tfrac14(1+0+1+0) \\ \tfrac12(1-0+1-0) \end{bmatrix} = \begin{bmatrix} 0.5 \\ 1 \end{bmatrix},\quad
W x_{TR} = \begin{bmatrix} 1 \\ 0 \end{bmatrix},\quad
W x_{BL} = \begin{bmatrix} 0 \\ 0 \end{bmatrix},\quad
W x_{BR} = \begin{bmatrix} 0.5 \\ 0 \end{bmatrix}
```

TL is the only patch with a strong vertical edge (a dark column next to a light one), and its second number says so. BR is half-dark like TL, but its pattern is diagonal, so its edge score is 0. A real model learns thousands of such detectors, and the layers above combine them into shapes, objects and text.

> 📘 **Definition: Patch embedding.** $e = W x + b$ applied to each flattened patch $x$, plus a position embedding saying where the patch was. Plain English: turning a little square of pixels into the same kind of vector a word becomes.

## Step 3: from patches to a vision-language model

![The pipeline of a vision-language model](images/06_vlm_pipeline.png)

1. A **vision encoder** (a transformer, the "ViT" of Dosovitskiy et al., 2020) lets the patches attend to each other, so each patch vector learns about its surroundings.
2. A small **projector** (an MLP) maps those vectors to the width of the language model.
3. The projected image tokens are placed in the context next to the text tokens, and the LLM processes everything with ordinary attention. The question *"What breed is this dog?"* can attend directly to the patch tokens that show the dog.

> 📘 **Definition: Vision-language model (VLM).** A language model whose input sequence can include image tokens produced by a vision encoder and projector, trained on images paired with text. Plain English: an LLM with eyes; it reads pictures as an extra kind of token.

> 📘 **Definition: Multimodal.** Able to take in (or produce) more than one kind of data: text, images, audio, video. Plain English: not just words.

The classic ViT cuts a 224×224 image into 16×16-pixel patches:

```math
\left(\tfrac{224}{16}\right)^2 = 14^2 = 196 \text{ patches}, \qquad \text{each } 16\times16\times3 = 768 \text{ numbers (red, green, blue)}
```

## Step 4: what an image costs in tokens

Anthropic's vision documentation lists image costs that match one simple rule: **one token per 28×28-pixel square** (rounding up on each side):

```math
\text{tokens} \approx \left\lceil \tfrac{w}{28} \right\rceil \times \left\lceil \tfrac{h}{28} \right\rceil
```

| Image | Calculation | Tokens |
|---|---|--:|
| 200×200 px | $8 \times 8$ | 64 |
| 1000×1000 px | $36 \times 36$ | 1,296 |
| 1920×1080 px, shrunk to 1456×819 (standard tier) | $52 \times 30$ | 1,560 |

Big images are shrunk first: on the standard tier to at most 1,568 px on the long edge and 1,568 tokens; on Claude 4.7 and later, to at most 2,576 px and 4,784 tokens. So a screenshot costs about as much as a page of text. The small open model in [notebook 03](notebooks/03_agents_real_world.ipynb), SmolVLM-256M, turns one photo into 13 tiles × 64 tokens = 832 image tokens.

## Step 5: reading PDFs

A PDF can hold real text, scanned images of text, tables and charts. Frontier systems read a PDF in two ways **at once**:

1. **Extract the text** of each page (exact characters, cheap to search).
2. **Render each page as an image** and read it like any picture, so charts, layouts, handwriting and scanned pages still make sense.

Anthropic's PDF documentation gives roughly 1,500–3,000 text tokens per page plus at most 1,568 image tokens per page. So for a 20-page report at about 2,000 text tokens per page:

```math
20 \times (2{,}000 + 1{,}568) = 71{,}360 \text{ tokens}
```

That's about 7% of a 1M window. That's why an agent with a 300-page manual should *search* it ([Example 3](05-example-3-context-and-the-context-window.md)) rather than load every page.

> 📘 **Definition: OCR (optical character recognition).** Turning pictures of text into characters. Older pipelines ran a separate OCR program; a VLM effectively does OCR itself while reading the page image. Plain English: reading text out of a picture.

## Step 6: from seeing to acting on a screen

Once a model reads screenshots, it can operate a computer: the harness sends a screenshot, the model replies with a tool call such as `click(x=412, y=230)` or `type("hello")`, the harness performs it and sends a new screenshot. This is **computer use**: the agent loop of [Example 2](04-example-2-the-agent-loop.md), with pixels as the observation.

> 📘 **Definition: Computer use.** An agent whose tools are mouse and keyboard actions and whose observations are screenshots, letting it use ordinary apps and websites. Plain English: the model looks at the screen and clicks, like a person.

## Verification

| Quantity | By hand | Notebook |
|---|---|---|
| patch embeddings TL, TR, BL, BR | (0.5, 1), (1, 0), (0, 0), (0.5, 0) | 01 ✓ |
| ViT patches, numbers per patch | 196, 768 | 01 ✓ |
| tokens for 200² / 1000² / 1456×819 images | 64 / 1,296 / 1,560 | 01 ✓ |
| 20-page PDF | 71,360 | 01 ✓ |
| SmolVLM image tokens | 832 | 03 (measured) |

## The formula behind it

Patch tokens: $e_i = W\,\text{vec}(P_i) + b + p_i$ for patch $P_i$ with position embedding $p_i$; a $w\times h$ image with $s\times s$ patches gives $\lceil w/s\rceil\lceil h/s\rceil$ tokens.

## Why this won't always work

- Shrinking a big image loses detail: tiny text in a huge screenshot may become unreadable. Crop or zoom first.
- Counting objects, reading exact positions, and fine spatial reasoning are still weaker than reading text.
- So far everything *comes in*. To *make* a file, a chart or a picture, the model needs another trick: [Example 5](07-example-5-making-files-and-media.md).

**Try it yourself:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/03_agents_real_world.ipynb) runs a real vision-language model on photos, a chart and a PDF page, on a CPU.

---

[⬅ Example 3: context](05-example-3-context-and-the-context-window.md) · [Agents home](README.md) · [Next: Example 5, making files and media ➡](07-example-5-making-files-and-media.md)
