# 07 · Example 5: how agents make files, charts, images and audio

> **Goal:** see why a model that writes text one token at a time can still deliver a spreadsheet, a slide deck or a picture: it writes **code** that makes the file, or it calls a **generator** built for that medium. We'll also run one step of image diffusion by hand.

[⬅ Example 4: images and PDFs](06-example-4-seeing-images-and-pdfs.md) · [Agents home](README.md) · [Next: Example 6, skills, sub-agents and MCP ➡](08-example-6-skills-subagents-and-mcp.md)

---

![Diffusion turns noise into an image a little at a time](images/07_diffusion.gif)

## Step 1: text files are easy, binary files are not

A Markdown summary, a CSV table or a Python script *is* text, so the model writes it directly and a `write_file` tool saves it ([Example 2](04-example-2-the-agent-loop.md)).

A chart image is different. An 800×600 PNG holds

```math
800 \times 600 \times 3 = 1{,}440{,}000 \text{ colour values}
```

Writing those out token by token would be absurdly long and error-prone. A Word or Excel file is a zip archive of XML files: binary, not something you can type. So the model does what a person does: **it writes a short program** that makes the file. Five lines of Python (under 100 tokens) draw the same chart:

```python
import matplotlib.pyplot as plt
months, sales = ["Jan", "Feb", "Mar"], [120, 95, 143]
plt.bar(months, sales, color="#2E86AB")
plt.title("Sales by month (thousands)")
plt.savefig("sales.png", dpi=100)
```

That's under 100 tokens instead of 1.44 million numbers. The same idea makes spreadsheets (`openpyxl`), documents (`python-docx`), slide decks (`python-pptx`) and PDFs.

> 📘 **Definition: Code execution tool.** A tool that runs code the model wrote (usually Python or shell commands) and returns its output and any files it created. Plain English: the model gets a computer to try things on.

> 📘 **Definition: Sandbox.** An isolated environment (a container or virtual machine) where code runs without access to anything it shouldn't touch: your other files, your passwords, the open internet. Plain English: a locked room for running untrusted code.

## Step 2: the loop makes it reliable

Code rarely works first time. The agent loop fixes that: run the code, read the error, fix it, run it again, then **look at the result**. A frontier model can open the chart it just made as an image ([Example 4](06-example-4-seeing-images-and-pdfs.md)) and check that the labels aren't overlapping. Knowing *how* to make a good Excel file or slide deck (which library, which pitfalls, the house style) is exactly what a **skill** packages up ([Example 6](08-example-6-skills-subagents-and-mcp.md)).

## Step 3: generating images by diffusion

Photographs and illustrations can't be drawn with a few lines of plotting code. They come from **image generators**, most often diffusion models. The agent calls them like any tool: `generate_image(prompt="a red fox in snow, watercolour")`.

> 📘 **Definition: Diffusion model.** A network trained to predict the noise that was added to an image. To generate, start from pure random noise and repeatedly subtract the predicted noise, so an image emerges over tens of steps. Plain English: learn to clean up noisy pictures, then "clean up" pure static into a brand-new picture.

**One noising step, by hand.** Treat one pixel as a single number, $x_0 = 2$. Training mixes it with random noise $\varepsilon$ using a noise level $\bar\alpha$ (between 0 and 1; small means very noisy):

```math
x_t = \sqrt{\bar\alpha}\,x_0 + \sqrt{1-\bar\alpha}\,\varepsilon
```

With $\bar\alpha = 0.64$ and $\varepsilon = 1$:

```math
x_t = \sqrt{0.64}\cdot 2 + \sqrt{0.36}\cdot 1 = 0.8\cdot 2 + 0.6 = 2.2
```

**And its reversal.** The network sees only $x_t = 2.2$ (and $t$) and predicts the noise, $\hat\varepsilon$. If it predicts perfectly, $\hat\varepsilon = 1$, we recover the clean value:

```math
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha}\,\hat\varepsilon}{\sqrt{\bar\alpha}} = \frac{2.2 - 0.6\cdot 1}{0.8} = 2
```

![One diffusion step and its reversal on a number line](images/07_diffusion_1d.png)

Generation repeats this from $\bar\alpha \approx 0$ (all noise) up to $\bar\alpha = 1$, taking a small step towards $\hat x_0$ each time, for every pixel at once. The animation at the top shows it.

**Following the prompt: guidance.** The network predicts the noise twice, with the text prompt ($\hat\varepsilon_{\text{cond}}$) and without it ($\hat\varepsilon_{\text{uncond}}$), then exaggerates the difference by a guidance weight $w$. With $\hat\varepsilon_{\text{uncond}} = 0.5$, $\hat\varepsilon_{\text{cond}} = 1$ and $w = 3$:

```math
\hat\varepsilon = \hat\varepsilon_{\text{uncond}} + w\,(\hat\varepsilon_{\text{cond}} - \hat\varepsilon_{\text{uncond}}) = 0.5 + 3\,(1 - 0.5) = 2
```

> 📘 **Definition: Classifier-free guidance.** Steering a diffusion model towards its prompt by combining predictions made with and without the prompt: $\hat\varepsilon = \hat\varepsilon_u + w(\hat\varepsilon_c - \hat\varepsilon_u)$, with $w > 1$. Plain English: "whatever the prompt changes, change it more."

**A second way: images as tokens.** Some models cut an image into patches and replace each patch by the nearest entry in a learned **codebook** of patch types, so an image becomes a sequence of codebook IDs that a transformer can *predict* like words. With patch vector $(0.9,\ 0.1)$ and codebook entries $c_1 = (1, 0)$, $c_2 = (0, 1)$, the squared distances are $0.01 + 0.01 = 0.02$ and $0.81 + 0.81 = 1.62$, so the patch becomes token 1.

## Step 4: audio and video

| Medium | How it's turned into tokens | Example |
|---|---|---|
| Speech in (listening) | audio → spectrogram or codec tokens → transformer | 10 s at 16,000 samples/s = 160,000 samples, but at 50 codec tokens/s only **500 tokens** |
| Speech out (talking) | text-to-speech model, or audio tokens decoded back to sound | |
| Video | a sequence of frames, each frame cut into patches | 10 s at 2 frames/s × 256 tokens per frame = 5,120 tokens |

> 📘 **Definition: Audio codec tokens.** A compressed sequence of discrete codes, typically a few dozen per second, from which audio can be reconstructed. Plain English: turning sound into a short "word" sequence so a transformer can read or write it.

## Step 5: how a frontier product puts it together

| Output | How it's made |
|---|---|
| Answers, explanations, code, Markdown, CSV | the model writes the text directly |
| Spreadsheets, documents, slides, PDFs, charts | the model writes code; the code-execution tool runs it in a sandbox and returns the file |
| Photos and illustrations | a call to an image-generation model (diffusion or image tokens) |
| Speech | a text-to-speech model, or a model that outputs audio tokens |
| Changes to the world (send an email, open a pull request) | a tool call to that service, usually through MCP ([Example 6](08-example-6-skills-subagents-and-mcp.md)) |

For example, Anthropic's current Claude models take **text and images in** and write **text out**; files such as `.xlsx` and `.pptx` come from code execution, guided by skills.

## Verification

| Quantity | By hand | Notebook 01 |
|---|---|---|
| raw colour values in an 800×600 PNG | 1,440,000 | ✓ |
| $x_t$, $\hat x_0$ | 2.2, 2.0 | ✓ |
| guided $\hat\varepsilon$ | 2.0 | ✓ |
| codebook distances | 0.02, 1.62 → token 1 | ✓ |
| audio samples / tokens for 10 s | 160,000 / 500 | ✓ |

## The formula behind it

Forward noising: $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$. Clean estimate: $\hat x_0 = \big(x_t - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon\big)/\sqrt{\bar\alpha_t}$. Training loss: $\lVert \varepsilon - \hat\varepsilon_\theta(x_t, t, \text{prompt}) \rVert^2$.

## Why this won't always work

- Code that runs isn't the same as a file that's *right*: wrong numbers make a beautiful wrong chart. Verification matters again.
- One agent with every tool, skill and service would overflow its own context. [Example 6](08-example-6-skills-subagents-and-mcp.md) shows how agents scale with skills, MCP and sub-agents, and how to keep all that power safe.

**Try it yourself:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/agents/notebooks/03_agents_real_world.ipynb) has a real agent write a chart and a Markdown report; [notebook 01](notebooks/01_agents_from_scratch.ipynb) runs diffusion on a tiny image.

---

[⬅ Example 4: images and PDFs](06-example-4-seeing-images-and-pdfs.md) · [Agents home](README.md) · [Next: Example 6, skills, sub-agents and MCP ➡](08-example-6-skills-subagents-and-mcp.md)
