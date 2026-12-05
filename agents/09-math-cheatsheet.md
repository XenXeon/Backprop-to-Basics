# 09 · Math cheat-sheet

> Every formula from the agent lessons on one page, each with the example where it first appears.

[⬅ Example 6: skills, sub-agents and MCP](08-example-6-skills-subagents-and-mcp.md) · [Agents home](README.md) · [Next: How computers run agents ➡](10-how-computers-run-agents.md)

---

## Tool calling ([Example 1](03-example-1-tool-calling.md))

**Guessing $m$ digits**, each right with probability $q$:

```math
P(\text{all right}) = q^{m} \qquad (0.9^7 \approx 0.478)
```

**Softmax** over logits $z$:

```math
p_v = \frac{e^{z_v}}{\sum_u e^{z_u}}
```

**Constrained decoding** with mask $m_v \in \lbrace 0, 1\rbrace$:

```math
p'_v = \frac{m_v\, e^{z_v}}{\sum_u m_u\, e^{z_u}} \qquad \text{logits } (2,1,0,0),\ \text{mask } (0,1,1,0) \Rightarrow (0,\ 0.731,\ 0.269,\ 0)
```

## The agent loop ([Example 2](04-example-2-the-agent-loop.md))

**Context growth:** call $k$ reads $C_k$, writes $o_k$, gets a result of $r_k$ tokens:

```math
C_{k+1} = C_k + o_k + r_k, \qquad \text{total input} = \sum_k C_k \qquad (1050+1200+2550+2900 = 7700)
```

**Prompt caching** (cached tokens cost a fraction $c$ of fresh ones):

```math
\text{effective input} = \underbrace{\textstyle\sum_k C_k - \sum_{k<K} C_k}_{\text{fresh}} + c\underbrace{\textstyle\sum_{k<K} C_k}_{\text{cached}} \qquad (2900 + 0.1\times4800 = 3380)
```

**Reliability** of $n$ independent steps, each with success $p$, tried up to $a$ times:

```math
P(\text{success}) = \left(1-(1-p)^{a}\right)^{n} \qquad (a=1: 0.95^{20}\approx0.358;\ \ a=2: 0.9975^{20}\approx0.951)
```

## Context ([Example 3](05-example-3-context-and-the-context-window.md))

**Progressive disclosure** with $S$ skills, metadata $m$ tokens, body $b$ tokens, $u$ skills used:

```math
\text{all loaded: } S\,b \qquad \text{vs} \qquad S\,m + u\,b \qquad (250{,}000 \text{ vs } 15{,}000)
```

**Cosine similarity** for retrieval:

```math
\cos(q,d) = \frac{q\cdot d}{\lVert q\rVert\,\lVert d\rVert} \qquad q=(0.6,0.8),\ d_C=(0.8,0.6) \Rightarrow 0.96
```

**KV-cache size** per token ($L$ layers, $n_{kv}$ key/value heads of width $d_h$, $b$ bytes per number):

```math
2\,L\,n_{kv}\,d_h\,b \qquad (\text{GPT-2 shape: } 36{,}864 \text{ B; at } 10^6 \text{ tokens} \approx 36.9 \text{ GB})
```

## Images and PDFs ([Example 4](06-example-4-seeing-images-and-pdfs.md))

**Patch embedding** of patch $P_i$ with position embedding $p_i$:

```math
e_i = W\,\text{vec}(P_i) + b + p_i \qquad W x_{TL} = (0.5,\ 1)
```

**Patch count** for a $w\times h$ image with $s\times s$ patches:

```math
\left\lceil \tfrac{w}{s}\right\rceil \left\lceil \tfrac{h}{s}\right\rceil \qquad (224^2,\ s=16: 196;\quad 1000^2,\ s=28: 1296)
```

**PDF budget** for $P$ pages with $t$ text tokens and $v$ image tokens per page:

```math
P\,(t+v) \qquad 20\times(2000+1568) = 71{,}360
```

## Making media ([Example 5](07-example-5-making-files-and-media.md))

**Diffusion, forward:**

```math
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon \qquad (\bar\alpha=0.64,\ x_0=2,\ \varepsilon=1 \Rightarrow 2.2)
```

**Diffusion, clean estimate:**

```math
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon}{\sqrt{\bar\alpha_t}} \qquad (\Rightarrow 2)
```

**Training loss:**

```math
\mathcal L = \lVert \varepsilon - \hat\varepsilon_\theta(x_t, t, c)\rVert^2
```

**Classifier-free guidance:**

```math
\hat\varepsilon = \hat\varepsilon_u + w\,(\hat\varepsilon_c - \hat\varepsilon_u) \qquad (0.5 + 3\times0.5 = 2)
```

**Codebook token** (vector quantisation):

```math
\text{token}(x) = \arg\min_j \lVert x - c_j\rVert^2
```

## Scaling up ([Example 6](08-example-6-skills-subagents-and-mcp.md))

```math
\text{integrations: } N\,M \ \text{(no standard)} \quad\text{vs}\quad N+M \ \text{(MCP)} \qquad (10\times20 = 200 \text{ vs } 30)
```

```math
\text{sub-agents: largest context} \approx D, \qquad \text{orchestrator reads} \approx k\,s \qquad (30{,}000;\ 10\times1000)
```

## Running agents ([lesson 10](10-how-computers-run-agents.md))

**Cost:**

```math
\text{cost} = n_{\text{in}}\,\pi_{\text{in}} + n_{\text{cached}}\,\pi_{\text{cache}} + n_{\text{out}}\,\pi_{\text{out}}
```

**Time per step:**

```math
t_{\text{step}} \approx \frac{n_{\text{prefill}}}{\text{prefill speed}} + \frac{n_{\text{out}}}{\text{decode speed}} + t_{\text{tool}}
```

**Best of $k$ vs all of $k$:**

```math
\text{pass@}k = 1-(1-p)^k, \qquad \text{pass}^k = p^k \qquad (p=0.4,\ k=3:\ 0.784 \text{ vs } 0.064)
```

---

[⬅ Example 6: skills, sub-agents and MCP](08-example-6-skills-subagents-and-mcp.md) · [Agents home](README.md) · [Next: How computers run agents ➡](10-how-computers-run-agents.md)
