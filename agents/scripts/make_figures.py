"""
Regenerate every figure and animation used in the Agentic AI lessons.

    python agents/scripts/make_figures.py                     # from the repository root
    python agents/scripts/make_figures.py fig_agent_loop_gif  # just one figure

All output goes to agents/images/. The pictures use exactly the same numbers
as the hand-worked examples in the lessons.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "images"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- style ----
ORANGE = "#E4572E"
BLUE = "#2E86AB"
GREEN = "#3BB273"
PURPLE = "#7B4B94"
YELLOW = "#F3C969"
GREY = "#8D99AE"
LIGHT = "#F3E9C6"
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def save_gif(anim, name, fps=10, dpi=75):
    anim.save(OUT / name, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(anim._fig)
    print("wrote", name)


def softmax(z):
    z = np.asarray(z, float)
    e = np.exp(z - z.max())
    return e / e.sum()


def box(ax, x, y, w, h, text, color, fontsize=10, alpha=0.9, textcolor="k", lw=1.2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=color, ec="k", lw=lw, alpha=alpha, ls=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=textcolor)


def arrow(ax, x0, y0, x1, y1, color="k", lw=1.5, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=ms, color=color, lw=lw, **kw))


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")


# The worked example of lesson 04: context size (tokens) at the start of each model call,
# and what the model wrote at that step.
TRACE = [
    ("list_files()", "[north.txt, south.txt, east.txt]", 1050, 50, 100),
    ("read_file × 3 (in parallel)", "three reports, 400 tokens each", 1200, 150, 1200),
    ("write_file('summary.md', …)", "wrote 312 characters", 2550, 300, 50),
    ("final answer", "—", 2900, 100, 0),
]


# ================================================================ lesson 01 ==
def fig_llm_vs_agent():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
    a = axes[0]; blank(a, (0, 10), (0, 6))
    a.set_title("A plain LLM (2022): text in → text out, once")
    box(a, 0.3, 2.3, 2.6, 1.4, "your\nprompt", LIGHT)
    box(a, 3.7, 2.1, 2.6, 1.8, "LLM\n(frozen\nweights)", BLUE, textcolor="white")
    box(a, 7.1, 2.3, 2.6, 1.4, "one\nanswer", LIGHT)
    arrow(a, 2.95, 3.0, 3.65, 3.0); arrow(a, 6.35, 3.0, 7.05, 3.0)
    a.text(5, 0.9, "knows only what's in its weights and the prompt;\ncan't look anything up, run code or save a file",
           ha="center", fontsize=9, color=GREY)
    b = axes[1]; blank(b, (0, 16), (0, 6))
    b.set_title("An agent (today): the same kind of model, in a loop, with tools")
    box(b, 0.2, 2.3, 2.3, 1.4, "your\ntask", LIGHT)
    box(b, 3.4, 0.4, 8.2, 5.2, "", "#EEF5F9", alpha=1, ls="--")
    b.text(7.5, 5.25, "HARNESS (the program around the model)", ha="center", fontsize=9, fontweight="bold")
    box(b, 3.9, 2.1, 2.6, 1.8, "LLM", BLUE, textcolor="white", fontsize=12)
    box(b, 8.4, 3.4, 2.8, 1.3, "CONTEXT\nsystem prompt, tools,\nskills, history", YELLOW, fontsize=8)
    box(b, 8.4, 1.0, 2.8, 1.5, "TOOLS\nfiles · code · web\nimages · PDFs · apps", GREEN, fontsize=8)
    arrow(b, 6.55, 3.4, 8.35, 4.0, color=BLUE)
    b.text(7.3, 4.05, "reads", fontsize=8, color=BLUE)
    arrow(b, 6.55, 2.6, 8.35, 1.8, color=ORANGE)
    b.text(6.85, 1.75, "tool call", fontsize=8, color=ORANGE)
    arrow(b, 9.8, 2.55, 9.8, 3.35, color=GREEN)
    b.text(9.9, 2.85, "result", fontsize=8, color=GREEN)
    arrow(b, 2.55, 3.0, 3.85, 3.0)
    box(b, 12.4, 2.3, 3.4, 1.4, "files, answers,\nimages, actions", LIGHT)
    arrow(b, 11.65, 3.0, 12.35, 3.0)
    b.text(7.5, 0.0, "loop: think → act → observe → repeat until done", ha="center", fontsize=9, color=GREY)
    fig.tight_layout()
    save(fig, "01_llm_vs_agent.png")


def fig_agent_loop_gif():
    stages = [("THINK", "model reads the context\nand decides what to do", BLUE),
              ("ACT", "it writes a tool call;\nthe harness runs it", ORANGE),
              ("OBSERVE", "the result is appended\nto the context", GREEN)]
    pos = [(5, 7.6), (8.3, 2.6), (1.7, 2.6)]
    frames = []
    for k, (call, result, ctx, out, res) in enumerate(TRACE):
        for s in range(3 if k < 3 else 1):
            frames += [(k, s)] * 6
    frames += [(4, 0)] * 12

    fig = plt.figure(figsize=(11, 5.6))
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0]); bx = fig.add_axes([0.70, 0.13, 0.26, 0.72])

    def draw(i):
        k, s = frames[i]
        ax.clear(); blank(ax, (0, 10), (-1.2, 10.4)); ax.set_aspect("equal")
        for j, ((name, desc, c), (x, y)) in enumerate(zip(stages, pos)):
            active = (k < 4 and j == s)
            ax.add_patch(plt.Circle((x, y), 1.45, fc=c if active else "white", ec=c, lw=3))
            ax.text(x, y + 0.25, name, ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if active else c)
            ax.text(x, y - 1.6, desc, ha="center", va="top", fontsize=8.5)
        arrow(ax, 6.3, 7.0, 7.7, 4.0, lw=2, color=GREY)
        arrow(ax, 6.8, 2.6, 3.2, 2.6, lw=2, color=GREY)
        arrow(ax, 2.3, 4.0, 3.7, 7.0, lw=2, color=GREY)
        if k < 4:
            call, result, *_ = TRACE[k]
            ax.text(5, 9.75, f"step {k + 1}:  {call}", ha="center", fontsize=11, fontweight="bold")
            if s >= 2 and k < 3:
                ax.text(5, 5.0, f"result: {result}", ha="center", fontsize=9, color=GREEN,
                        bbox=dict(fc="white", ec=GREEN))
        else:
            ax.text(5, 9.75, "done: summary.md saved, answer given", ha="center", fontsize=11,
                    fontweight="bold", color=GREEN)
        bx.clear()
        kk = min(k, 3)
        sizes = [t[2] for t in TRACE]
        cols = [YELLOW if j <= kk else "#eeeeee" for j in range(4)]
        bx.bar(range(1, 5), sizes, color=cols, edgecolor="k")
        for j, v in enumerate(sizes):
            if j <= kk:
                bx.text(j + 1, v + 60, f"{v:,}", ha="center", fontsize=8)
        bx.set_ylim(0, 3400); bx.set_xticks(range(1, 5))
        bx.set_xlabel("model call"); bx.set_ylabel("tokens in context")
        bx.set_title("context grows each step", fontsize=10)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    save_gif(anim, "01_agent_loop.gif", fps=6)


# ================================================================ lesson 03 ==
def fig_tool_call_flow():
    fig, ax = plt.subplots(figsize=(12, 6.2)); blank(ax, (0, 12), (0, 10.5))
    lanes = [("user", 1.2, GREY), ("model", 4.4, BLUE), ("harness", 7.6, PURPLE), ("calculator", 10.6, GREEN)]
    for name, x, c in lanes:
        box(ax, x - 0.9, 9.4, 1.8, 0.8, name, c, textcolor="white", fontsize=10)
        ax.plot([x, x], [0.3, 9.35], color=c, ls=":", lw=1.2)
    msgs = [
        (1.2, 4.4, 8.7, "What is 4729 × 863?", "k"),
        (4.4, 7.6, 7.5, '<tool_call>{"name": "calculator",\n "arguments": {"expression": "4729*863"}}', ORANGE),
        (7.6, 10.6, 6.1, "eval('4729*863')", PURPLE),
        (10.6, 7.6, 5.0, "4081127", GREEN),
        (7.6, 4.4, 3.9, "tool result: 4081127\n(appended to the context)", GREEN),
        (4.4, 1.2, 2.5, "4729 × 863 = 4,081,127", "k"),
    ]
    for x0, x1, y, text, c in msgs:
        arrow(ax, x0, y, x1, y, color=c, lw=1.8)
        ax.text((x0 + x1) / 2, y + 0.15, text, ha="center", va="bottom", fontsize=8.5, color=c)
    ax.text(4.4, 0.6, "the model only ever writes text;\nit never runs anything itself", ha="center", fontsize=9, color=BLUE,
            bbox=dict(fc="white", ec="none"))
    ax.text(7.6, 0.6, "the harness parses the call,\nchecks it, runs it", ha="center", fontsize=9, color=PURPLE,
            bbox=dict(fc="white", ec="none"))
    save(fig, "03_tool_call_flow.png")


def fig_constrained_decoding():
    toks = ["Hello", '"', "}", ","]
    z = np.array([2.0, 1.0, 0.0, 0.0])
    p = softmax(z)
    mask = np.array([0, 1, 1, 0], bool)
    pm = np.where(mask, np.exp(z), 0); pm /= pm.sum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, probs, title in [(axes[0], p, "free decoding: invalid JSON is likely"),
                            (axes[1], pm, "constrained: only tokens the grammar allows")]:
        cols = [GREEN if m else ORANGE for m in mask]
        a.bar(toks, probs, color=cols, edgecolor="k")
        for i, v in enumerate(probs):
            a.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
        a.set_title(title); a.set_ylim(0, 0.85)
    axes[0].set_ylabel("probability of next token")
    axes[0].text(1.5, 0.72, 'after  {"name": "calculator", "arguments": {"expression": "4729*863"\n'
                 'only  "  or  }  keeps the JSON valid (green)', ha="center", fontsize=8.5, color=GREY)
    fig.tight_layout()
    save(fig, "03_constrained_decoding.png")


# ================================================================ lesson 04 ==
def fig_context_and_reliability():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    a = axes[0]
    base = 1050
    sys_part = [1000] * 4
    task = [50] * 4
    hist = [t[2] - 1050 for t in TRACE]
    x = np.arange(1, 5)
    a.bar(x, sys_part, color=PURPLE, edgecolor="k", label="system prompt + tool definitions (1,000)")
    a.bar(x, task, bottom=sys_part, color=GREY, edgecolor="k", label="your task (50)")
    a.bar(x, hist, bottom=np.add(sys_part, task), color=YELLOW, edgecolor="k", label="earlier calls + results")
    for i, t in enumerate(TRACE):
        a.text(i + 1, t[2] + 50, f"{t[2]:,}", ha="center", fontsize=9)
    a.set_xticks(x, ["call 1", "call 2", "call 3", "call 4"]); a.set_ylim(0, 3500)
    a.set_ylabel("input tokens the model reads"); a.legend(fontsize=8, loc="upper left")
    a.set_title(f"Every call re-reads everything: {sum(t[2] for t in TRACE):,} input tokens in total")
    b = axes[1]
    n = np.arange(1, 51)
    for p, c in [(0.99, GREEN), (0.95, BLUE), (0.90, ORANGE)]:
        b.plot(n, p ** n, color=c, lw=2, label=f"each step right with p = {p}")
    b.plot(n, (1 - 0.05 ** 2) ** n, color=BLUE, ls="--", lw=2, label="p = 0.95, but check & retry once")
    b.scatter([20, 20], [0.95 ** 20, (1 - 0.05 ** 2) ** 20], color="k", zorder=5)
    b.annotate("0.358", (20, 0.95 ** 20), xytext=(24, 0.25), arrowprops=dict(arrowstyle="->"))
    b.annotate("0.951", (20, 0.9975 ** 20), xytext=(24, 0.80), arrowprops=dict(arrowstyle="->"))
    b.set_xlabel("number of steps n"); b.set_ylabel("P(whole task succeeds) = pⁿ")
    b.set_title("Small errors compound over long tasks"); b.legend(fontsize=8, loc="center right"); b.set_ylim(0, 1.03)
    fig.tight_layout()
    save(fig, "04_context_and_reliability.png")


# ================================================================ lesson 05 ==
def fig_context_budget():
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2), gridspec_kw={"height_ratios": [1, 1.1]})
    a = axes[0]
    parts = [("system prompt", 3000, PURPLE), ("20 tool definitions", 6000, GREEN),
             ("50 skill descriptions", 5000, BLUE), ("memory file", 2000, GREY),
             ("conversation + tool results", 600_000, YELLOW), ("free", 384_000, "#f2f2f2")]
    left = 0
    for name, v, c in parts:
        a.barh(0, v, left=left, color=c, edgecolor="k")
        left += v
    a.set_xlim(0, 1_000_000); a.set_yticks([])
    a.set_xticks([0, 200_000, 400_000, 600_000, 800_000, 1_000_000], ["0", "200K", "400K", "600K", "800K", "1M"])
    a.set_title("What fills a 1M-token context window (one long session)")
    a.annotate("the fixed part: 16,000 tokens\n(system, tools, skill list, memory)", (8000, 0.4), xytext=(60_000, 0.75),
               fontsize=9, arrowprops=dict(arrowstyle="->"), annotation_clip=False)
    a.text(316_000, 0, "conversation + tool results: 600,000", ha="center", va="center", fontsize=9)
    a.text(808_000, 0, "free: 384,000", ha="center", va="center", fontsize=9)
    a.set_ylim(-0.5, 0.9)
    b = axes[1]
    b.barh([1, 0], [250_000, 15_000], color=[ORANGE, GREEN], edgecolor="k")
    b.set_yticks([1, 0], ["load all 50 skills in full\n(50 × 5,000)", "progressive disclosure\n(50 × 100 + 2 × 5,000)"])
    b.text(252_000, 1, "250,000 tokens", va="center", fontsize=9)
    b.text(17_000, 0, "15,000 tokens", va="center", fontsize=9)
    b.set_xlim(0, 330_000); b.set_xlabel("tokens used by skills")
    b.set_title("Skills: only the short descriptions stay loaded; a skill's body loads when it's needed")
    fig.tight_layout()
    save(fig, "05_context_budget.png")


def fig_retrieval():
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    t = np.linspace(0, np.pi / 2, 100)
    ax.plot(np.cos(t), np.sin(t), color=GREY, lw=0.8)
    vecs = [("q: \"refund policy\nfor damaged items\"", (0.6, 0.8), ORANGE),
            ("A: shipping times", (1, 0), BLUE), ("B: returns overview", (0, 1), BLUE),
            ("C: damaged-item refunds", (0.8, 0.6), GREEN)]
    for name, v, c in vecs:
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
    ax.text(0.40, 0.93, vecs[0][0], color=ORANGE, fontsize=9, ha="right")
    ax.text(1.02, 0.03, "A  cos = 0.60", color=BLUE, fontsize=9)
    ax.text(0.03, 1.03, "B  cos = 0.80", color=BLUE, fontsize=9)
    ax.text(0.82, 0.62, "C  cos = 0.96  ← retrieved", color=GREEN, fontsize=9)
    ax.set_xlim(-0.05, 1.5); ax.set_ylim(-0.05, 1.2); ax.set_aspect("equal")
    ax.set_xlabel("embedding dimension 1"); ax.set_ylabel("embedding dimension 2")
    ax.set_title("Retrieval: fetch the document whose\nembedding points the same way as the question")
    save(fig, "05_retrieval.png")


# ================================================================ lesson 06 ==
IMG = np.array([[1, 0, 1, 1], [1, 0, 1, 1], [0, 0, 0, 1], [0, 0, 1, 0]])
W_PATCH = np.array([[0.25] * 4, [0.5, -0.5, 0.5, -0.5]])


def fig_image_patches():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.4, 1.1]})
    a = axes[0]
    a.imshow(IMG, cmap="gray_r", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            a.text(j, i, str(IMG[i, j]), ha="center", va="center", color=ORANGE, fontsize=12)
    a.axhline(1.5, color=BLUE, lw=3); a.axvline(1.5, color=BLUE, lw=3)
    a.set_xticks([]); a.set_yticks([]); a.set_title("4×4 image, cut into 2×2 patches")
    for (r, c), n in zip([(0, 0), (0, 2), (2, 0), (2, 2)], ["TL", "TR", "BL", "BR"]):
        a.text(c + 0.5, r + 0.5, n, ha="center", va="center", fontsize=10, color=BLUE, fontweight="bold",
               bbox=dict(fc="white", ec=BLUE, boxstyle="round,pad=0.2"))
    b = axes[1]; blank(b, (0, 10), (0, 10)); b.set_title("flatten each patch → multiply by W")
    rows = []
    for (r, c), n in zip([(0, 0), (0, 2), (2, 0), (2, 2)], ["TL", "TR", "BL", "BR"]):
        v = IMG[r:r + 2, c:c + 2].reshape(-1)
        rows.append((n, v, W_PATCH @ v))
    for k, (n, v, e) in enumerate(rows):
        y = 8.3 - k * 2.1
        b.text(0.2, y, f"{n}: ({', '.join(map(str, v))})", fontsize=11, va="center", family="monospace")
        arrow(b, 4.9, y, 6.0, y)
        b.text(6.2, y, f"({e[0]:g}, {e[1]:g})", fontsize=11, va="center", family="monospace", color=GREEN)
    b.text(5, 0.3, "W row 1 = (¼, ¼, ¼, ¼): brightness\nW row 2 = (½, −½, ½, −½): left minus right (vertical edge)",
           ha="center", fontsize=8.5, color=GREY)
    c = axes[2]
    for n, v, e in rows:
        c.scatter(*e, s=120, color=GREEN, edgecolor="k", zorder=3)
        c.annotate(n, e, xytext=(8, 6), textcoords="offset points", fontsize=11)
    c.set_xlim(-0.2, 1.3); c.set_ylim(-0.3, 1.3)
    c.set_xlabel("brightness"); c.set_ylabel("vertical-edge strength")
    c.set_title("4 patch tokens, ready for the transformer")
    fig.tight_layout()
    save(fig, "06_image_patches.png")


def fig_vlm_pipeline():
    fig, ax = plt.subplots(figsize=(13, 4.0)); blank(ax, (0, 16), (0, 5))
    box(ax, 0.2, 1.5, 2.2, 2.0, "image\n1000×1000 px", LIGHT)
    box(ax, 3.0, 1.5, 2.4, 2.0, "cut into\npatches\n(e.g. 28×28 px)", YELLOW, fontsize=9)
    box(ax, 6.0, 1.5, 2.4, 2.0, "vision\nencoder\n(a transformer)", BLUE, textcolor="white", fontsize=9)
    box(ax, 9.0, 1.5, 2.2, 2.0, "projector\n(a small MLP)", PURPLE, textcolor="white", fontsize=9)
    box(ax, 11.8, 0.6, 4.0, 3.8, "", "#EEF5F9", alpha=1)
    ax.text(13.8, 4.05, "the LLM's context", ha="center", fontsize=9, fontweight="bold")
    for i in range(7):
        ax.add_patch(plt.Rectangle((12.05 + i * 0.52, 2.55), 0.45, 0.6, fc=ORANGE, ec="k"))
    ax.text(13.8, 2.2, "1,296 image tokens", ha="center", fontsize=8.5)
    for i in range(7):
        ax.add_patch(plt.Rectangle((12.05 + i * 0.52, 1.0), 0.45, 0.6, fc=GREY, ec="k"))
    ax.text(13.8, 0.7, '"What breed is this dog?"', ha="center", fontsize=8.5)
    for x0, x1 in [(2.45, 2.95), (5.45, 5.95), (8.45, 8.95), (11.25, 11.75)]:
        arrow(ax, x0, 2.5, x1, 2.5)
    ax.text(8, 0.2, "after the projector, image patches are just more vectors in the residual stream: "
            "attention reads them like word tokens", ha="center", fontsize=9, color=GREY)
    save(fig, "06_vlm_pipeline.png")


# ================================================================ lesson 07 ==
def _smiley(n=16):
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    img = ((x ** 2 + y ** 2) < 0.9).astype(float) * 0.35
    img[((x + 0.35) ** 2 + (y + 0.3) ** 2) < 0.025] = 1
    img[((x - 0.35) ** 2 + (y + 0.3) ** 2) < 0.025] = 1
    r = np.sqrt(x ** 2 + (y + 0.05) ** 2)
    img[(np.abs(r - 0.5) < 0.09) & (y > 0.1)] = 1
    return img * 2 - 1


def fig_diffusion_gif():
    rng = np.random.default_rng(0)
    x0 = _smiley()
    eps = rng.standard_normal(x0.shape)
    T = 40
    abar = np.cos(np.linspace(0, 1, T + 1) * np.pi / 2) ** 2
    abar = np.clip(abar, 1e-4, 1)
    frames = list(range(T, -1, -1)) + [0] * 8
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))

    def draw(i):
        t = frames[i]
        xt = np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps
        for a in axes:
            a.clear(); a.set_xticks([]); a.set_yticks([])
        axes[0].imshow(xt, cmap="magma", vmin=-2.5, vmax=2.5)
        axes[0].set_title(f"x_t at step t = {t}", fontsize=10)
        axes[1].bar(["signal\n√ᾱ", "noise\n√(1−ᾱ)"], [np.sqrt(abar[t]), np.sqrt(1 - abar[t])], color=[GREEN, GREY],
                    edgecolor="k")
        axes[1].set_ylim(0, 1.05); axes[1].set_yticks([0, 0.5, 1])
        axes[1].set_title("how much of each is left", fontsize=10)
        fig.suptitle("Diffusion: generation removes noise a little at a time", fontsize=11, fontweight="bold")
        fig.subplots_adjust(top=0.80)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    save_gif(anim, "07_diffusion.gif", fps=8)


def fig_diffusion_1d():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axhline(0, color="k", lw=1)
    pts = [(2.0, "clean value\nx₀ = 2", GREEN), (1.6, "√0.64·x₀\n= 1.6", BLUE), (2.2, "noisy\nx_t = 2.2", ORANGE)]
    for x, lab, c in pts:
        ax.scatter([x], [0], s=120, color=c, edgecolor="k", zorder=3)
        ax.text(x, 0.12 if x != 1.6 else -0.45, lab, ha="center", fontsize=9, color=c)
    arrow(ax, 1.6, -0.08, 2.2, -0.08, color=GREY, lw=1.5)
    ax.text(1.9, -0.25, "+ √0.36·ε = 0.6", ha="center", fontsize=8.5, color=GREY)
    arrow(ax, 2.2, 0.3, 2.0, 0.3, color=PURPLE, lw=1.5)
    ax.text(2.25, 0.42, "denoiser predicts ε̂ = 1 → x̂₀ = (2.2 − 0.6)/0.8 = 2", fontsize=8.5, color=PURPLE)
    ax.set_xlim(1.4, 3.1); ax.set_ylim(-0.6, 0.65); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("One noising step and its reversal, by hand (ᾱ = 0.64, ε = 1)")
    save(fig, "07_diffusion_1d.png")


# ================================================================ lesson 08 ==
def fig_mcp_nxm():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    apps = ["Claude app", "IDE", "your agent"]
    svcs = ["GitHub", "Drive", "database", "Slack"]
    for a, title, hub in [(axes[0], "without a standard: every app × every service\n3 × 4 = 12 custom integrations", False),
                          (axes[1], "with MCP: each side implements the protocol once\n3 + 4 = 7 implementations", True)]:
        blank(a, (0, 10), (0, 6)); a.set_title(title, fontsize=11)
        ay = [4.8, 3.0, 1.2]; sy = [5.2, 3.8, 2.4, 1.0]
        for n, y in zip(apps, ay):
            box(a, 0.2, y - 0.4, 2.3, 0.8, n, BLUE, textcolor="white", fontsize=9)
        for n, y in zip(svcs, sy):
            box(a, 7.5, y - 0.4, 2.3, 0.8, n, GREEN, textcolor="white", fontsize=9)
        if not hub:
            for y0 in ay:
                for y1 in sy:
                    a.plot([2.5, 7.5], [y0, y1], color=GREY, lw=1)
        else:
            box(a, 4.2, 2.5, 1.6, 1.0, "MCP", ORANGE, textcolor="white", fontsize=11)
            for y0 in ay:
                a.plot([2.5, 4.2], [y0, 3.0], color=GREY, lw=1.5)
            for y1 in sy:
                a.plot([5.8, 7.5], [3.0, y1], color=GREY, lw=1.5)
    fig.tight_layout()
    save(fig, "08_mcp_nxm.png")


def fig_subagents():
    fig, ax = plt.subplots(figsize=(12, 5.0)); blank(ax, (0, 16), (0, 7))
    box(ax, 5.5, 5.3, 5.0, 1.3, "orchestrator agent\nits context: task + 10 summaries ≈ 10,000 tokens", BLUE,
        textcolor="white", fontsize=9)
    for i in range(10):
        x = 0.25 + i * 1.57
        box(ax, x, 2.2, 1.4, 1.2, f"sub-\nagent {i + 1}", PURPLE, textcolor="white", fontsize=8)
        box(ax, x, 0.3, 1.4, 1.0, "reads\n30,000", YELLOW, fontsize=8)
        arrow(ax, 8, 5.25, x + 0.7, 3.45, color=GREY, lw=0.8, ms=8)
        arrow(ax, x + 0.7, 1.35, x + 0.7, 2.15, color=GREY, lw=0.8, ms=8)
    ax.text(8, 4.35, "each returns a ~1,000-token summary", ha="center", fontsize=9, color=PURPLE,
            bbox=dict(fc="white", ec="none"))
    ax.text(8, -0.25, "one agent reading everything: 10 × 30,000 = 300,000 tokens in one context;  "
            "split: no context holds more than 30,000", ha="center", fontsize=9, color=GREY)
    save(fig, "08_subagents.png")


# ================================================================ lesson 10 ==
def fig_step_latency():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    t = 0
    rows = [("prefill", BLUE), ("decode (writing)", ORANGE), ("tool runs", GREEN)]
    steps = [(0.4, 6, 1.0), (0.5, 10, 3.0), (0.6, 4, 0.5), (0.7, 12, 8.0), (0.8, 3, 0)]
    for k, (pre, dec, tool) in enumerate(steps):
        for lane, (dur, (name, c)) in enumerate(zip([pre, dec, tool], rows)):
            if dur:
                ax.barh(0, dur, left=t, color=c, edgecolor="k")
                t += dur
        ax.text(t - 0.2, 0.48, f"step {k + 1}", fontsize=8, ha="right", color=GREY)
    from matplotlib.patches import Patch
    ax.set_yticks([]); ax.set_xlabel("seconds"); ax.set_xlim(0, t + 0.5); ax.set_ylim(-0.6, 0.8)
    ax.legend(handles=[Patch(fc=c, ec="k", label=n) for n, c in rows], ncol=3, fontsize=9, loc="upper left",
              bbox_to_anchor=(0, 1.35))
    ax.set_title(f"Where an agent's time goes: 5 steps, {t:.0f} s; writing tokens dominates, prefill is cheap", pad=28)
    save(fig, "10_step_latency.png")


ALL = [fig_llm_vs_agent, fig_agent_loop_gif, fig_tool_call_flow, fig_constrained_decoding,
       fig_context_and_reliability, fig_context_budget, fig_retrieval, fig_image_patches, fig_vlm_pipeline,
       fig_diffusion_gif, fig_diffusion_1d, fig_mcp_nxm, fig_subagents, fig_step_latency]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for f in ALL:
        if not wanted or f.__name__ in wanted:
            f()
