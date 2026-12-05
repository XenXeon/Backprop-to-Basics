"""
Regenerate every figure and animation used in the LLM lessons.

    python llm/scripts/make_figures.py          # from the repository root
    python llm/scripts/make_figures.py fig_attention_by_hand   # just one figure

All output goes to llm/images/. The hand-worked examples use exactly the
same numbers as the lessons, so the pictures always match the math.
The GPT-2 probabilities below were produced by the pretrained GPT-2 small
model (see notebook 03, which recomputes them).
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


def box(ax, x, y, w, h, text, color, fontsize=10, alpha=0.9, textcolor="k", lw=1.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=color, ec="k", lw=lw, alpha=alpha)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            color=textcolor, wrap=True)


def arrow(ax, x0, y0, x1, y1, color="k", lw=1.5, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=ms, color=color, lw=lw, **kw))


# Real GPT-2 small predictions (greedy decoding from "The cat sat on the").
GPT2_STEPS = [
    ("The cat sat on the", [(" floor", .0764), (" bed", .0653), (" couch", .0541), (" ground", .0521), (" edge", .0478)]),
    ("The cat sat on the floor", [(",", .2614), (" and", .1218), (" of", .0865), (".", .0692), (" with", .0644)]),
    ("The cat sat on the floor,", [(" and", .0478), (" his", .0420), (" her", .0370), (" its", .0365), (" staring", .0343)]),
    ("The cat sat on the floor, and", [(" the", .1277), (" he", .0467), (" his", .0446), (" I", .0444), (" she", .0364)]),
    ("The cat sat on the floor, and the", [(" cat", .0799), (" dog", .0448), (" man", .0228), (" woman", .0201), (" girl", .0104)]),
]
# Top-8 GPT-2 logits after "The cat sat on the" (relative values; only differences matter).
GPT2_WORDS = ["floor", "bed", "couch", "ground", "edge", "bench", "table", "sofa"]
GPT2_LOGITS = np.array([-80.654, -80.811, -80.999, -81.037, -81.122, -81.536, -81.539, -81.629])


# ============================================================ lesson 01 ===
def fig_next_token_loop():
    """GIF: an LLM writes one token at a time (real GPT-2 probabilities)."""
    frames = []
    for prompt, top in GPT2_STEPS:
        frames += [(prompt, top, None)] * 6 + [(prompt, top, 0)] * 6
    fig, ax = plt.subplots(figsize=(8, 4.2))

    def draw(i):
        ax.clear()
        prompt, top, chosen = frames[i]
        words = [w.replace(" ", "␣") for w, _ in top][::-1]
        probs = [p for _, p in top][::-1]
        colors = [GREY] * 5
        if chosen is not None:
            colors[-1] = ORANGE
        ax.barh(words, probs, color=colors, edgecolor="k")
        for k, p in enumerate(probs):
            ax.text(p + 0.004, k, f"{p:.1%}", va="center", fontsize=10)
        ax.set_xlim(0, 0.32)
        ax.set_xlabel("probability of being the next token")
        shown = prompt + (top[0][0] if chosen is not None else "")
        ax.set_title(f"“{shown}█”", fontsize=12, loc="left")
        ax.text(0.315, 0.3, "GPT-2 small, greedy decoding:\npick the top token, append, repeat",
                ha="right", fontsize=9, color="#555")
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.16, top=0.9)
    anim = FuncAnimation(fig, draw, frames=len(frames))
    save_gif(anim, "01_next_token_loop.gif", fps=6)


def fig_llm_pipeline():
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12); ax.set_ylim(-0.2, 3.6); ax.axis("off")
    steps = [
        ("text\n“The cat sat”", LIGHT),
        ("tokens\n[The][ cat][ sat]", LIGHT),
        ("token IDs\n464, 3797, 3332", LIGHT),
        ("embeddings\n3 vectors\nof 768 numbers", YELLOW),
        ("transformer\nblock 1\n(attention + MLP)", "#9ED0E6"),
        ("⋯\nblock 12", "#9ED0E6"),
        ("logits\n50 257 scores\n(last position)", "#F4A28C"),
        ("softmax\n→ probabilities", "#F4A28C"),
        ("next token\n“ on”", GREEN),
    ]
    w, gap = 1.18, 0.14
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 1.0, w, 1.6, t, c, fontsize=9)
        if i < len(steps) - 1:
            arrow(ax, x + w, 1.8, x + w + gap, 1.8)
    ax.annotate("", xy=(0.7, 0.95), xytext=(11.3, 0.95),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, connectionstyle="arc3,rad=-0.08"))
    ax.text(6, -0.05, "append the new token to the text and run everything again (autoregressive loop)",
            ha="center", color=ORANGE, fontsize=10, fontweight="bold")
    ax.text(0.1, 3.3, "What happens inside an LLM for every single generated token", fontsize=13, fontweight="bold")
    save(fig, "01_llm_pipeline.png")


# ============================================================ lesson 03 ===
BIGRAM_TOKENS = ["<s>", "the", "cat", "dog", "sat", "ran", "."]


def bigram_table():
    corpus = ["the cat sat .", "the cat ran .", "the dog sat ."]
    idx = {w: i for i, w in enumerate(BIGRAM_TOKENS)}
    C = np.zeros((7, 7))
    for s in corpus:
        t = ["<s>"] + s.split()
        for a, b in zip(t, t[1:]):
            C[idx[a], idx[b]] += 1
    return C


def fig_bigram():
    C = bigram_table()
    rows = C.sum(1, keepdims=True)
    P = np.divide(C, rows, out=np.zeros_like(C), where=rows > 0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, M, title, fmt in [(axes[0], C, "Counts: how often token B followed token A", "{:.0f}"),
                              (axes[1], P, "Probabilities P(B | A) = count / row total", "{}")]:
        ax.imshow(M, cmap="Oranges", vmin=0, vmax=M.max())
        ax.set_xticks(range(7), BIGRAM_TOKENS); ax.set_yticks(range(7), BIGRAM_TOKENS)
        ax.set_xlabel("next token B"); ax.set_ylabel("current token A"); ax.set_title(title)
        for i in range(7):
            for j in range(7):
                v = M[i, j]
                if v > 0:
                    if fmt == "{}":
                        from fractions import Fraction
                        s = str(Fraction(v).limit_denominator(10))
                    else:
                        s = fmt.format(v)
                    ax.text(j, i, s, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.spines[:].set_visible(False)
    axes[1].add_patch(plt.Rectangle((4.5, 2.5), 1, 1, fill=False, ec=BLUE, lw=2.5))
    axes[1].set_xlabel("next token B   (blue box: dog → ran was never seen ⇒ P = 0)", color=BLUE)
    fig.tight_layout()
    save(fig, "03_bigram_table.png")


def fig_bigram_sampling():
    """Tree of every sentence the bigram model can generate, with probabilities."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
    nodes = {"<s>": (0.6, 2.2), "the": (2.3, 2.2), "cat": (4.0, 3.2), "dog": (4.0, 1.2),
             "sat1": (5.8, 3.8), "ran": (5.8, 2.6), "sat2": (5.8, 1.2),
             ".1": (7.3, 3.8), ".2": (7.3, 2.6), ".3": (7.3, 1.2)}
    labels = {"sat1": "sat", "sat2": "sat", ".1": ".", ".2": ".", ".3": "."}
    edges = [("<s>", "the", "1"), ("the", "cat", "2/3"), ("the", "dog", "1/3"), ("cat", "sat1", "1/2"),
             ("cat", "ran", "1/2"), ("dog", "sat2", "1"), ("sat1", ".1", "1"), ("ran", ".2", "1"), ("sat2", ".3", "1")]
    for a, b, p in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        arrow(ax, x0 + 0.35, y0, x1 - 0.35, y1, color=GREY)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.15, p, ha="center", color=ORANGE, fontweight="bold")
    for k, (x, y) in nodes.items():
        box(ax, x - 0.35, y - 0.25, 0.7, 0.5, labels.get(k, k), LIGHT)
    for y, s, p in [(3.8, "the cat sat .", "1 · 2/3 · 1/2 · 1 = 1/3"),
                    (2.6, "the cat ran .", "1 · 2/3 · 1/2 · 1 = 1/3"),
                    (1.2, "the dog sat .", "1 · 1/3 · 1 · 1 = 1/3")]:
        ax.text(7.9, y, f"{s}   P = {p}", va="center", fontsize=10)
    ax.text(0.2, 0.3, "“the dog ran .” is impossible: P = 1 · 1/3 · 0 · 1 = 0", color=BLUE, fontsize=11)
    save(fig, "03_bigram_tree.png")


# ============================================================ lesson 04 ===
def fig_bpe():
    steps = [
        ("start", "l o w _ (×5)   l o w e r _ (×2)   n e w e s t _ (×6)   w i d e s t _ (×3)"),
        ("merge 1: e+s → es (9)", "l o w _   l o w e r _   n e w es t _   w i d es t _"),
        ("merge 2: es+t → est (9)", "l o w _   l o w e r _   n e w est _   w i d est _"),
        ("merge 3: est+_ → est_ (9)", "l o w _   l o w e r _   n e w est_   w i d est_"),
        ("merge 4: l+o → lo (7)", "lo w _   lo w e r _   n e w est_   w i d est_"),
        ("merge 5: lo+w → low (7)", "low _   low e r _   n e w est_   w i d est_"),
        ("merge 6: n+e → ne (6)", "low _   low e r _   ne w est_   w i d est_"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(-0.3, len(steps))
    for i, (a, b) in enumerate(steps):
        y = len(steps) - 1 - i
        ax.text(0.0, y, a, fontsize=10.5, fontweight="bold", color=ORANGE if i else "k", va="center")
        ax.text(3.4, y, b, fontsize=11, family="monospace", va="center")
    ax.set_title("Byte-pair encoding: repeatedly merge the most frequent adjacent pair", loc="left")
    save(fig, "04_bpe_merges.png")


def fig_embeddings():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    E = {"cat": (1, 0), "dog": (1, 0.5), ".": (-1, 0)}
    U = {"sat": (1, 1), "ran": (1, 0), ".(out)": (0, -1)}
    for w, v in E.items():
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5))
        ax.text(v[0] + 0.05, v[1] + 0.07, f"e[{w}] = {v}", color=ORANGE, fontsize=10, fontweight="bold")
    for w, v in U.items():
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8, ls="--"))
        ax.text(v[0] + 0.05, v[1] - 0.17, f"u[{w.split('(')[0]}] = {v}", color=BLUE, fontsize=10)
    ax.set_xlim(-1.4, 2.0); ax.set_ylim(-1.3, 1.4); ax.set_aspect("equal"); ax.axhline(0, c="#ddd", zorder=0); ax.axvline(0, c="#ddd", zorder=0)
    ax.set_title("Input embeddings e (solid) and output vectors u (dashed)\nlogit = e · u: similar inputs give similar predictions")
    ax = axes[1]
    pts = {"king": (1, 1), "queen": (1, -1), "man": (0, 1), "woman": (0, -1)}
    for w, v in pts.items():
        ax.scatter(*v, s=120, c=PURPLE if v[0] else GREEN, edgecolor="k", zorder=3)
        ax.text(v[0] + 0.08, v[1] + 0.08, w, fontsize=12, fontweight="bold")
    arrow(ax, 0, 1, 0, -1, color=GREY, lw=2, ls="--")
    arrow(ax, 1, 1, 1, -1, color=ORANGE, lw=2.5)
    ax.text(1.08, 0, "king − man + woman\n= (1, −1) = queen", color=ORANGE, fontsize=10, va="center")
    ax.text(-0.08, 0, "same “male → female”\ndirection (0, −2)", color=GREY, fontsize=10, va="center", ha="right")
    ax.set_xlabel("dimension 1: “royalty”"); ax.set_ylabel("dimension 2: “male vs female”")
    ax.set_xlim(-1.5, 2.3); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
    ax.set_title("Meaning lives in directions:\nword-vector arithmetic")
    fig.tight_layout()
    save(fig, "04_embeddings.png")


# ============================================================ lesson 05 ===
ATT_TOK = ["the", "cat", "sat"]
ATT_X = np.array([[1., 0.], [0., 2.], [1., 1.]])
ATT_WQ = np.array([[0., 1.], [0., 0.]])


def attention_numbers():
    Q, K, V = ATT_X @ ATT_WQ, ATT_X, ATT_X
    S = Q @ K.T / np.sqrt(2)
    S[np.triu_indices(3, 1)] = -np.inf
    A = np.vstack([softmax(r) for r in S])
    return Q, K, V, S, A, A @ V


def fig_attention_by_hand():
    Q, K, V, S, A, O = attention_numbers()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    M = np.where(np.isfinite(S), A, np.nan)
    ax.imshow(np.nan_to_num(M, nan=0), cmap="Oranges", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            if j > i:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#ddd"))
                ax.text(j, i, "masked\n(future)", ha="center", va="center", fontsize=8, color="#777")
            else:
                ax.text(j, i, f"{A[i, j]:.3f}", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.set_xticks(range(3), [f"key: {t}" for t in ATT_TOK]); ax.set_yticks(range(3), [f"query: {t}" for t in ATT_TOK])
    ax.set_title("Attention weights (each row sums to 1)"); ax.spines[:].set_visible(False)
    ax = axes[1]
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    xs = [1.5, 5, 8.5]
    for x, t in zip(xs, ATT_TOK):
        box(ax, x - 0.8, 0.4, 1.6, 0.8, t, LIGHT, fontsize=12)
    box(ax, xs[2] - 0.8, 3.8, 1.6, 0.8, "sat\n(updated)", "#9ED0E6", fontsize=10)
    for x, a in zip(xs, A[2]):
        ax.add_patch(FancyArrowPatch((x, 1.25), (xs[2], 3.75), arrowstyle="-|>", mutation_scale=14,
                                     lw=1 + 9 * a, color=ORANGE, alpha=0.85, connectionstyle="arc3,rad=-0.15"))
        ax.text(x - 0.1 if x < 8 else x + 0.25, 2.2 if x < 8 else 2.4, f"{a:.1%}", color=ORANGE, fontweight="bold", fontsize=12)
    ax.text(5, 4.85, "“sat” looks back and mostly reads “cat” (its subject)", ha="center", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "05_attention_by_hand.png")


def fig_attention_steps_gif():
    """GIF: the 4 stages for the query 'sat': scores -> scale -> softmax -> weighted sum."""
    Q, K, V, S, A, O = attention_numbers()
    raw = Q[2] @ K.T
    stages = [
        ("1 · scores  q·k", raw, "{:.0f}"),
        ("2 · divide by √d = √2", raw / np.sqrt(2), "{:.3f}"),
        ("3 · exponentiate  e^s", np.exp(raw / np.sqrt(2)), "{:.3f}"),
        ("4 · normalise (softmax)", A[2], "{:.3f}"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})

    def draw(i):
        for a in axes:
            a.clear()
        k = min(i // 8, 4)
        ax = axes[0]
        if k < 4:
            title, vals, fmt = stages[k]
            ax.bar(ATT_TOK, vals, color=[GREY, ORANGE, GREY], edgecolor="k")
            for j, v in enumerate(vals):
                ax.text(j, v + 0.05, fmt.format(v), ha="center", fontweight="bold")
            ax.set_ylim(0, 4.8); ax.set_title(f"query = “sat”   {title}")
        else:
            ax.bar(ATT_TOK, A[2], color=[GREY, ORANGE, GREY], edgecolor="k"); ax.set_ylim(0, 1)
            ax.set_title("weights used to mix the value vectors")
            for j, v in enumerate(A[2]):
                ax.text(j, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
        ax = axes[1]
        ax.set_xlim(-0.3, 2.3); ax.set_ylim(-0.3, 2.3); ax.set_aspect("equal")
        for j, t in enumerate(ATT_TOK):
            ax.annotate("", xy=V[j], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))
            ax.text(V[j][0] + 0.05, V[j][1] + 0.05, f"v[{t}]", color="#555")
        if k == 4:
            ax.annotate("", xy=O[2], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3))
            ax.text(O[2][0] + 0.05, O[2][1] - 0.2, f"output\n({O[2][0]:.3f}, {O[2][1]:.3f})", color=ORANGE, fontweight="bold")
        ax.set_title("value vectors and the weighted average")
        fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=48)
    save_gif(anim, "05_attention_steps.gif", fps=6)


def fig_attention_patterns():
    """Typical heads seen in trained models (illustrative patterns)."""
    toks = "A B C D A B C D".split()
    n = len(toks)
    prev = np.zeros((n, n)); prev[0, 0] = 1
    for i in range(1, n):
        prev[i, i - 1] = 1
    first = np.zeros((n, n)); first[:, 0] = 1
    ind = np.zeros((n, n))
    for i in range(n):
        if i >= 4:
            ind[i, i - 3] = 1
        else:
            ind[i, 0] = 1
    uni = np.tril(np.ones((n, n))); uni /= uni.sum(1, keepdims=True)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, M, t in zip(axes, [prev, first, uni, ind], ["previous-token head", "“attention sink” (first token)",
                                                         "averaging head", "induction head (copies what came next last time)"]):
        ax.imshow(M, cmap="Oranges", vmin=0, vmax=1)
        ax.set_xticks(range(n), toks); ax.set_yticks(range(n), toks)
        ax.set_title(t, fontsize=10); ax.set_xlabel("key (attended to)")
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("query (current token)")
    fig.suptitle("Common attention patterns found in trained transformers (sequence “A B C D A B C D”)", fontweight="bold")
    fig.tight_layout()
    save(fig, "05_attention_patterns.png")


# ============================================================ lesson 06 ===
def fig_transformer_block():
    fig, ax = plt.subplots(figsize=(8.5, 9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 11.2); ax.axis("off")
    # residual stream
    ax.add_patch(plt.Rectangle((4.6, 0.9), 0.8, 8.0, color="#DCEFF7", ec=BLUE, lw=1.5))
    ax.text(5.0, 10.6, "residual stream  x  (one vector per token)", ha="center", color=BLUE, fontweight="bold")
    box(ax, 3.6, 0.1, 2.8, 0.7, "token embedding + position", YELLOW)
    # attention sub-block
    box(ax, 0.4, 2.0, 2.6, 0.7, "LayerNorm", LIGHT)
    box(ax, 0.4, 3.0, 2.6, 1.1, "multi-head\ncausal self-attention", "#F4A28C")
    arrow(ax, 4.6, 1.8, 1.7, 1.8, color=GREY, style="-"); arrow(ax, 1.7, 1.8, 1.7, 2.0, color=GREY)
    arrow(ax, 1.7, 2.7, 1.7, 3.0); arrow(ax, 1.7, 4.1, 1.7, 4.5, style="-")
    arrow(ax, 1.7, 4.5, 4.6, 4.5)
    ax.text(5.0, 4.5, "+", ha="center", va="center", fontsize=22, fontweight="bold", color=BLUE)
    ax.text(0.4, 4.75, "moves information BETWEEN tokens", fontsize=9, color="#9B2C14")
    # MLP sub-block
    box(ax, 7.0, 5.2, 2.6, 0.7, "LayerNorm", LIGHT)
    box(ax, 7.0, 6.2, 2.6, 1.4, "MLP\nd → 4d → d\n(GELU)", "#9ED0E6")
    arrow(ax, 5.4, 5.0, 8.3, 5.0, color=GREY, style="-"); arrow(ax, 8.3, 5.0, 8.3, 5.2, color=GREY)
    arrow(ax, 8.3, 5.9, 8.3, 6.2); arrow(ax, 8.3, 7.6, 8.3, 8.0, style="-")
    arrow(ax, 8.3, 8.0, 5.4, 8.0)
    ax.text(5.0, 8.0, "+", ha="center", va="center", fontsize=22, fontweight="bold", color=BLUE)
    ax.text(6.3, 4.4, "works on each token ON ITS OWN;\nstores facts and associations", fontsize=9, color="#1B5E7A")
    ax.add_patch(plt.Rectangle((0.2, 1.6), 9.6, 7.0, fill=False, ls="--", ec="#666"))
    ax.text(0.3, 8.3, "one transformer block  (× L)", fontsize=11, fontweight="bold", color="#444")
    box(ax, 3.2, 9.3, 3.6, 0.7, "final LayerNorm → unembed → logits", "#F4A28C", fontsize=9)
    arrow(ax, 5.0, 8.9, 5.0, 9.3)
    arrow(ax, 5.0, 0.8, 5.0, 1.0)
    save(fig, "06_transformer_block.png")


def fig_positional_encoding():
    d, T = 64, 64
    pos = np.arange(T)[:, None]
    i = np.arange(d // 2)[None, :]
    ang = pos / 10000 ** (2 * i / d)
    PE = np.zeros((T, d)); PE[:, 0::2] = np.sin(ang); PE[:, 1::2] = np.cos(ang)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    im = axes[0].imshow(PE, cmap="RdBu", aspect="auto", vmin=-1, vmax=1)
    axes[0].set_xlabel("dimension"); axes[0].set_ylabel("position in the text")
    axes[0].set_title("Sinusoidal positional encoding (d = 64)"); fig.colorbar(im, ax=axes[0])
    for k, c in zip([0, 8, 16, 24], [ORANGE, BLUE, GREEN, PURPLE]):
        axes[1].plot(PE[:, k], color=c, label=f"dimension {k}")
    axes[1].set_xlabel("position"); axes[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    axes[1].set_title("Each dimension is a wave of a different speed")
    fig.tight_layout()
    save(fig, "06_positional_encoding.png")


def fig_layernorm():
    x = np.array([-3., 3., 3., 5.])
    y = (x - x.mean()) / x.std()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, v, t in [(axes[0], x, "before: x = (−3, 3, 3, 5)\nmean 2, std 3"),
                     (axes[1], y, "after LayerNorm: (−5/3, 1/3, 1/3, 1)\nmean 0, std 1")]:
        ax.bar(range(4), v, color=[BLUE if a < 0 else ORANGE for a in v], edgecolor="k")
        ax.axhline(0, c="k", lw=0.8)
        for j, a in enumerate(v):
            ax.text(j, a + (0.3 if a >= 0 else -0.6), f"{a:.2f}", ha="center")
        ax.set_xticks(range(4), [f"dim {j + 1}" for j in range(4)]); ax.set_title(t)
    fig.tight_layout()
    save(fig, "06_layernorm.png")


# ============================================================ lesson 07 ===
def fig_memory_map():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12); ax.set_ylim(1.2, 6.1); ax.axis("off")
    cols = [
        ("1 · Parametric memory\n(the weights)", "#9ED0E6",
         "Learned during training,\nfrozen afterwards.\n\n• embeddings: what tokens mean\n• attention: how to look things up\n• MLPs: facts & associations\n  (≈ key → value tables)\n\nGPT-2 small: 124 M numbers\n= 0.5 GB of float32\n\nLong-term, fuzzy, compressed."),
        ("2 · Working memory\n(the context window)", YELLOW,
         "The tokens of this conversation:\nsystem prompt + messages +\nretrieved text + the model's\nown output so far.\n\nCached as K and V vectors\n(the KV cache) in every layer.\n\nExact but limited\n(e.g. 1 024 tokens for GPT-2)\nand gone when the chat ends."),
        ("3 · Activations\n(the residual stream)", "#F4A28C",
         "The vector at each position\nas it flows up the layers.\n\nHolds the model's current\n“thoughts” about that token:\nfeatures stored as directions,\nmany more features than\ndimensions (superposition).\n\nRecomputed on every call."),
        ("4 · External memory\n(tools around the model)", "#BFE3C8",
         "Not inside the network at all:\n\n• retrieval (RAG): search a\n  database, paste results into\n  the context\n• “memory” features: saved\n  notes re-inserted into the\n  prompt of later chats\n• web search, files, tools"),
    ]
    for k, (t, c, body) in enumerate(cols):
        x = 0.15 + k * 2.97
        box(ax, x, 4.6, 2.8, 1.1, t, c, fontsize=10.5)
        ax.text(x + 0.1, 4.4, body, va="top", fontsize=9)
    ax.text(6, 5.88, "Where does an LLM keep what it “knows”?", ha="center", fontsize=13, fontweight="bold")
    save(fig, "07_memory_map.png")


def fig_kv_memory():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.8); ax.axis("off")
    box(ax, 0.2, 1.8, 2.2, 1.2, "residual vector\nafter “Paris”\nx = (1, 0, 1)", YELLOW)
    box(ax, 3.2, 3.0, 2.6, 1.0, "key 1 = (1, 0, 1)\n“Paris + capital-of”", "#9ED0E6", fontsize=9)
    box(ax, 3.2, 0.8, 2.6, 1.0, "key 2 = (0, 1, 1)\n“Tokyo + capital-of”", "#9ED0E6", fontsize=9)
    arrow(ax, 2.4, 2.5, 3.2, 3.5); arrow(ax, 2.4, 2.3, 3.2, 1.3)
    box(ax, 6.2, 3.0, 1.6, 1.0, "ReLU(2 − 1)\n= 1  ✔", "#BFE3C8", fontsize=10)
    box(ax, 6.2, 0.8, 1.6, 1.0, "ReLU(1 − 1)\n= 0", "#eee", fontsize=10)
    arrow(ax, 5.8, 3.5, 6.2, 3.5); arrow(ax, 5.8, 1.3, 6.2, 1.3)
    box(ax, 8.3, 3.0, 2.5, 1.0, "value 1: +2 on\n“France” logit", "#F4A28C", fontsize=9)
    box(ax, 8.3, 0.8, 2.5, 1.0, "value 2: +2 on\n“Japan” logit", "#eee", fontsize=9)
    arrow(ax, 7.8, 3.5, 8.3, 3.5); arrow(ax, 7.8, 1.3, 8.3, 1.3, color="#bbb")
    ax.text(5.5, 4.45, "An MLP layer as a key → value memory  (rows of W_in = keys, rows of W_out = values)",
            ha="center", fontsize=11.5, fontweight="bold")
    ax.text(5.5, 0.15, "result: logits (France, Japan) = (2, 0)  ⇒  P(France) = e²/(e²+1) = 0.881",
            ha="center", fontsize=11, color="#9B2C14")
    save(fig, "07_kv_memory.png")


def fig_superposition():
    ang = np.deg2rad([0, 120, 240])
    F = np.c_[np.cos(ang), np.sin(ang)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ax = axes[0]
    names = ["feature A\n“is French”", "feature B\n“is a number”", "feature C\n“is code”"]
    for f, n, c in zip(F, names, [ORANGE, BLUE, GREEN]):
        ax.annotate("", xy=f, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=3))
        ax.text(*(f * 1.38), n, ha="center", va="center", color=c, fontweight="bold", fontsize=9)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ls=":", ec="#aaa"))
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
    ax.set_title("3 features packed into 2 dimensions\n(120° apart, overlap cos 120° = −0.5)")
    ax = axes[1]
    read = F @ F[0]
    xs = np.arange(3)
    ax.bar(xs - 0.18, read, 0.36, color=GREY, edgecolor="k", label="read-out F·x")
    ax.bar(xs + 0.18, np.maximum(0, read), 0.36, color=ORANGE, edgecolor="k", label="after ReLU")
    ax.axhline(0, c="k", lw=0.8)
    for j, v in enumerate(read):
        ax.text(j - 0.18, v + (0.04 if v > 0 else -0.1), f"{v:+.1f}", ha="center")
    ax.set_ylim(-0.75, 1.2)
    ax.set_xticks(xs, ["A", "B", "C"]); ax.legend(fontsize=9)
    ax.set_title("Only A is active. The negative interference\non B and C is removed by the ReLU")
    fig.tight_layout()
    save(fig, "07_superposition.png")


def fig_kv_cache_gif():
    words = ["The", " cat", " sat", " on", " the", " mat"]
    fig, ax = plt.subplots(figsize=(9, 4))

    def draw(i):
        ax.clear(); ax.axis("off"); ax.set_xlim(0, 9); ax.set_ylim(0, 4)
        n = 3 + min(i // 6, 3)
        new = n - 1
        ax.text(0.1, 3.6, "KV cache: keys and values of past tokens are stored, so each new token costs one step",
                fontsize=10.5, fontweight="bold")
        for j in range(n):
            x = 0.4 + j * 1.4
            c = ORANGE if j == new else "#9ED0E6"
            box(ax, x, 0.4, 1.2, 0.6, words[j], LIGHT if j < new else ORANGE, fontsize=10)
            box(ax, x, 1.4, 1.2, 0.6, f"K{j + 1}", c, fontsize=10)
            box(ax, x, 2.2, 1.2, 0.6, f"V{j + 1}", c, fontsize=10)
        ax.text(0.4 + new * 1.4 + 0.6, 3.1, "new: compute q, k, v\nfor this token only", ha="center", fontsize=9, color="#9B2C14")
        ax.text(8.9, 1.0, f"cached tokens: {n - 1}\nnew this step: 1", ha="right", fontsize=10)
    anim = FuncAnimation(fig, draw, frames=24)
    save_gif(anim, "07_kv_cache.gif", fps=4)


# ============================================================ lesson 08 ===
def fig_gradient_steps_gif():
    z0 = np.array([2., 1., 0.])
    y = np.array([1., 0., 0.])
    zs, ps, losses = [z0], [softmax(z0)], [-np.log(softmax(z0)[0])]
    z = z0.copy()
    for _ in range(15):
        z = z - 1.0 * (softmax(z) - y)
        zs.append(z); ps.append(softmax(z)); losses.append(-np.log(softmax(z)[0]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    def draw(i):
        for a in axes:
            a.clear()
        k = i // 3
        axes[0].bar(["cat (target)", "dog", "sat"], ps[k], color=[ORANGE, GREY, GREY], edgecolor="k")
        for j, v in enumerate(ps[k]):
            axes[0].text(j, v + 0.02, f"{v:.3f}", ha="center")
        axes[0].set_ylim(0, 1.05); axes[0].set_title(f"step {k}: probabilities  (logits {np.round(zs[k], 2)})", fontsize=10)
        axes[1].plot(losses[:k + 1], "o-", color=ORANGE)
        axes[1].set_xlim(-0.5, 15.5); axes[1].set_ylim(0, 0.45)
        axes[1].set_xlabel("gradient step (learning rate 1)"); axes[1].set_title("cross-entropy loss  −ln P(cat)")
        fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=48)
    save_gif(anim, "08_gradient_steps.gif", fps=6)


def fig_rlhf():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    d = np.linspace(-4, 4, 200)
    axes[0].plot(d, 1 / (1 + np.exp(-d)), color=ORANGE, lw=2.5)
    axes[0].scatter([2], [1 / (1 + np.exp(-2))], s=80, c=BLUE, zorder=3, edgecolor="k")
    axes[0].annotate("r(A) − r(B) = 2\nP(A preferred) = 0.881", (2, 0.881), (-3.8, 0.75), fontsize=10,
                     arrowprops=dict(arrowstyle="->"))
    axes[0].set_xlabel("reward difference r(A) − r(B)"); axes[0].set_ylabel("P(humans prefer A)")
    axes[0].set_title("Reward model: Bradley–Terry preference")
    r = np.array([1, 0, 0, 1]); adv = (r - r.mean()) / r.std()
    axes[1].bar([f"answer {k + 1}\nreward {v}" for k, v in enumerate(r)], adv, color=[GREEN if a > 0 else BLUE for a in adv], edgecolor="k")
    axes[1].axhline(0, c="k", lw=0.8)
    axes[1].set_title("Group-relative advantage (GRPO)\n(reward − mean) / std"); axes[1].set_ylim(-1.4, 1.4)
    for j, a in enumerate(adv):
        axes[1].text(j, a + (0.08 if a > 0 else -0.2), f"{a:+.0f}", ha="center", fontweight="bold")
    fig.tight_layout()
    save(fig, "08_preferences_and_rewards.png")


# ============================================================ lesson 09 ===
def fig_temperature_gif():
    Ts = list(np.round(np.geomspace(0.1, 5, 30), 2))
    Ts = Ts + Ts[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))

    def draw(i):
        ax.clear()
        T = Ts[i]
        p = softmax(GPT2_LOGITS / T)
        ax.bar(GPT2_WORDS, p, color=ORANGE, edgecolor="k")
        ax.set_ylim(0, 1); ax.set_ylabel("probability")
        ax.set_title(f"“The cat sat on the ___” (GPT-2's top 8 words)   temperature T = {T:.2f}", fontsize=11)
        ax.text(7.4, 0.9, "T → 0: always the top word (greedy)\nT large: closer to uniform", ha="right", fontsize=9, color="#555")
    anim = FuncAnimation(fig, draw, frames=len(Ts))
    fig.tight_layout()
    save_gif(anim, "09_temperature.gif", fps=8)


def fig_top_k_top_p():
    p = np.array([0.5, 0.25, 0.15, 0.10]); words = ["mat", "floor", "bed", "moon"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    axes[0].bar(words, p, color=GREY, edgecolor="k"); axes[0].set_title("model's distribution")
    k2 = np.r_[p[:2] / p[:2].sum(), 0, 0]
    axes[1].bar(words, k2, color=[ORANGE, ORANGE, "#eee", "#eee"], edgecolor="k"); axes[1].set_title("top-k, k = 2: keep 2 best, renormalise")
    tp = np.r_[p[:3] / p[:3].sum(), 0]
    axes[2].bar(words, tp, color=[ORANGE] * 3 + ["#eee"], edgecolor="k"); axes[2].set_title("top-p, p = 0.8: smallest set with total ≥ 0.8")
    for ax, v in zip(axes, [p, k2, tp]):
        for j, a in enumerate(v):
            ax.text(j, a + 0.02, f"{a:.3f}", ha="center")
    axes[0].set_ylim(0, 0.8)
    fig.tight_layout()
    save(fig, "09_top_k_top_p.png")


def fig_chain_of_thought():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, toks, title in [(axes[0], ["Q", "=", "1081"], "Answer at once: all the multiplying must\nhappen inside ONE forward pass (L layers)"),
                            (axes[1], ["Q", "=", "23·40", "=920;", "23·7", "=161;", "920+161", "=1081"],
                             "Think step by step: every written token adds\nanother L layers of computation and is memory")]:
        ax.axis("off"); n = len(toks)
        ax.set_xlim(-0.5, n); ax.set_ylim(-1.2, 5.5)
        for j, t in enumerate(toks):
            for l in range(4):
                ax.add_patch(plt.Rectangle((j + 0.1, l + 0.3), 0.8, 0.8, color="#9ED0E6" if j < n - 1 or ax is axes[1] else ORANGE, ec="k", lw=0.6))
            ax.text(j + 0.5, -0.3, t, ha="center", fontsize=9, family="monospace")
            if j > 0:
                for l in range(4):
                    arrow(ax, j - 0.1, l + 0.7, j + 0.1, l + 0.7, color=GREY, lw=0.8, ms=7)
            if j < n - 1 and ax is axes[1] and j >= 1:
                arrow(ax, j + 0.6, -0.65, j + 1.4, -0.65, color=ORANGE, lw=1.2, ms=8, connectionstyle="arc3,rad=0.6")
        ax.set_title(title, fontsize=10.5)
        ax.text(-0.4, 2.3, "layers", rotation=90, va="center", fontsize=9)
    axes[1].text(n - 0.5, 4.8, "orange: each output token is fed back in as the next input", ha="right", color=ORANGE, fontsize=9)
    fig.suptitle("Why “thinking out loud” helps: computation per token is fixed, so more tokens = more computation",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "09_chain_of_thought.png")


def fig_induction_gif():
    toks = ["Mr", "Dursley", "was", "tall", ".", "Mr", "?"]
    fig, ax = plt.subplots(figsize=(9, 3.2))

    def draw(i):
        ax.clear(); ax.axis("off"); ax.set_xlim(-0.5, 7); ax.set_ylim(-0.5, 2.5)
        stage = min(i // 10, 2)
        for j, t in enumerate(toks):
            c = LIGHT
            if j in (0, 5):
                c = YELLOW
            if stage >= 1 and j == 1:
                c = ORANGE
            if stage == 2 and j == 6:
                c = GREEN
            box(ax, j - 0.4, 0, 0.8, 0.6, "Dursley" if (stage == 2 and j == 6) else t, c, fontsize=9)
        msgs = ["1. current token “Mr”: find earlier copies of “Mr”",
                "2. attend to the token that came AFTER it: “Dursley”",
                "3. copy it: predict “Dursley”  (pattern [A][B] … [A] → [B])"]
        ax.text(-0.4, 2.1, msgs[stage], fontsize=11, fontweight="bold")
        if stage >= 0:
            ax.annotate("", xy=(0, 0.7), xytext=(5, 0.7), arrowprops=dict(arrowstyle="-|>", color=GREY, connectionstyle="arc3,rad=0.35"))
        if stage >= 1:
            ax.annotate("", xy=(1, 0.7), xytext=(5.1, 0.75), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5, connectionstyle="arc3,rad=0.3"))
        if stage == 2:
            ax.annotate("", xy=(6, 0.65), xytext=(1.2, 0.65), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2, connectionstyle="arc3,rad=-0.45"))
    anim = FuncAnimation(fig, draw, frames=30)
    save_gif(anim, "09_induction_head.gif", fps=4)


# ============================================================ lesson 11 ===
def fig_memory_budget():
    ctx = np.array([1e3, 4e3, 16e3, 32e3, 64e3, 128e3])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # Llama-2-7B: 32 layers, d=4096, multi-head attention -> KV per token = 2*32*4096*2 bytes
    kv7 = 2 * 32 * 4096 * 2 * ctx / 2**30
    # Llama-2-70B: 80 layers, 8 KV heads x 128 (grouped-query attention)
    kv70 = 2 * 80 * 8 * 128 * 2 * ctx / 2**30
    axes[0].plot(ctx / 1e3, kv7, "o-", color=ORANGE, label="7B model, full multi-head KV (0.5 MB / token)")
    axes[0].plot(ctx / 1e3, kv70, "s-", color=BLUE, label="70B model, grouped-query KV (0.31 MB / token)")
    axes[0].axhline(6.74e9 * 2 / 2**30, color=ORANGE, ls="--", lw=1, label="7B weights in fp16 (12.6 GB)")
    axes[0].set_xlabel("context length (thousands of tokens)"); axes[0].set_ylabel("GB (fp16)")
    axes[0].set_title("KV cache of ONE conversation vs context length"); axes[0].legend(fontsize=8)
    N = np.array([0.124, 1.5, 7, 70, 175]) * 1e9
    names = ["GPT-2 small", "GPT-2 XL", "7B", "70B", "175B"]
    for bits, c in [(32, GREY), (16, ORANGE), (8, BLUE), (4, GREEN)]:
        axes[1].plot(range(5), N * bits / 8 / 2**30, "o-", color=c, label=f"{bits}-bit weights")
    axes[1].set_yscale("log"); axes[1].set_xticks(range(5), names)
    axes[1].set_ylabel("GB just to hold the weights"); axes[1].legend(fontsize=8)
    axes[1].set_title("Memory for the weights: parameters × bytes per parameter")
    axes[1].axhline(80, color="k", ls=":", lw=1); axes[1].text(0, 95, "one 80 GB GPU", fontsize=8)
    fig.tight_layout()
    save(fig, "11_memory_budget.png")


# Milestones for the history page (lesson 13). (year as a decimal, label, era)
TIMELINE = [
    (2003.0, "Neural language\nmodel (Bengio)", 0),
    (2013.0, "word2vec", 0),
    (2014.7, "seq2seq +\nattention", 0),
    (2017.5, "Transformer", 1),
    (2018.45, "GPT-1\n117M", 1),
    (2018.8, "BERT", 1),
    (2019.1, "GPT-2\n1.5B", 1),
    (2020.4, "GPT-3 175B\nscaling laws", 1),
    (2022.2, "Chinchilla,\nInstructGPT", 2),
    (2022.9, "ChatGPT", 2),
    (2023.2, "GPT-4, Claude,\nLlama", 2),
    (2023.95, "Mixtral\n(MoE)", 2),
    (2024.2, "Claude 3,\nGemini 1.5 (1M ctx)", 2),
    (2024.7, "o1: thinking\nbefore answering", 3),
    (2025.05, "DeepSeek-R1\n(open RL reasoning)", 3),
    (2025.4, "Claude 4,\ncoding agents", 3),
    (2026.45, "Claude Fable 5", 3),
    (2026.85, "Opus 5.5,\nFable 5.2", 3),
]
ERAS = [("before transformers", GREY), ("pre-training + scale", BLUE),
        ("assistants (RLHF)", ORANGE), ("reasoning + agents", GREEN)]


def fig_timeline():
    fig, ax = plt.subplots(figsize=(15, 5.2))
    # compress the slow early years so the recent ones get room
    def x(y):
        return np.where(np.asarray(y) < 2017, 2017 - (2017 - np.asarray(y)) * 0.35, y)
    ax.axhline(0, color="k", lw=1.5, zorder=1)
    for i, (yr, label, era) in enumerate(TIMELINE):
        c = ERAS[era][1]
        up = 1 if i % 2 == 0 else -1
        h = up * (1.0 + 0.85 * ((i // 2) % 2))
        ax.plot([x(yr), x(yr)], [0, h], color=c, lw=1.2, zorder=1)
        ax.scatter([x(yr)], [0], s=60, color=c, zorder=3, edgecolor="k")
        ax.text(x(yr), h + 0.08 * up, label, ha="center", va="bottom" if up > 0 else "top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=1.2))
    ticks = [2003, 2010, 2013, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    ax.set_xticks(x(ticks), [str(t) for t in ticks])
    ax.set_xlim(x(2002.3), 2027.4); ax.set_ylim(-3.2, 3.2); ax.set_yticks([])
    for s in ["left", "right", "top"]:
        ax.spines[s].set_visible(False)
    ax.axvline(x(2016.9), color="k", ls=":", lw=0.8)
    ax.text(x(2009.5), -2.9, "(years before 2017 drawn compressed)", fontsize=8, ha="center", color=GREY)
    for name, c in ERAS:
        ax.scatter([], [], color=c, s=60, edgecolor="k", label=name)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, ncol=4, bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    save(fig, "13_timeline.png")


def fig_growth():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    # training compute (FLOP): GPT-2 Epoch AI estimate; GPT-3 paper; Chinchilla 6ND;
    # GPT-4 Epoch AI estimate (low precision); Llama 3.1 405B reported by Meta
    comp = [(2019.1, 1.9e21, "GPT-2"), (2020.4, 3.14e23, "GPT-3"), (2022.25, 5.9e23, "Chinchilla"),
            (2023.2, 2.1e25, "GPT-4 (estimate)"), (2024.55, 3.8e25, "Llama 3.1 405B")]
    a = axes[0]
    a.plot([c[0] for c in comp], [c[1] for c in comp], "o-", color=BLUE)
    for yr, f, n in comp:
        a.annotate(n, (yr, f), textcoords="offset points", xytext=(6, -12 if n == "Chinchilla" else 6), fontsize=9)
    a.set_yscale("log"); a.set_ylim(1e21, 3e26); a.set_xlim(2018.7, 2025.6)
    a.set_xlabel("year"); a.set_ylabel("training compute (FLOP)")
    a.set_title("Training compute: ~10 000× from GPT-2 to GPT-4")
    a.text(2018.85, 1.5e26, "today's frontier models: not published", fontsize=8.5, color=GREY)
    # context window (tokens)
    ctx = [(2018.45, 512, "GPT-1"), (2019.1, 1024, "GPT-2"), (2020.4, 2048, "GPT-3"), (2023.2, 32768, "GPT-4 (32K)"),
           (2023.5, 100_000, "Claude 2"), (2024.15, 1_000_000, "Gemini 1.5"), (2024.2, 200_000, "Claude 3"),
           (2026.72, 1_000_000, "Claude Opus 5.5")]
    b = axes[1]
    b.plot([c[0] for c in ctx], [c[1] for c in ctx], "o", color=ORANGE, ms=8, mec="k")
    for yr, t, n in ctx:
        off = {"Gemini 1.5": (-70, 4), "Claude 2": (-58, 2), "Claude 3": (8, -4), "Claude Opus 5.5": (-100, -16), "GPT-1": (8, -4)}.get(n, (6, 4))
        b.annotate(n, (yr, t), textcoords="offset points", xytext=off, fontsize=9)
    b.set_yscale("log"); b.set_ylim(300, 3e6); b.set_xlim(2018, 2027.2)
    b.set_xlabel("year"); b.set_ylabel("context window (tokens)")
    b.set_title("Context window: 512 tokens → 1 million (~2 000×)")
    for t, lab in [(750, "≈ 1 page"), (75_000, "≈ a novel"), (750_000, "≈ a large codebase")]:
        b.axhline(t, color=GREY, ls=":", lw=0.8); b.text(2018.1, t * 1.12, lab, fontsize=8, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, "13_growth.png")


ALL = [fig_next_token_loop, fig_llm_pipeline, fig_bigram, fig_bigram_sampling, fig_bpe, fig_embeddings,
       fig_attention_by_hand, fig_attention_steps_gif, fig_attention_patterns, fig_transformer_block,
       fig_positional_encoding, fig_layernorm, fig_memory_map, fig_kv_memory, fig_superposition,
       fig_kv_cache_gif, fig_gradient_steps_gif, fig_rlhf, fig_temperature_gif, fig_top_k_top_p,
       fig_chain_of_thought, fig_induction_gif, fig_memory_budget, fig_timeline, fig_growth]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for f in ALL:
        if not wanted or f.__name__ in wanted:
            f()
