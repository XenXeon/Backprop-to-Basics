"""
Regenerate every figure and animation used in the SVM lessons.

    python svm/scripts/make_figures.py          # from the repository root

All output goes to svm/images/. The hand-worked examples use exactly the
same numbers as the lessons, so the pictures always match the math.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.svm import SVC

OUT = Path(__file__).resolve().parents[1] / "images"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- style ----
POS = "#E4572E"   # class +1 (orange-red)
NEG = "#2E86AB"   # class -1 (blue)
SV_RING = "#222222"
BAD = "#C0392B"
STREET = "#F3E9C6"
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


def scatter(ax, X, y, s=80, labels=True, zorder=3):
    ax.scatter(*X[y == 1].T, c=POS, s=s, marker="o", edgecolor="k", lw=0.6,
               label="class +1" if labels else None, zorder=zorder)
    ax.scatter(*X[y == -1].T, c=NEG, s=s, marker="s", edgecolor="k", lw=0.6,
               label="class −1" if labels else None, zorder=zorder)


def ring(ax, P, s=320, color=SV_RING, label="support vector"):
    P = np.atleast_2d(P)
    ax.scatter(*P.T, s=s, facecolor="none", edgecolor=color, lw=1.8,
               label=label, zorder=4)


def line_pts(w, b, c, xlim):
    """Points of the line w.x + b = c across xlim (handles vertical lines)."""
    w1, w2 = w
    if abs(w2) < 1e-12:
        x = (c - b) / w1
        return np.array([x, x]), np.array([-100, 100])
    xs = np.array(xlim, dtype=float)
    return xs, (c - b - w1 * xs) / w2


def draw_svm(ax, w, b, xlim, ylim, street=True, margins=True, lw=2.2,
             color="k", label="decision boundary"):
    if street:
        xx, yy = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 400))
        f = w[0] * xx + w[1] * yy + b
        ax.contourf(xx, yy, f, levels=[-1, 1], colors=[STREET], alpha=0.8, zorder=0)
    ax.plot(*line_pts(w, b, 0, xlim), color=color, lw=lw, label=label, zorder=2)
    if margins:
        ax.plot(*line_pts(w, b, 1, xlim), "--", color=POS, lw=1.5,
                label="positive margin  (w·x+b = +1)", zorder=2)
        ax.plot(*line_pts(w, b, -1, xlim), "--", color=NEG, lw=1.5,
                label="negative margin  (w·x+b = −1)", zorder=2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")


def grid_axes(ax, xlim, ylim):
    ax.set_xticks(range(int(np.ceil(xlim[0])), int(np.floor(xlim[1])) + 1))
    ax.set_yticks(range(int(np.ceil(ylim[0])), int(np.floor(ylim[1])) + 1))
    ax.grid(alpha=0.25)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")


# ----------------------------------------------------- the lesson data ------
X1 = np.array([[1, 1], [0, 1], [1, 0], [3, 3], [4, 3], [3, 4]], float)
y1 = np.array([-1, -1, -1, 1, 1, 1])

X2 = np.array([[1, 1], [0, 0], [0, 1], [2, -1], [0, 4], [3, 1], [3, 3], [4, 2]], float)
y2 = np.array([-1, -1, -1, -1, 1, 1, 1, 1])

X3 = np.vstack([X1, [2.5, 2.5], [1.5, 1.5]])
y3 = np.append(y1, [-1, 1])

x4 = np.array([-3, -2, -1, 0, 1, 2, 3], float)
y4 = np.array([1, 1, -1, -1, -1, 1, 1])


# ============================================================ lesson 01 =====
def fig_many_lines():
    rng = np.random.default_rng(5)
    Xp = rng.normal([3.4, 3.2], 0.5, (12, 2))
    Xn = rng.normal([0.9, 0.9], 0.5, (12, 2))
    X = np.vstack([Xp, Xn])
    y = np.r_[np.ones(12), -np.ones(12)].astype(int)
    xlim, ylim = (-0.8, 5), (-0.8, 5)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ax = axes[0]
    scatter(ax, X, y)
    for deg, frac, c in [(12, 0.25, "#7f7f7f"), (70, 0.7, "#9b59b6"), (35, 0.5, "#27ae60")]:
        u = np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
        p = X @ u
        lo, hi = p[y == -1].max(), p[y == 1].min()
        assert hi > lo, "candidate line must separate the data"
        ax.plot(*line_pts(u, -(lo + frac * (hi - lo)), 0, xlim), color=c, lw=2)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.set_title("Many lines separate the classes…")
    grid_axes(ax, xlim, ylim)

    ax = axes[1]
    m = SVC(kernel="linear", C=1e6).fit(X, y)
    w, b = m.coef_[0], m.intercept_[0]
    scatter(ax, X, y, labels=False)
    draw_svm(ax, w, b, xlim, ylim)
    ring(ax, X[m.support_])
    ax.set_title("…SVM picks the one with the WIDEST street")
    grid_axes(ax, xlim, ylim)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    save(fig, "01_many_lines.png")
    return X, y


def anim_widest_street(X, y):
    """Sweep the direction of the line; for each direction draw the widest
    street possible. The SVM is the direction where the street is widest."""
    xlim, ylim = (-0.8, 5), (-0.8, 5)
    thetas = np.linspace(np.deg2rad(5), np.deg2rad(85), 60)
    widths = []
    for t in thetas:
        u = np.array([np.cos(t), np.sin(t)])
        p = X @ u
        widths.append(p[y == 1].min() - p[y == -1].max())
    widths = np.array(widths)
    best = int(np.argmax(widths))
    order = list(range(len(thetas))) + list(range(len(thetas) - 1, best - 1, -1)) + [best] * 25

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.6),
                                  gridspec_kw={"width_ratios": [1.15, 1]})

    def frame(k):
        i = order[k]
        ax.clear(); ax2.clear()
        t = thetas[i]
        u = np.array([np.cos(t), np.sin(t)])
        p = X @ u
        hi, lo = p[y == 1].min(), p[y == -1].max()
        width = hi - lo
        mid = (hi + lo) / 2
        w = u * 2 / width   # scale so the margins are at +-1
        b = -mid * 2 / width
        draw_svm(ax, w, b, xlim, ylim)
        scatter(ax, X, y, labels=False)
        touch = np.where((np.isclose(p, hi) & (y == 1)) | (np.isclose(p, lo) & (y == -1)))[0]
        ring(ax, X[touch], label=None)
        ax.set_title(f"street width = {width:.2f}")
        grid_axes(ax, xlim, ylim)

        ax2.plot(np.rad2deg(thetas), widths, color="#555", lw=2)
        ax2.scatter(np.rad2deg(t), width, s=80, color=POS, zorder=3)
        if k >= len(thetas):
            ax2.axvline(np.rad2deg(thetas[best]), color="#27ae60", ls="--")
            ax2.text(np.rad2deg(thetas[best]) + 2, widths.min(), "SVM answer\n(widest street)",
                     color="#27ae60", fontsize=10)
        ax2.set_xlabel("angle of the normal vector w (degrees)")
        ax2.set_ylabel("street width")
        ax2.set_title("Try every direction, keep the widest")
        ax2.grid(alpha=0.3)

    anim = FuncAnimation(fig, frame, frames=len(order))
    anim.save(OUT / "01_widest_street.gif", writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)
    print("wrote 01_widest_street.gif")


# ============================================================ lesson 02 =====
def fig_anatomy():
    w, b = np.array([0.5, 0.5]), -2.0
    xlim, ylim = (-0.8, 6.2), (-0.8, 6.2)
    Xp = np.array([[3, 3], [2, 4], [4.6, 3.4], [5, 4.6], [3.8, 5.2], [2.7, 2.3]])
    Xn = np.array([[1, 1], [0.4, 0.8], [-0.2, 1.4], [0.2, -0.2], [1.2, -0.3], [3.4, 1.8]])
    X = np.vstack([Xp, Xn]); y = np.r_[np.ones(6), -np.ones(6)].astype(int)

    fig, ax = plt.subplots(figsize=(9, 8))
    draw_svm(ax, w, b, xlim, ylim)
    scatter(ax, X, y)
    ring(ax, [[3, 3], [2, 4], [1, 1]])

    # w arrow from the boundary
    o = np.array([0.4, 3.6])   # a point on the boundary x1 + x2 = 4
    ax.annotate("", xy=o + w * 2.2, xytext=o,
                arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#27ae60"))
    ax.text(*(o + w * 2.2 + [-0.9, 0.2]), "w  (normal vector,\nperpendicular to boundary)",
            color="#27ae60", fontsize=10.5, fontweight="bold")

    # margin width arrow between the two margin lines, along w
    n = w / np.linalg.norm(w)
    mid = np.array([3.4, 0.6])   # on the boundary
    p_lo, p_hi = mid - n * np.sqrt(2), mid + n * np.sqrt(2)
    ax.annotate("", xy=p_hi, xytext=p_lo,
                arrowprops=dict(arrowstyle="<|-|>", lw=1.8, color="#444"))
    ax.text(4.55, 1.0, "margin width\n= 2 / ‖w‖", fontsize=10, color="#444")

    # slack for point inside margin and misclassified point
    for P, txt in [(np.array([2.7, 2.3]), "ξ = 0.5\ninside street,\nstill correct"),
                   (np.array([3.4, 1.8]), "ξ = 1.6\nwrong side\n(misclassified)")]:
        yi = 1 if txt.startswith("ξ = 0.5") else -1
        f = w @ P + b
        target = P + (yi - f) / (w @ w) * w   # foot on own margin line
        ax.plot(*np.c_[P, target], color=BAD, lw=2, zorder=2)
        ax.scatter(*P, s=330, facecolor="none", edgecolor=BAD, lw=1.6, ls="--", zorder=4)
        off = np.array([0.3, 0.25]) if yi == -1 else np.array([-2.55, 0.05])
        ax.text(*(P + off), txt, color=BAD, fontsize=9.5)

    ax.text(-0.6, 5.7, "w·x + b > 0  →  predict +1", color=POS, fontsize=11, fontweight="bold")
    ax.text(3.0, -0.65, "w·x + b < 0  →  predict −1", color=NEG, fontsize=11, fontweight="bold")
    ax.set_title("Anatomy of a Support Vector Machine")
    grid_axes(ax, xlim, ylim)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9.5)
    save(fig, "02_anatomy.png")


# ============================================================ lesson 03 =====
def fig_example1():
    xlim, ylim = (-0.7, 5), (-0.7, 5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    ax = axes[0]
    scatter(ax, X1, y1)
    for P in X1:
        ax.annotate(f"({P[0]:.0f},{P[1]:.0f})", P + [0.12, 0.15], fontsize=9)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.set_title("Step 1 · the data")
    grid_axes(ax, xlim, ylim); ax.legend(loc="upper left", fontsize=9)

    ax = axes[1]
    scatter(ax, X1, y1, labels=False)
    ax.plot([1, 3], [1, 3], color="#555", lw=2, ls=":")
    ax.scatter([2], [2], marker="x", s=120, c="k", zorder=5)
    ax.annotate("midpoint (2,2)", (2, 2), (2.25, 1.3), fontsize=10,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("closest pair\ndistance = 2√2", (1.5, 1.5), (-0.5, 3.2), fontsize=10,
                arrowprops=dict(arrowstyle="->"))
    ring(ax, [[1, 1], [3, 3]], label=None)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.set_title("Step 2 · find the closest +/− pair")
    grid_axes(ax, xlim, ylim)

    ax = axes[2]
    w, b = np.array([0.5, 0.5]), -2.0
    draw_svm(ax, w, b, xlim, ylim)
    scatter(ax, X1, y1, labels=False)
    ring(ax, [[1, 1], [3, 3]])
    ax.annotate("", xy=(2.6, 2.6), xytext=(2, 2),
                arrowprops=dict(arrowstyle="-|>", lw=2, color="#27ae60"))
    ax.text(2.45, 1.95, "w = (½, ½)", color="#27ae60", fontweight="bold")
    ax.text(-0.5, 4.5, "x₁ + x₂ = 4", fontsize=11)
    ax.set_title("Step 3 · boundary = perpendicular bisector")
    grid_axes(ax, xlim, ylim)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5)
    save(fig, "03_example1_steps.png")


# ============================================================ lesson 04 =====
def fig_example2():
    xlim, ylim = (-1, 5), (-1.6, 5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))

    ax = axes[0]
    w, b = np.array([1.0, 0.0]), -2.0
    draw_svm(ax, w, b, xlim, ylim)
    scatter(ax, X2, y2, labels=False)
    ring(ax, [[1, 1], [3, 1]], label=None)
    ax.scatter([0], [4], s=600, marker="x", c=BAD, lw=3, zorder=6)
    ax.annotate("(0,4) is +1 but lands on\nthe −1 side!  w·x+b = −2", (0, 4), (0.45, 4.35),
                color=BAD, fontsize=10, fontweight="bold")
    ax.set_title("Naive guess: bisect the closest pair  ✗")
    grid_axes(ax, xlim, ylim)

    ax = axes[1]
    w, b = np.array([1.0, 1.0]), -3.0
    draw_svm(ax, w, b, xlim, ylim)
    scatter(ax, X2, y2)
    ring(ax, [[1, 1], [0, 4], [3, 1]])
    for P, a in [((1, 1), "α = 1"), ((0, 4), "α = 1/3"), ((3, 1), "α = 2/3")]:
        ax.annotate(a, P, (P[0] + 0.25, P[1] - 0.45), fontsize=10.5, fontweight="bold")
    ax.text(2.2, 4.4, "x₁ + x₂ = 3", fontsize=11)
    ax.set_title("Correct answer: 3 support vectors  ✓")
    grid_axes(ax, xlim, ylim)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.5)
    save(fig, "04_example2.png")


# ============================================================ lesson 05 =====
def slack_segments(ax, X, y, w, b, label=True):
    for P, yi in zip(X, y):
        f = w @ P + b
        xi = max(0.0, 1 - yi * f)
        if xi > 1e-9:
            target = P + (yi - f) / (w @ w) * w
            # nudge sideways so collinear slack segments don't hide each other
            perp = np.array([-w[1], w[0]]) / np.linalg.norm(w) * 0.09 * yi
            col = POS if yi == 1 else NEG
            ax.plot(*np.c_[P + perp, target + perp], color=col, lw=2.6, zorder=2,
                    solid_capstyle="round")
            ax.text(*(P + [0.15, -0.38] if yi == 1 else P + [-0.75, 0.35]),
                    f"ξ={xi:.2g}", color=col, fontsize=10, fontweight="bold")


def fig_one_outlier():
    xlim, ylim = (-0.7, 5), (-0.7, 5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    for ax, (X, y, w, b, sv, title) in zip(axes, [
        (X1, y1, np.array([.5, .5]), -2.0, [[1, 1], [3, 3]],
         "Example 1: wide street, width 2.83"),
        (np.vstack([X1, [2.5, 2.5]]), np.append(y1, -1), np.array([2., 2.]), -11.0,
         [[2.5, 2.5], [3, 3]], "Add ONE noisy point → width 0.71"),
    ]):
        draw_svm(ax, w, b, xlim, ylim)
        scatter(ax, X, y, labels=False)
        ring(ax, sv, label=None)
        ax.set_title(title)
        grid_axes(ax, xlim, ylim)
    axes[1].annotate("one suspicious\nmeasurement", (2.5, 2.5), (-0.4, 3.6), color=BAD,
                     fontsize=10, fontweight="bold", arrowprops=dict(arrowstyle="->", color=BAD))
    save(fig, "05_one_outlier.png")


def fig_example3():
    xlim, ylim = (-0.7, 5), (-0.7, 5)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    for ax, (C, w, b) in zip(axes, [(1.0, np.array([.5, .5]), -2.0),
                                    (0.1, np.array([1 / 3, 1 / 3]), -4 / 3)]):
        draw_svm(ax, w, b, xlim, ylim)
        scatter(ax, X3, y3, labels=False)
        slack_segments(ax, X3, y3, w, b)
        on_or_inside = y3 * (X3 @ w + b) <= 1 + 1e-9
        ring(ax, X3[on_or_inside], label=None)
        width = 2 / np.linalg.norm(w)
        ax.set_title(f"C = {C}:  street width = {width:.2f}")
        grid_axes(ax, xlim, ylim)
    save(fig, "05_example3_soft_margin.png")


def fig_hinge():
    z = np.linspace(-2.5, 3, 500)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(-2.5, 0, color="#fbe3e1", alpha=0.7)
    ax.axvspan(0, 1, color=STREET, alpha=0.9)
    ax.plot(z, (z < 0).astype(float), color="#888", lw=2.5, label="0-1 loss (mistake counter)")
    ax.plot(z, np.maximum(0, 1 - z), color=POS, lw=3, label="hinge loss = max(0, 1 − y·f(x))")
    ax.text(-2.3, 3.1, "misclassified\n(ξ > 1)", color=BAD, fontsize=10)
    ax.text(0.05, 3.1, "inside the\nstreet\n(0<ξ≤1)", color="#8a6d00", fontsize=10)
    ax.text(1.5, 3.1, "safely outside\nthe street (ξ=0)", color="#2c7a2c", fontsize=10)
    ax.set_xlabel("y · f(x)   (how confidently correct the point is)")
    ax.set_ylabel("loss")
    ax.set_ylim(-0.2, 3.8)
    ax.set_title("Hinge loss: zero once a point is past its margin line")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)
    save(fig, "05_hinge_loss.png")


def anim_C_sweep():
    X, y = make_blobs(n_samples=60, centers=[[0, 0], [2.6, 2.4]], cluster_std=1.05,
                      random_state=7)
    y = np.where(y == 0, -1, 1)
    xlim = (X[:, 0].min() - 0.6, X[:, 0].max() + 0.6)
    ylim = (X[:, 1].min() - 0.6, X[:, 1].max() + 0.6)
    Cs = np.r_[np.logspace(-2.3, 2, 40), np.logspace(2, -2.3, 40)]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))

    def frame(i):
        ax.clear()
        C = Cs[i]
        m = SVC(kernel="linear", C=C).fit(X, y)
        w, b = m.coef_[0], m.intercept_[0]
        draw_svm(ax, w, b, xlim, ylim)
        scatter(ax, X, y, s=45, labels=False)
        ring(ax, X[m.support_], s=150, label=None)
        ax.set_title(f"C = {C:7.3f}   width = {2 / np.linalg.norm(w):.2f}   "
                     f"#SV = {len(m.support_)}", fontsize=11)
        ax.text(xlim[0] + 0.1, ylim[1] - 0.5,
                "small C → wide street, many violations OK" if C < 1 else
                "large C → narrow street, violations punished",
                fontsize=9.5, color="#444", bbox=dict(fc="white", ec="#ccc"))
        ax.set_xticks([]); ax.set_yticks([])

    anim = FuncAnimation(fig, frame, frames=len(Cs))
    anim.save(OUT / "05_C_sweep.gif", writer=PillowWriter(fps=10), dpi=75)
    plt.close(fig)
    print("wrote 05_C_sweep.gif")


# ============================================================ lesson 06 =====
def fig_example4():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.axhline(0, color="#999", lw=1)
    for xi, yi in zip(x4, y4):
        ax.scatter(xi, 0, c=POS if yi == 1 else NEG, marker="o" if yi == 1 else "s",
                   s=140, edgecolor="k", zorder=3)
    ax.set_ylim(-1, 1); ax.set_yticks([]); ax.set_xlim(-3.6, 3.6)
    ax.spines["left"].set_visible(False)
    ax.set_title("1-D data: no single cut point separates it")

    ax = axes[1]
    Z = np.c_[x4, x4 ** 2]
    w, b = np.array([0, 2 / 3]), -5 / 3
    draw_svm(ax, w, b, (-3.6, 3.6), (-0.8, 10))
    ax.set_aspect("auto")
    scatter(ax, Z, y4, s=110, labels=False)
    ring(ax, Z[[1, 2, 4, 5]], label=None)
    xs = np.linspace(-3.3, 3.3, 200)
    ax.plot(xs, xs ** 2, color="#bbb", lw=1, zorder=1)
    ax.text(-3.4, 2.75, "x² = 2.5", fontsize=11)
    ax.set_xlabel("$x$"); ax.set_ylabel("$x^2$")
    ax.set_title("Lift with φ(x) = (x, x²): now a straight line works")
    ax.grid(alpha=0.25)
    save(fig, "06_example4_kernel.png")


def anim_kernel_lift_1d():
    fig, ax = plt.subplots(figsize=(6.4, 5))
    lift = np.r_[np.zeros(8), np.linspace(0, 1, 30), np.ones(45)]
    r = np.sqrt(2.5)

    def frame(i):
        ax.clear()
        t = lift[i]
        z = t * x4 ** 2
        xs = np.linspace(-3.3, 3.3, 200)
        ax.plot(xs, t * xs ** 2, color="#ccc", lw=1)
        ax.axhline(0, color="#999", lw=1)
        for xi, zi, yi in zip(x4, z, y4):
            ax.scatter(xi, zi, c=POS if yi == 1 else NEG, marker="o" if yi == 1 else "s",
                       s=140, edgecolor="k", zorder=3)
        if i >= 38:
            a = min(1, (i - 38) / 8)
            ax.axhspan(1, 4, color=STREET, alpha=0.8 * a, zorder=0)
            ax.axhline(2.5, color="k", lw=2.2, alpha=a)
            ax.axhline(1, color=NEG, ls="--", alpha=a)
            ax.axhline(4, color=POS, ls="--", alpha=a)
        if i >= 50:
            a = min(1, (i - 50) / 8)
            for s in (-r, r):
                ax.plot([s, s], [0, 2.5], ":", color="k", alpha=a)
            ax.axvspan(-r, r, ymin=0, ymax=0.08, color=NEG, alpha=0.35 * a)
            ax.axvspan(-3.6, -r, ymin=0, ymax=0.08, color=POS, alpha=0.35 * a)
            ax.axvspan(r, 3.6, ymin=0, ymax=0.08, color=POS, alpha=0.35 * a)
            ax.text(0, -0.75, "back in 1-D: predict −1 when |x| < 1.58", ha="center",
                    fontsize=10, alpha=a)
        ax.set_xlim(-3.6, 3.6); ax.set_ylim(-1.0, 10)
        ax.set_title("Kernel trick: lift x → (x, x²), then cut with a line")
        ax.set_xlabel("x"); ax.set_ylabel("x²  (new feature)")

    anim = FuncAnimation(fig, frame, frames=len(lift))
    anim.save(OUT / "06_kernel_lift_1d.gif", writer=PillowWriter(fps=12), dpi=75)
    plt.close(fig)
    print("wrote 06_kernel_lift_1d.gif")


def anim_kernel_lift_3d():
    X, y = make_circles(n_samples=160, factor=0.35, noise=0.07, random_state=1)
    y = np.where(y == 1, -1, 1)   # inner circle = -1
    Z = (X ** 2).sum(1)
    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    n = 70
    lift = np.r_[np.zeros(6), np.linspace(0, 1, 24), np.ones(n - 30)]
    gx, gy = np.meshgrid(np.linspace(-1.3, 1.3, 10), np.linspace(-1.3, 1.3, 10))

    def frame(i):
        ax.clear()
        t = lift[i]
        ax.scatter(X[y == 1, 0], X[y == 1, 1], t * Z[y == 1], c=POS, s=14, depthshade=False)
        ax.scatter(X[y == -1, 0], X[y == -1, 1], t * Z[y == -1], c=NEG, s=14, marker="s",
                   depthshade=False)
        if i > 32:
            ax.plot_surface(gx, gy, np.full_like(gx, 0.45), alpha=0.25, color="#27ae60")
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_zlim(0, 1.6)
        ax.view_init(elev=8 + 22 * t, azim=-60 + 1.6 * i)
        ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.set_zlabel("z")
        ax.set_title("Circles: lift with z = x₁² + x₂²,\nthen a flat plane separates them")

    anim = FuncAnimation(fig, frame, frames=n)
    anim.save(OUT / "06_kernel_lift_3d.gif", writer=PillowWriter(fps=12), dpi=70)
    plt.close(fig)
    print("wrote 06_kernel_lift_3d.gif")


def plot_decision(ax, m, X, y, xlim, ylim, sv=True):
    xx, yy = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    f = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, f, levels=[-1e9, 0, 1e9], colors=["#d6e9f3", "#fbe0d8"], alpha=0.9)
    ax.contour(xx, yy, f, levels=[-1, 0, 1], colors=[NEG, "k", POS],
               linestyles=["--", "-", "--"], linewidths=[1, 1.8, 1])
    scatter(ax, X, y, s=18, labels=False)
    if sv:
        ax.scatter(*X[m.support_].T, s=55, facecolor="none", edgecolor="k", lw=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(xlim); ax.set_ylim(ylim)


def fig_kernels_compare():
    data = []
    X, yb = make_blobs(80, centers=[[-1, -1], [1.4, 1.2]], cluster_std=0.8, random_state=2)
    data.append(("linearly separable", X, np.where(yb == 0, -1, 1)))
    X, yb = make_moons(120, noise=0.15, random_state=0)
    data.append(("moons", X, np.where(yb == 0, -1, 1)))
    X, yb = make_circles(120, factor=0.4, noise=0.1, random_state=0)
    data.append(("circles", X, np.where(yb == 0, -1, 1)))
    kernels = [("linear", dict(kernel="linear", C=1)),
               ("polynomial (degree 3)", dict(kernel="poly", degree=3, coef0=1, C=1)),
               ("RBF (Gaussian)", dict(kernel="rbf", gamma=1, C=1))]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10.5))
    for i, (dname, X, y) in enumerate(data):
        xlim = (X[:, 0].min() - .4, X[:, 0].max() + .4)
        ylim = (X[:, 1].min() - .4, X[:, 1].max() + .4)
        for j, (kname, kw) in enumerate(kernels):
            m = SVC(**kw).fit(X, y)
            ax = axes[i, j]
            plot_decision(ax, m, X, y, xlim, ylim)
            ax.text(0.02, 0.02, f"train acc {m.score(X, y):.0%}", transform=ax.transAxes,
                    fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8))
            if i == 0:
                ax.set_title(kname)
            if j == 0:
                ax.set_ylabel(dname, fontsize=12, fontweight="bold")
    fig.suptitle("Same algorithm, different kernels", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "06_kernels_compare.png")


def fig_rbf_grid():
    X, yb = make_moons(120, noise=0.25, random_state=3)
    y = np.where(yb == 0, -1, 1)
    xlim = (X[:, 0].min() - .4, X[:, 0].max() + .4)
    ylim = (X[:, 1].min() - .4, X[:, 1].max() + .4)
    gammas, Cs = [0.1, 1, 10, 100], [0.1, 1, 100]
    fig, axes = plt.subplots(len(Cs), len(gammas), figsize=(13, 9.6))
    for i, C in enumerate(Cs):
        for j, g in enumerate(gammas):
            m = SVC(kernel="rbf", gamma=g, C=C).fit(X, y)
            ax = axes[i, j]
            plot_decision(ax, m, X, y, xlim, ylim, sv=False)
            ax.set_title(f"γ = {g},  C = {C}", fontsize=10.5)
            ax.text(0.02, 0.02, f"#SV={len(m.support_)}", transform=ax.transAxes, fontsize=9,
                    bbox=dict(fc="white", ec="none", alpha=0.8))
    fig.text(0.5, 0.005, "γ grows →  each point's influence gets more local (wigglier)",
             ha="center", fontsize=12)
    fig.text(0.003, 0.5, "C grows →  fewer violations tolerated", va="center",
             rotation=90, fontsize=12)
    fig.suptitle("RBF kernel: γ (reach of each point) and C (penalty) together",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.02, 0.02, 1, 1))
    save(fig, "06_rbf_gamma_C.png")


# ============================================================ lesson 08 =====
def anim_hinge_gd():
    X, y = make_blobs(n_samples=70, centers=[[0, 0], [3, 3]], cluster_std=0.9, random_state=4)
    y = np.where(y == 0, -1, 1)
    C, lr, epochs = 1.0, 0.002, 300
    w, b = np.array([-1.0, 0.6]), 0.0
    hist, losses = [], []
    for ep in range(epochs):
        mgn = y * (X @ w + b)
        act = mgn < 1
        loss = 0.5 * w @ w + C * np.maximum(0, 1 - mgn).sum()
        gw = w - C * (y[act, None] * X[act]).sum(0)
        gb = -C * y[act].sum()
        hist.append((w.copy(), b)); losses.append(loss)
        w, b = w - lr * gw, b - lr * gb
    idx = list(np.unique(np.r_[np.arange(0, 40, 1), np.geomspace(40, epochs - 1, 40).astype(int)]))
    idx += [idx[-1]] * 20
    ref = SVC(kernel="linear", C=C).fit(X, y)
    xlim = (X[:, 0].min() - 1, X[:, 0].max() + 1)
    ylim = (X[:, 1].min() - 1, X[:, 1].max() + 1)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1]})

    def frame(k):
        i = idx[k]
        ax.clear(); ax2.clear()
        w, b = hist[i]
        draw_svm(ax, w, b, xlim, ylim)
        scatter(ax, X, y, s=35, labels=False)
        viol = y * (X @ w + b) < 1
        ax.scatter(*X[viol].T, s=110, facecolor="none", edgecolor=BAD, lw=1.2)
        ax.set_title(f"step {i}:  {viol.sum()} points violate the margin")
        ax.set_xticks([]); ax.set_yticks([])
        ax2.plot(losses, color="#999")
        ax2.plot(losses[: i + 1], color=POS, lw=2)
        rw = ref.coef_[0]
        ref_loss = 0.5 * rw @ rw + C * np.maximum(0, 1 - y * ref.decision_function(X)).sum()
        ax2.axhline(ref_loss, ls="--", color="#27ae60")
        ax2.text(epochs * 0.35, ref_loss * 1.25, "optimum (from a QP solver)", color="#27ae60")
        ax2.set_yscale("log")
        ax2.set_xlabel("gradient step"); ax2.set_ylabel("½‖w‖² + C·Σ hinge")
        ax2.set_title("Objective going downhill")
        ax2.grid(alpha=0.3)

    anim = FuncAnimation(fig, frame, frames=len(idx))
    anim.save(OUT / "08_hinge_gradient_descent.gif", writer=PillowWriter(fps=10), dpi=75)
    plt.close(fig)
    print("wrote 08_hinge_gradient_descent.gif")


def smo_history(X, y, C=1.0, tol=1e-6, max_iter=10_000):
    """SMO with maximal-violating-pair selection (LIBSVM's basic rule).
    Records (alpha, b, pair) after every update. Same algorithm as notebook 01."""
    n = len(y)
    K = X @ X.T
    a, f0 = np.zeros(n), np.zeros(n)

    def bias(E_i, E_j):
        free = (a > 1e-8) & (a < C - 1e-8)
        return np.mean(y[free] - f0[free]) if free.any() else -(E_i + E_j) / 2

    hist = [(a.copy(), 0.0, None)]
    for _ in range(max_iter):
        E = f0 - y
        up = ((y == 1) & (a < C)) | ((y == -1) & (a > 0))
        low = ((y == 1) & (a > 0)) | ((y == -1) & (a < C))
        i = np.flatnonzero(up)[np.argmin(E[up])]
        j = np.flatnonzero(low)[np.argmax(E[low])]
        if E[j] - E[i] < tol:
            break
        eta = K[i, i] + K[j, j] - 2 * K[i, j]
        t = min((E[j] - E[i]) / max(eta, 1e-12),
                C - a[i] if y[i] == 1 else a[i],
                a[j] if y[j] == 1 else C - a[j])
        a[i] += y[i] * t
        a[j] -= y[j] * t
        f0 += t * (K[i] - K[j])
        E = f0 - y
        hist.append((a.copy(), bias(E[i], E[j]), (i, j)))
    return hist


def anim_smo():
    X, y = make_blobs(n_samples=24, centers=[[0, 0], [2.6, 2.6]], cluster_std=0.8, random_state=11)
    y = np.where(y == 0, -1, 1)
    C = 1.0
    hist = smo_history(X, y, C)
    idx = list(range(len(hist))) + [len(hist) - 1] * 15
    xlim = (X[:, 0].min() - 1, X[:, 0].max() + 1)
    ylim = (X[:, 1].min() - 1, X[:, 1].max() + 1)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})

    def frame(k):
        a, b, pair = hist[idx[k]]
        ax.clear(); ax2.clear()
        w = (a * y) @ X
        if np.linalg.norm(w) > 1e-9:
            draw_svm(ax, w, b, xlim, ylim)
        else:
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
        scatter(ax, X, y, s=45, labels=False)
        if pair is not None:
            ax.scatter(*X[list(pair)].T, s=260, facecolor="none", edgecolor="#27ae60", lw=2.5)
        ax.set_title(f"SMO update {idx[k]} / {len(hist) - 1}"
                     + ("  (green = pair just optimised)" if pair else ""), fontsize=10.5)
        ax.set_xticks([]); ax.set_yticks([])
        colors = [POS if yi == 1 else NEG for yi in y]
        bars = ax2.bar(range(len(a)), a, color=colors, edgecolor="k", lw=0.5)
        if pair is not None:
            for p in pair:
                bars[p].set_edgecolor("#27ae60"); bars[p].set_linewidth(2.5)
        ax2.axhline(C, ls="--", color="#555")
        ax2.text(0, C * 1.02, "C (upper limit)", fontsize=9)
        ax2.set_ylim(0, C * 1.15)
        ax2.set_xlabel("training point i"); ax2.set_ylabel("αᵢ")
        ax2.set_title("Lagrange multipliers α (non-zero ⇒ support vector)", fontsize=10.5)

    anim = FuncAnimation(fig, frame, frames=len(idx))
    anim.save(OUT / "08_smo.gif", writer=PillowWriter(fps=4), dpi=75)
    plt.close(fig)
    print("wrote 08_smo.gif  (", len(hist) - 1, "updates )")


if __name__ == "__main__":
    X, y = fig_many_lines()
    anim_widest_street(X, y)
    fig_anatomy()
    fig_example1()
    fig_example2()
    fig_one_outlier()
    fig_example3()
    fig_hinge()
    anim_C_sweep()
    fig_example4()
    anim_kernel_lift_1d()
    anim_kernel_lift_3d()
    fig_kernels_compare()
    fig_rbf_grid()
    anim_hinge_gd()
    anim_smo()
