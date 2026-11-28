"""
Build the SVM Colab notebooks from this single readable source file.

    python svm/scripts/build_notebooks.py            # writes svm/notebooks/*.ipynb (no outputs)
    python svm/scripts/build_notebooks.py --execute  # also runs them so GitHub shows the plots

Editing a notebook in Jupyter/Colab directly is fine too. This script just
makes the first version reproducible.
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB_DIR = HERE.parent / "notebooks"
REPO = "XenXeon/Backprop-to-Basics"   # replaced by tools/set_github_repo.py
BRANCH = "main"


def badge(name):
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/svm/notebooks/{name}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, tags=None):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if tags:
        c.metadata["tags"] = list(tags)
    return c


VOCAB = "../02-vocabulary.md"


def defs(rows):
    """Markdown cell: a table of formal definitions, each linking to the vocabulary page."""
    lines = ["### 📘 Definitions used in this notebook", "",
             f"Each term links to its full entry (with a plain-English explanation) on the [vocabulary page]({VOCAB}).", "",
             "| Term | Definition |", "|---|---|"]
    lines += [f"| [{t}]({VOCAB}#{a}) | {d} |" for t, a, d in rows]
    return md("\n".join(lines))


def box(title, text):
    return f"> 📘 **Definition: {title}.** {text}"


SETUP = r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC

np.set_printoptions(precision=4, suppress=True)
plt.rcParams["figure.dpi"] = 100
POS, NEG, STREET = "#E4572E", "#2E86AB", "#F3E9C6"


def plot_svm(X, y, f, sv=None, ax=None, title="", pad=1.0, legend=True):
    """Points + decision boundary (solid) + margins (dashed) + support vectors (rings).
    f is any function that maps an (n, 2) array to decision values."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    F = f(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, F, levels=[-1, 1], colors=[STREET], alpha=0.8)
    ax.contour(xx, yy, F, levels=[-1, 0, 1], colors=[NEG, "k", POS],
               linestyles=["--", "-", "--"], linewidths=[1.5, 2, 1.5])
    ax.scatter(*X[y == 1].T, c=POS, s=70, edgecolor="k", label="class +1", zorder=3)
    ax.scatter(*X[y == -1].T, c=NEG, s=70, marker="s", edgecolor="k", label="class −1", zorder=3)
    if sv is not None and np.any(sv):
        ax.scatter(*X[sv].T, s=260, facecolor="none", edgecolor="k", lw=1.8,
                   label="support vector", zorder=4)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_title(title)
    if legend:
        ax.legend(loc="best", fontsize=8)
    return ax
'''


# ============================================================ notebook 01 ===
def nb_from_scratch():
    name = "01_svm_from_scratch.ipynb"
    cells = [
        md(f"""
# SVM from scratch: checking every hand calculation in Python

{badge(name)}

This notebook is the companion to the lessons in the [SVM folder](../README.md). For each worked example we

1. reproduce the **hand-calculated numbers** with scikit-learn, and
2. build our **own solvers** (QP, SMO and gradient descent) to see how a computer finds the same answer.

| Section | Lesson |
|---|---|
| Example 1: 2 support vectors | [03](../03-example-1-hard-margin-2-support-vectors.md) |
| Example 2: 3 support vectors + **Solver 1: dual QP** | [04](../04-example-2-three-support-vectors-and-the-dual.md) |
| Example 3: soft margin, C, slack | [05](../05-example-3-soft-margin.md) |
| Example 4: kernel trick | [06](../06-example-4-kernel-trick.md) |
| **Solver 2: SMO** and **Solver 3: hinge-loss gradient descent** | [08](../08-how-computers-solve-svm.md) |

> **Running in Colab:** click *Runtime → Run all*. Everything needed is pre-installed.
"""),
        defs([
            ("Hard-margin SVM", "hard-margin-svm", r"$\min_{w,b}\tfrac12\lVert w\rVert^2$ s.t. $y_i(w\cdot x_i+b)\ge1$ for all $i$."),
            ("Soft-margin SVM", "soft-margin-svm", r"$\min_{w,b,\xi}\tfrac12\lVert w\rVert^2 + C\sum_i\xi_i$ s.t. $y_i(w\cdot x_i+b)\ge1-\xi_i$, $\xi_i\ge0$."),
            ("Slack variable", "slack-variable", r"$\xi_i\ge0$; at the optimum $\xi_i=\max(0,1-y_if(x_i))$."),
            ("C", "regularisation-parameter-c", r"weight of the total slack against $\tfrac12\lVert w\rVert^2$; the upper bound on each $\alpha_i$."),
            ("Lagrange multiplier", "lagrange-multiplier", r"$\alpha_i\ge0$ attached to the constraint of example $i$."),
            ("Support vector", "support-vector", r"a training point with $\alpha_i>0$ at the optimum."),
            ("Dual problem", "dual-problem", r"$\max_\alpha\sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_jK(x_i,x_j)$ s.t. $0\le\alpha_i\le C$, $\sum_i\alpha_iy_i=0$."),
            ("Strong duality", "weak-and-strong-duality", "optimal primal value = optimal dual value."),
            ("KKT conditions", "kkt-conditions", "stationarity, primal feasibility, dual feasibility, complementary slackness; necessary and sufficient for optimality of an SVM."),
            ("Kernel", "kernel", r"$K(x,z)=\varphi(x)\cdot\varphi(z)$ for some feature map $\varphi$."),
            ("SMO", "sequential-minimal-optimisation-smo", "iteratively optimise the dual over two multipliers at a time, in closed form, until KKT holds."),
            ("Sub-gradient", "sub-gradient", r"$s$ with $J(v)\ge J(u)+s\cdot(v-u)$ for all $v$; replaces the gradient at kinks."),
        ]),
        code(SETUP),

        # ------------------------------------------------------------ Ex 1
        md(r"""
## Example 1: hard margin with two support vectors

Hand result: $w = (\tfrac12, \tfrac12)$, $b = -2$, support vectors A(1,1) and D(3,3), $\alpha_A=\alpha_D=\tfrac14$, width $2\sqrt2\approx2.83$.

scikit-learn's `SVC` is a soft-margin SVM. A **huge C** makes violations infinitely expensive, which is the hard margin.
"""),
        code(r'''
X1 = np.array([[1, 1], [0, 1], [1, 0], [3, 3], [4, 3], [3, 4]], dtype=float)
y1 = np.array([-1, -1, -1, 1, 1, 1])
names1 = list("ABCDEF")

m1 = SVC(kernel="linear", C=1e6, tol=1e-8).fit(X1, y1)
w, b = m1.coef_[0], m1.intercept_[0]
print("w =", w, "  b =", round(b, 4))
print("support vectors:", [names1[i] for i in m1.support_])
print("alphas         :", np.abs(m1.dual_coef_[0]))   # dual_coef_ stores alpha_i * y_i
print("margin width   :", 2 / np.linalg.norm(w), " (hand: 2*sqrt(2) =", 2 * np.sqrt(2), ")")
'''),
        md("The *check every point* table from Step 6 of the lesson:"),
        code(r'''
f1 = X1 @ w + b
pd.DataFrame({"point": names1, "x1": X1[:, 0], "x2": X1[:, 1], "y": y1,
              "f(x)": f1.round(3), "y*f(x)": (y1 * f1).round(3)})
'''),
        code(r'''
plot_svm(X1, y1, lambda P: P @ w + b, sv=m1.support_, title="Example 1")
plt.show()
'''),

        # ------------------------------------------------------------ Ex 2
        md(r"""
## Example 2: three support vectors

First, the naive *bisect-the-closest-pair* guess $x_1 = 2$ (i.e. $w=(1,0), b=-2$), and why it fails:
"""),
        code(r'''
X2 = np.array([[1, 1], [0, 0], [0, 1], [2, -1], [0, 4], [3, 1], [3, 3], [4, 2]], dtype=float)
y2 = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
names2 = list("ABCDEFGH")

w_naive, b_naive = np.array([1.0, 0.0]), -2.0
yf = y2 * (X2 @ w_naive + b_naive)
for n_, v in zip(names2, yf):
    print(f"{n_}: y*f = {v:+.1f}", "  <-- VIOLATION" if v < 1 else "")
'''),
        md("Now the real SVM. Hand result: $w=(1,1)$, $b=-3$, $\\alpha_A = 1,\\ \\alpha_E=\\tfrac13,\\ \\alpha_F=\\tfrac23$."),
        code(r'''
m2 = SVC(kernel="linear", C=1e6, tol=1e-8).fit(X2, y2)
w2, b2 = m2.coef_[0], m2.intercept_[0]
print("w =", w2, "  b =", round(b2, 4))
for i, a in zip(m2.support_, np.abs(m2.dual_coef_[0])):
    print(f"  support vector {names2[i]} {X2[i]}  alpha = {a:.4f}")
plot_svm(X2, y2, lambda P: P @ w2 + b2, sv=m2.support_, title="Example 2", pad=1.2)
plt.show()
'''),
        md(r"""
### Solver 1: solve the dual ourselves with a generic optimiser

The dual problem from the lesson:

$$\max_\alpha\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,K(x_i,x_j)\quad\text{s.t.}\quad 0\le\alpha_i\le C,\ \ \sum_i\alpha_iy_i=0$$

`scipy.optimize.minimize` *minimises*, so we minimise the negative. `C=None` means hard margin (no upper bound).

> 📘 **Definition: SLSQP** (*Sequential Least-Squares Quadratic Programming*). A general-purpose method in SciPy for minimising a smooth function subject to equality and inequality constraints and bounds. It repeatedly solves a quadratic approximation of the problem.
>
> 📘 **Definition: `dual_coef_`.** The scikit-learn attribute that stores $\alpha_i y_i$ for each support vector. So $\alpha_i$ = `abs(dual_coef_)`.
"""),
        code(r'''
from scipy.optimize import minimize


def linear_kernel(A, B):
    return A @ B.T


def svm_dual_qp(X, y, C=None, kernel=linear_kernel):
    """Solve the SVM dual with SLSQP. Returns (alpha, b)."""
    n = len(y)
    K = kernel(X, X)
    Q = (y[:, None] * y[None, :]) * K
    objective = lambda a: 0.5 * a @ Q @ a - a.sum()
    gradient = lambda a: Q @ a - np.ones(n)
    balance = {"type": "eq", "fun": lambda a: a @ y, "jac": lambda a: y.astype(float)}
    res = minimize(objective, np.zeros(n), jac=gradient, method="SLSQP",
                   bounds=[(0, C)] * n, constraints=[balance],
                   options={"ftol": 1e-12, "maxiter": 2000})
    a = np.where(res.x > 1e-6, res.x, 0.0)
    upper = np.inf if C is None else C
    free = (a > 1e-6) & (a < upper - 1e-6)        # free SVs lie exactly on the margin
    b = np.mean(y[free] - (a * y) @ K[:, free])
    return a, b


alpha, b_qp = svm_dual_qp(X2, y2)
w_qp = (alpha * y2) @ X2                             # w = sum alpha_i y_i x_i
print("alpha =", alpha.round(4))
print("w =", w_qp.round(4), "  b =", round(b_qp, 4))
'''),
        md("**Strong duality check:** the primal value $\\tfrac12\\lVert w\\rVert^2$ equals the dual value $\\sum\\alpha_i - \\tfrac12\\lVert w\\rVert^2$ (both should be 1)."),
        code(r'''
primal = 0.5 * w_qp @ w_qp
dual = alpha.sum() - 0.5 * w_qp @ w_qp
print(f"primal = {primal:.4f}   dual = {dual:.4f}")
'''),

        # ------------------------------------------------------------ Ex 3
        md(r"""
## Example 3: soft margin

**Part A:** one noisy point O₁ = (2.5, 2.5) with label −1 makes the hard-margin street collapse from 2.83 to 0.71:
"""),
        code(r'''
X3a = np.vstack([X1, [2.5, 2.5]])
y3a = np.r_[y1, -1]
m = SVC(kernel="linear", C=1e6, tol=1e-8).fit(X3a, y3a)
print("w =", m.coef_[0], " b =", m.intercept_[0].round(4),
      " width =", (2 / np.linalg.norm(m.coef_[0])).round(3))
'''),
        md("**Part B:** add O₂ = (1.5, 1.5) with label +1. Now the data isn't separable at all. Here's the soft-margin solution for many values of C (compare with the *full picture* table in the lesson):"),
        code(r'''
X3 = np.vstack([X1, [2.5, 2.5], [1.5, 1.5]])
y3 = np.r_[y1, -1, 1]
names3 = names1 + ["O1", "O2"]


def soft_cost(w, b, C, X=X3, y=y3):
    slack = np.maximum(0, 1 - y * (X @ w + b))
    return 0.5 * w @ w + C * slack.sum(), slack


rows = []
for C in [0.05, 0.1, 0.2, 1 / 3, 0.4, 0.5, 1, 10, 1000]:
    m = SVC(kernel="linear", C=C, tol=1e-8).fit(X3, y3)
    w_, b_ = m.coef_[0], m.intercept_[0]
    cost, slack = soft_cost(w_, b_, C)
    rows.append({"C": round(C, 4), "w": w_.round(4), "b": round(b_, 4),
                 "width": round(2 / np.linalg.norm(w_), 3),
                 "total slack": round(slack.sum(), 3), "cost": round(cost, 4)})
pd.DataFrame(rows)
'''),
        md("The **by-hand candidate table** (Part D of the lesson):"),
        code(r'''
candidates = {"1 · medium (w=½,½  b=-2)": (np.array([0.5, 0.5]), -2.0),
              "2 · wide   (w=⅓,⅓  b=-4/3)": (np.array([1 / 3, 1 / 3]), -4 / 3),
              "3 · narrow (w=2,2  b=-11)": (np.array([2.0, 2.0]), -11.0)}
table = []
for label, (w_, b_) in candidates.items():
    row = {"candidate": label}
    for C in (1, 0.1):
        row[f"cost @ C={C}"] = round(soft_cost(w_, b_, C)[0], 3)
    table.append(row)
pd.DataFrame(table)
'''),
        md("Slacks and α's at C = 1 (hand: $\\xi_{O_1}=\\xi_{O_2}=1.5$, $\\alpha_A=\\alpha_D=\\tfrac34$, $\\alpha_{O_1}=\\alpha_{O_2}=1$). Our own QP solver agrees:"),
        code(r'''
alpha3, b3 = svm_dual_qp(X3, y3, C=1.0)
w3 = (alpha3 * y3) @ X3
_, slack3 = soft_cost(w3, b3, 1.0)
print("w =", w3.round(4), "  b =", round(b3, 4))
pd.DataFrame({"point": names3, "alpha": alpha3.round(4), "slack xi": slack3.round(4)})
'''),
        md("**Drag the slider** (works in Colab and Jupyter) to watch the street, the slacks and the α's change with C:"),
        code(r'''
from ipywidgets import interact, FloatLogSlider


@interact(C=FloatLogSlider(value=1.0, base=10, min=-2, max=2, step=0.05, description="C"))
def explore_C(C):
    m = SVC(kernel="linear", C=C, tol=1e-8).fit(X3, y3)
    w_, b_ = m.coef_[0], m.intercept_[0]
    cost, slack = soft_cost(w_, b_, C)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    plot_svm(X3, y3, lambda P: P @ w_ + b_, sv=m.support_, ax=ax,
             title=f"C={C:.3g}  width={2/np.linalg.norm(w_):.2f}  cost={cost:.3f}")
    a = np.zeros(len(y3)); a[m.support_] = np.abs(m.dual_coef_[0])
    ax2.bar(names3, a, color=[POS if v == 1 else NEG for v in y3], edgecolor="k")
    ax2.axhline(C, ls="--", color="gray"); ax2.set_title("alpha_i  (dashed line = C)")
    plt.show()
''', tags=["interactive"]),
        md("If you're reading this on GitHub (where sliders don't run), here are three snapshots:"),
        code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, C in zip(axes, [0.1, 0.4, 1.0]):
    m = SVC(kernel="linear", C=C, tol=1e-8).fit(X3, y3)
    w_, b_ = m.coef_[0], m.intercept_[0]
    plot_svm(X3, y3, lambda P: P @ w_ + b_, sv=m.support_, ax=ax, legend=False,
             title=f"C = {C}:  width = {2/np.linalg.norm(w_):.2f}")
plt.show()
'''),

        # ------------------------------------------------------------ Ex 4
        md(r"""
## Example 4: the kernel trick

Our kernel is $K(x,z) = xz + x^2z^2$, which is the dot product after lifting $x\mapsto(x, x^2)$. scikit-learn accepts any Python function as a kernel.
"""),
        code(r'''
x4 = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
y4 = np.array([1, 1, -1, -1, -1, 1, 1])


def k_example4(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)
    return A @ B.T + (A ** 2) @ (B ** 2).T


m4 = SVC(kernel=k_example4, C=1e6, tol=1e-8).fit(x4[:, None], y4)
print("b =", m4.intercept_.round(4), " (hand: -5/3 =", round(-5 / 3, 4), ")")
print("support vectors:", x4[m4.support_])
print("f(0.5) =", m4.decision_function([[0.5]]).round(4), " (hand: -1.5)")
'''),
        md("Same problem solved by **explicitly lifting** the data and using a *linear* SVM. Hand result: $w=(0, \\tfrac23)$, $b=-\\tfrac53$."),
        code(r'''
Z = np.c_[x4, x4 ** 2]
m4_lift = SVC(kernel="linear", C=1e6, tol=1e-8).fit(Z, y4)
print("w =", m4_lift.coef_[0].round(4), "  b =", m4_lift.intercept_.round(4))

xs = np.linspace(-3.5, 3.5, 400)
plt.figure(figsize=(8, 3.5))
plt.plot(xs, m4.decision_function(xs[:, None]), color="k", label="f(x) via the kernel")
plt.axhline(0, color="gray", lw=0.8)
plt.axhspan(-1, 1, color=STREET, alpha=0.8)
plt.scatter(x4, np.zeros_like(x4), c=[POS if v == 1 else NEG for v in y4], s=80, edgecolor="k", zorder=3)
for r in (-np.sqrt(2.5), np.sqrt(2.5)):
    plt.axvline(r, ls=":", color="k")
plt.title("Decision function in 1-D: two cut points at ±√2.5 ≈ ±1.58")
plt.legend(); plt.show()
'''),

        # ------------------------------------------------------------ SMO
        md(r"""
## Solver 2: SMO (how LIBSVM / `SVC` works)

Pick the two α's that break the KKT conditions the most (the **maximal violating pair**, the rule LIBSVM is built on), solve that 2-variable problem with a formula, clip to $[0, C]$, repeat. The update is exactly the one in [lesson 08](../08-how-computers-solve-svm.md#one-smo-step): $\alpha_j \leftarrow \alpha_j + y_j(E_i - E_j)/\eta$.

> 📘 **Definition: Error $E_k$.** $E_k = f(x_k) - y_k$, the current score minus the label.
>
> 📘 **Definition: Maximal violating pair.** Among the multipliers that may increase ($i$) or decrease ($j$) without leaving the box, the pair with the largest error gap $E_j - E_i$. When that gap is below a tolerance, every example satisfies KKT, and the current α is optimal.
"""),
        code(r'''
def smo(X, y, C=1.0, kernel=linear_kernel, tol=1e-6, max_iter=100_000):
    n = len(y)
    K = kernel(X, X)
    a = np.zeros(n)
    f0 = np.zeros(n)                       # f(x_k) without b:  sum_s a_s y_s K(x_s, x_k)
    for it in range(max_iter):
        E = f0 - y                         # errors E_k (b cancels in E_i - E_j, so we leave it out)
        up = ((y == 1) & (a < C)) | ((y == -1) & (a > 0))    # alphas allowed to move one way
        low = ((y == 1) & (a > 0)) | ((y == -1) & (a < C))   # ...and the other way
        i = np.flatnonzero(up)[np.argmin(E[up])]
        j = np.flatnonzero(low)[np.argmax(E[low])]
        gap = E[j] - E[i]                  # how badly this pair violates KKT
        if gap < tol:                      # every point satisfies KKT -> optimal
            break
        eta = K[i, i] + K[j, j] - 2 * K[i, j]                 # curvature along the pair
        t = gap / max(eta, 1e-12)          # unconstrained best step
        t = min(t, C - a[i] if y[i] == 1 else a[i],          # clip so both alphas stay in [0, C]
                   a[j] if y[j] == 1 else C - a[j])
        a[i] += y[i] * t                   # these two moves keep sum(alpha * y) = 0
        a[j] -= y[j] * t
        f0 += t * (K[i] - K[j])
    free = (a > 1e-8) & (a < C - 1e-8)     # free SVs sit exactly on the margin
    b = np.mean(y[free] - f0[free]) if free.any() else -(E[i] + E[j]) / 2
    return a, b, it
'''),
        code(r'''
from sklearn.datasets import make_blobs

Xb, yb = make_blobs(n_samples=80, centers=[[0, 0], [3, 3]], cluster_std=1.0, random_state=4)
yb = np.where(yb == 0, -1, 1)

a_smo, b_smo, n_iter = smo(Xb, yb, C=1.0)
w_smo = (a_smo * yb) @ Xb
ref = SVC(kernel="linear", C=1.0, tol=1e-6).fit(Xb, yb)
print(f"SMO finished after {n_iter} pair updates")
print("SMO (ours):  w =", w_smo.round(3), " b =", round(b_smo, 3), " #SV =", (a_smo > 1e-6).sum())
print("sklearn SVC: w =", ref.coef_[0].round(3), " b =", ref.intercept_[0].round(3), " #SV =", len(ref.support_))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
plot_svm(Xb, yb, lambda P: P @ w_smo + b_smo, sv=a_smo > 1e-6, ax=axes[0], title="our SMO", legend=False)
plot_svm(Xb, yb, ref.decision_function, sv=ref.support_, ax=axes[1], title="scikit-learn SVC", legend=False)
plt.show()
'''),

        # ------------------------------------------------------------ GD
        md(r"""
## Solver 3: Sub-gradient descent on the hinge loss (how linear SVMs scale)

Minimise $J(w,b)=\tfrac12\lVert w\rVert^2 + C\sum_i\max(0, 1-y_i(w\cdot x_i+b))$ directly. Only margin violators contribute to the gradient.
"""),
        code(r'''
def svm_hinge_gd(X, y, C=1.0, lr=0.0005, steps=20_000):
    w, b = np.zeros(X.shape[1]), 0.0
    history = []
    for t in range(steps):
        margins = y * (X @ w + b)
        viol = margins < 1                               # points inside the street / wrong side
        J = 0.5 * w @ w + C * np.maximum(0, 1 - margins).sum()
        history.append(J)
        grad_w = w - C * (y[viol, None] * X[viol]).sum(axis=0)
        grad_b = -C * y[viol].sum()
        w, b = w - lr * grad_w, b - lr * grad_b
    return w, b, history


w_gd, b_gd, hist = svm_hinge_gd(Xb, yb, C=1.0)
print("gradient descent: w =", w_gd.round(3), " b =", round(b_gd, 3))
print("sklearn SVC:      w =", ref.coef_[0].round(3), " b =", ref.intercept_[0].round(3))

J_ref = 0.5 * ref.coef_[0] @ ref.coef_[0] + np.maximum(0, 1 - yb * ref.decision_function(Xb)).sum()
plt.figure(figsize=(7, 3.5))
plt.semilogy(hist, label="our gradient descent")
plt.axhline(J_ref, ls="--", color="green", label="optimum (SVC)")
plt.xlabel("step"); plt.ylabel("objective J"); plt.legend(); plt.title("Hinge-loss objective going down")
plt.show()
'''),
        md(r"""
### Why scikit-learn has *two* SVM classes

`SVC` (SMO, works on the $n\times n$ kernel matrix) vs `LinearSVC` (LIBLINEAR, works in the primal). On noisy, overlapping data (lots of support vectors), watch the time as $n$ doubles:
"""),
        code(r'''
import time
from sklearn.datasets import make_classification
from sklearn.svm import LinearSVC

for n in [2000, 4000, 8000]:
    Xn, yn = make_classification(n_samples=n, n_features=20, n_informative=5, flip_y=0.1, random_state=0)
    t0 = time.perf_counter(); SVC(kernel="linear", C=1).fit(Xn, yn); t_svc = time.perf_counter() - t0
    t0 = time.perf_counter(); LinearSVC(C=1).fit(Xn, yn); t_lin = time.perf_counter() - t0
    print(f"n={n:6d}   SVC(linear): {t_svc:6.2f}s   LinearSVC: {t_lin:6.3f}s")
'''),
        md("""
## What next?

* [Notebook 02](02_svm_easy_dataset.ipynb): SVMs on the Iris flowers and on curved toy datasets, with sliders.
* [Notebook 03](03_svm_real_world_breast_cancer.ipynb): a complete real-world project (breast-cancer diagnosis).
* [Exercises](../09-exercises.md): change `X1`/`y1` in this notebook to check your answers.
"""),
    ]
    return name, cells


# ============================================================ notebook 02 ===
def nb_easy():
    name = "02_svm_easy_dataset.ipynb"
    cells = [
        md(f"""
# SVM on an easy dataset: Iris flowers 🌸, then curved toy data

{badge(name)}

**What you'll practise:** training an SVM with scikit-learn, reading its support vectors, choosing C, seeing why scaling matters, multi-class SVMs, and kernels on non-linear data.

The **Iris** dataset (150 flowers, 3 species, 4 measurements in cm) is the "hello world" of classification.
We use only **two features** (petal length and width) so everything can be drawn.
"""),
        defs([
            ("Linearly separable", "linearly-separable", r"there exist $w,b$ with $y_i(w\cdot x_i+b)>0$ for every training example."),
            ("Support vector", "support-vector", r"a training point with $\alpha_i>0$ at the optimum; the boundary depends only on these points."),
            ("C", "regularisation-parameter-c", "the price per unit of margin violation in the soft-margin SVM."),
            ("Training / test set", "training-validation-and-test-sets", "data used to fit the model / data held back, untouched, to measure performance on unseen examples."),
            ("Accuracy", "accuracy-precision-recall-specificity", "fraction of examples classified correctly."),
            ("k-fold cross-validation", "k-fold-cross-validation", "split the data into $k$ folds; train on $k-1$, score on the remaining one, rotate, and average the $k$ scores."),
            ("Standardisation", "standardisation-feature-scaling", r"replace each feature $x_j$ by $(x_j-\mu_j)/\sigma_j$ using training-set mean and standard deviation."),
            ("One-vs-one", "one-vs-one-and-one-vs-rest", "for $K$ classes, train one binary SVM per pair of classes ($K(K-1)/2$ in total) and predict by majority vote."),
            ("Kernel", "kernel", r"$K(x,z)=\varphi(x)\cdot\varphi(z)$ for some feature map $\varphi$."),
            ("RBF kernel", "rbf-gaussian-kernel", r"$K(x,z)=\exp(-\gamma\lVert x-z\rVert^2)$, $\gamma>0$."),
            ("Overfitting", "overfitting-and-underfitting", "fitting the training data (including noise) much better than new data."),
        ]),
        code(SETUP),
        code(r'''
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris(as_frame=True)
df = iris.frame
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
df.head()
'''),
        code(r'''
fig, ax = plt.subplots(figsize=(6, 4.5))
for sp, c, mk in zip(iris.target_names, ["#7b9e3e", NEG, POS], ["^", "s", "o"]):
    d = df[df.species == sp]
    ax.scatter(d["petal length (cm)"], d["petal width (cm)"], c=c, marker=mk, edgecolor="k", label=sp)
ax.set_xlabel("petal length (cm)"); ax.set_ylabel("petal width (cm)"); ax.legend(); plt.show()
'''),
        md(r"""
## 1 · Easy case: *setosa* vs *versicolor* (perfectly separable)

Like [Example 1](../03-example-1-hard-margin-2-support-vectors.md): a hard margin exists, and only a few flowers become support vectors.
"""),
        code(r'''
cols = ["petal length (cm)", "petal width (cm)"]
d = df[df.species.isin(["setosa", "versicolor"])]
X = d[cols].to_numpy()
y = np.where(d.species == "versicolor", 1, -1)

m = SVC(kernel="linear", C=1e6).fit(X, y)
w, b = m.coef_[0], m.intercept_[0]
print(f"w = {w.round(3)}, b = {b:.3f}")
print(f"{len(m.support_)} support vectors out of {len(y)} flowers:\n", m.support_vectors_)
print("street width (cm):", round(2 / np.linalg.norm(w), 3))
plot_svm(X, y, m.decision_function, sv=m.support_, title="setosa (−1) vs versicolor (+1)", pad=0.4)
plt.xlabel(cols[0]); plt.ylabel(cols[1]); plt.show()
'''),
        md(r"""
**Try it:** delete any flower that is *not* a support vector and retrain. The line doesn't move. Delete a support vector and it does.
"""),
        code(r'''
keep = np.ones(len(y), bool)
non_sv = np.setdiff1d(np.arange(len(y)), m.support_)
keep[non_sv[:40]] = False                         # throw away 40 non-support-vector flowers
m_small = SVC(kernel="linear", C=1e6).fit(X[keep], y[keep])
print("before:", m.coef_[0].round(4), round(m.intercept_[0], 4))
print("after :", m_small.coef_[0].round(4), round(m_small.intercept_[0], 4), "  (identical)")
'''),
        md(r"""
## 2 · Harder case: *versicolor* vs *virginica* (they overlap)

No line separates them perfectly, so we need a **soft margin** ([Example 3](../05-example-3-soft-margin.md)). We hold out 30% of the flowers to measure accuracy honestly.

> 📘 **Definition: Stratified split.** A train/test split (or CV fold) in which each class makes up the same proportion of every part as of the whole dataset (`stratify=y`).
"""),
        code(r'''
d = df[df.species.isin(["versicolor", "virginica"])]
X = d[cols].to_numpy()
y = np.where(d.species == "virginica", 1, -1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, C in zip(axes, [0.01, 1, 100]):
    m = SVC(kernel="linear", C=C).fit(X_tr, y_tr)
    plot_svm(X_tr, y_tr, m.decision_function, sv=m.support_, ax=ax, pad=0.3, legend=False,
             title=f"C={C}: {len(m.support_)} SVs, test acc {m.score(X_te, y_te):.0%}")
plt.show()
'''),
        code(r'''
from sklearn.model_selection import cross_val_score

Cs = np.logspace(-3, 3, 13)
scores = [cross_val_score(SVC(kernel="linear", C=C), X, y, cv=5).mean() for C in Cs]
plt.figure(figsize=(7, 3.5))
plt.semilogx(Cs, scores, "o-")
plt.xlabel("C"); plt.ylabel("5-fold CV accuracy"); plt.title("Choosing C by cross-validation"); plt.grid(alpha=.3)
plt.show()
print(pd.Series(np.round(scores, 3), index=Cs.round(3), name="CV accuracy").to_string())
'''),
        md(r"""
The curve is almost **flat**: with only two clean features, any C from 0.001 to 1000 gives about 94% accuracy. On harder data (as in the [real-world notebook](03_svm_real_world_breast_cancer.ipynb)) C matters much more, and the same cross-validation recipe finds the sweet spot.

## 3 · Why scaling matters

Use all four measurements, but pretend one lab recorded **sepal length in micrometres** instead of centimetres. Nothing about the flowers changed, but now one feature is ~10 000× bigger than the others and dominates every distance the SVM computes:
"""),
        code(r'''
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X4 = d[iris.feature_names].to_numpy().copy()
X4[:, 0] *= 10_000                                   # sepal length: cm -> micrometres
for label, model in [("raw features ", SVC(kernel="rbf", C=1)),
                     ("standardised ", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1)))]:
    print(label, "CV accuracy:", cross_val_score(model, X4, y, cv=5).mean().round(3))
'''),
        md(r"""
With mixed units the features get wildly different weight in every distance. Standardising (mean 0, std 1) fixes it. **Always put a `StandardScaler` in a pipeline with your SVM.**

## 4 · All three species: multi-class SVM

SVMs are binary. `SVC` handles 3 classes by training **one SVM per pair** (setosa-vs-versicolor, setosa-vs-virginica, versicolor-vs-virginica) and letting them vote.
"""),
        code(r'''
X = df[cols].to_numpy(); y = df["target"].to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1)).fit(X_tr, y_tr)
print("test accuracy:", clf.score(X_te, y_te))

xx, yy = np.meshgrid(np.linspace(0.5, 7.5, 400), np.linspace(-0.2, 2.8, 400))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.figure(figsize=(6.5, 4.5))
plt.contourf(xx, yy, Z, alpha=0.25, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#7b9e3e", NEG, POS])
for k, (c, mk) in enumerate(zip(["#7b9e3e", NEG, POS], ["^", "s", "o"])):
    plt.scatter(*X[y == k].T, c=c, marker=mk, edgecolor="k", label=iris.target_names[k])
plt.xlabel(cols[0]); plt.ylabel(cols[1]); plt.legend(); plt.title("3-class linear SVM (one-vs-one)")
plt.show()
'''),
        md(r"""
## 5 · Curved boundaries: kernels on moons and circles

Like [Example 4](../06-example-4-kernel-trick.md): a linear SVM can't separate these datasets, but RBF and polynomial kernels can.
"""),
        code(r'''
from sklearn.datasets import make_moons, make_circles

datasets = {"moons": make_moons(200, noise=0.2, random_state=0),
            "circles": make_circles(200, factor=0.4, noise=0.1, random_state=0)}
kernels = {"linear": SVC(kernel="linear", C=1),
           "poly (d=3)": SVC(kernel="poly", degree=3, coef0=1, C=1),
           "RBF": SVC(kernel="rbf", gamma=1, C=1)}
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
for r, (dname, (X, y)) in enumerate(datasets.items()):
    y = np.where(y == 1, 1, -1)
    for c, (kname, model) in enumerate(kernels.items()):
        model.fit(X, y)
        acc = cross_val_score(model, X, y, cv=5).mean()
        plot_svm(X, y, model.decision_function, sv=model.support_, ax=axes[r, c], pad=0.4, legend=False,
                 title=f"{dname} · {kname} · CV acc {acc:.0%}")
plt.show()
'''),
        md("**Drag the sliders** to feel how γ and C shape the RBF boundary (Colab/Jupyter only):"),
        code(r'''
from ipywidgets import interact, FloatLogSlider, Dropdown

X_moons, y_moons = make_moons(200, noise=0.25, random_state=3)
y_moons = np.where(y_moons == 1, 1, -1)


@interact(gamma=FloatLogSlider(value=1, base=10, min=-2, max=2, step=0.1),
          C=FloatLogSlider(value=1, base=10, min=-2, max=3, step=0.1))
def explore_rbf(gamma, C):
    m = SVC(kernel="rbf", gamma=gamma, C=C).fit(X_moons, y_moons)
    acc = cross_val_score(m, X_moons, y_moons, cv=5).mean()
    plot_svm(X_moons, y_moons, m.decision_function, sv=m.support_, pad=0.4,
             title=f"γ={gamma:.3g}, C={C:.3g}: {len(m.support_)} SVs, CV acc {acc:.0%}")
    plt.show()
''', tags=["interactive"]),
        md(r"""
## Recap

* A linear SVM on separable data uses just a handful of **support vectors**.
* Overlapping classes need a **soft margin**. Pick **C** by cross-validation.
* **Scale** your features.
* Multi-class works out of the box (one-vs-one).
* **Kernels** give curved boundaries. γ controls how wiggly they are.

➡ Next: [Notebook 03, a real-world project](03_svm_real_world_breast_cancer.ipynb)
"""),
    ]
    return name, cells


# ============================================================ notebook 03 ===
def nb_real_world():
    name = "03_svm_real_world_breast_cancer.ipynb"
    cells = [
        md(f"""
# Real-world SVM: diagnosing breast cancer from cell measurements 🩺

{badge(name)}

**Dataset:** *Breast Cancer Wisconsin (Diagnostic)* (UCI, 1995), shipped with scikit-learn. A fine-needle aspirate of a breast mass is imaged, and **30 numbers** describe the cell nuclei (radius, texture, smoothness, …). Each of the **569 cases** is **malignant** or **benign**.

**Goal:** predict the diagnosis, and do it the way a real project should:

1. Explore the data
2. Split train/test properly
3. Build a pipeline (scaling + SVM)
4. Linear SVM, and read what it learned
5. RBF SVM, tuning C and γ with cross-validation
6. Evaluate honestly on the held-out test set
7. Use the **decision score** to flag uncertain cases and trade off false negatives

> ⚠️ This is an educational exercise, not a medical tool.
"""),
        defs([
            ("Training / test set", "training-validation-and-test-sets", "data used to fit the model / data held back, untouched until the end, to estimate performance on unseen patients."),
            ("Standardisation", "standardisation-feature-scaling", r"$x_j\mapsto(x_j-\mu_j)/\sigma_j$ with mean and standard deviation from the training set."),
            ("Data leakage", "data-leakage", "using information from validation/test data during training or tuning; inflates scores."),
            ("k-fold cross-validation", "k-fold-cross-validation", "average score over $k$ train/validate rotations of the training data."),
            ("Hyperparameter", "hyperparameter", "a setting chosen before training, not learned (here C and γ)."),
            ("Grid search", "grid-search", "cross-validate every combination of hyperparameter values in a grid and keep the best."),
            ("Confusion matrix", "confusion-matrix", "2×2 table of counts TP, FP, TN, FN."),
            ("Precision / recall / specificity", "accuracy-precision-recall-specificity", r"$\frac{TP}{TP+FP}$ / $\frac{TP}{TP+FN}$ / $\frac{TN}{TN+FP}$."),
            ("ROC curve / AUC", "roc-curve-and-auc", "true-positive rate vs false-positive rate over all thresholds / area under that curve."),
            ("Decision function", "decision-function", r"the SVM score $f(x)$; prediction is $\text{sign}(f(x))$."),
            ("Class weights", "class-weights", r"per-class multipliers on C, so errors on one class cost more."),
        ]),
        code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import (classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
                             confusion_matrix, roc_auc_score)

plt.rcParams["figure.dpi"] = 100
POS, NEG = "#E4572E", "#2E86AB"
'''),
        md("## 1 · Explore the data"),
        code(r'''
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target            # in sklearn: 0 = malignant, 1 = benign
y = 1 - y                                # flip so that 1 = malignant (the class we care about)
print(X.shape)
print(y.map({1: "malignant", 0: "benign"}).value_counts())
X.head()
'''),
        md("Feature scales differ by **four orders of magnitude**. Without scaling, `mean area` would dominate every distance the SVM computes:"),
        code(r'''
X.describe().T[["mean", "std", "min", "max"]].sort_values("max", ascending=False).head(8).round(3)
'''),
        code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, col in zip(axes, ["mean radius", "mean concave points", "worst texture"]):
    ax.hist(X[col][y == 0], bins=30, alpha=0.6, color=NEG, label="benign")
    ax.hist(X[col][y == 1], bins=30, alpha=0.6, color=POS, label="malignant")
    ax.set_title(col); ax.legend()
plt.show()
'''),
        md(r"""
## 2 · Train/test split

We lock away **25%** of patients as a test set and don't touch it until the very end. `stratify=y` keeps the malignant/benign ratio the same in both parts.

> 📘 **Definition: Stratified split.** A split in which each class makes up the same proportion of every part (train, test or CV fold) as of the whole dataset.
"""),
        code(r'''
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(len(X_train), "training patients,", len(X_test), "test patients")
'''),
        md(r"""
## 3 · Why the pipeline matters: scaling

Same RBF SVM, with and without `StandardScaler`, scored by 5-fold cross-validation on the training set only:
"""),
        code(r'''
cv = StratifiedKFold(5, shuffle=True, random_state=0)
raw = SVC(kernel="rbf")
scaled = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
print("without scaling:", cross_val_score(raw, X_train, y_train, cv=cv).mean().round(3))
print("with scaling   :", cross_val_score(scaled, X_train, y_train, cv=cv).mean().round(3))
'''),
        md(r"""
Putting the scaler **inside** the pipeline means that during cross-validation it's fitted on the training folds only, so no information leaks from the validation fold.

> 📘 **Definition: Pipeline.** A chain of processing steps followed by a model (here `StandardScaler → SVC`) that is fitted and applied as one unit, so every step is fitted only on whatever data the whole pipeline is trained on.
>
> 📘 **Definition: Data leakage.** Any use of validation or test data while fitting or tuning the model (e.g. computing the scaler's mean and standard deviation on all data). It makes performance estimates over-optimistic.

## 4 · Linear SVM, and what it learned

A linear SVM has one weight per feature. After standardising, larger $|w_j|$ means the feature pushes harder towards *malignant* (positive) or *benign* (negative).
"""),
        code(r'''
lin = make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1)).fit(X_train, y_train)
print("linear SVM test accuracy:", round(lin.score(X_test, y_test), 3))
svm_lin = lin.named_steps["svc"]
print("support vectors:", svm_lin.n_support_.sum(), "of", len(X_train), "training patients")

w = pd.Series(svm_lin.coef_[0], index=X.columns).sort_values()
top = pd.concat([w.head(6), w.tail(6)])
top.plot.barh(figsize=(7, 5), color=[NEG if v < 0 else POS for v in top])
plt.title("Largest linear-SVM weights (red → malignant, blue → benign)"); plt.show()
'''),
        md(r"""
## 5 · RBF SVM: tune C and γ together

Grid search tries every (C, γ) pair with 5-fold CV and keeps the best. A **log-spaced** grid is standard, because these parameters act multiplicatively.

> 📘 **Definition: Grid search.** For a finite set of values of each hyperparameter, evaluate **every** combination by cross-validation and select the combination with the best mean score. Then refit it on the whole training set.
>
> 📘 **Definition: Log-spaced grid.** Values whose logarithms are equally spaced, e.g. 0.1, 1, 10, 100: each is a constant **factor** larger than the last.
"""),
        code(r'''
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
grid = {"svc__C": [0.1, 1, 10, 100, 1000],
        "svc__gamma": [0.0001, 0.001, 0.01, 0.1, 1]}
search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1).fit(X_train, y_train)
print("best params:", search.best_params_)
print("best CV accuracy:", round(search.best_score_, 4))
'''),
        code(r'''
scores = search.cv_results_["mean_test_score"].reshape(len(grid["svc__C"]), len(grid["svc__gamma"]))
fig, ax = plt.subplots(figsize=(6.5, 5))
im = ax.imshow(scores, cmap="viridis", vmin=0.85, vmax=1)
ax.set_xticks(range(len(grid["svc__gamma"])), grid["svc__gamma"]); ax.set_xlabel("γ")
ax.set_yticks(range(len(grid["svc__C"])), grid["svc__C"]); ax.set_ylabel("C")
for i in range(scores.shape[0]):
    for j in range(scores.shape[1]):
        ax.text(j, i, f"{scores[i, j]:.3f}", ha="center", va="center",
                color="white" if scores[i, j] < 0.95 else "black", fontsize=9)
plt.colorbar(im, label="CV accuracy"); ax.set_title("Grid search: CV accuracy for each (C, γ)")
plt.show()
'''),
        md(r"""
Read the heat-map like the γ/C picture in [lesson 06](../06-example-4-kernel-trick.md#the-rbf-kernels-γ). **Top-right** (huge γ) memorises the training data and generalises badly. **Bottom-left** (tiny C and γ) is too simple. There's a diagonal "ridge" of good settings.

## 6 · Final evaluation on the untouched test set

We treat **malignant as the positive class** (label 1). The metrics below are defined as follows.

> 📘 **Definition: Confusion matrix.** The 2×2 table of counts: **TP** (true positives: malignant, predicted malignant), **FN** (false negatives: malignant, predicted benign, a *missed cancer*), **FP** (false positives: benign, predicted malignant, a *false alarm*) and **TN** (true negatives: benign, predicted benign).
>
> 📘 **Definition: Accuracy.** $\frac{TP+TN}{TP+TN+FP+FN}$, the fraction of all predictions that are correct.
>
> 📘 **Definition: Precision.** $\frac{TP}{TP+FP}$: of the patients flagged malignant, the fraction that really are.
>
> 📘 **Definition: Recall (sensitivity, true-positive rate).** $\frac{TP}{TP+FN}$: of the truly malignant patients, the fraction the model catches.
>
> 📘 **Definition: Specificity (true-negative rate).** $\frac{TN}{TN+FP}$: of the truly benign patients, the fraction correctly cleared.
>
> 📘 **Definition: F1 score.** $\frac{2\cdot\text{precision}\cdot\text{recall}}{\text{precision}+\text{recall}}$, the harmonic mean of precision and recall.
>
> 📘 **Definition: Support** *(in the classification report)*. The number of test examples that truly belong to each class. Not to be confused with *support vectors*.
>
> 📘 **Definition: ROC curve and AUC.** The ROC curve plots recall against the false-positive rate $\frac{FP}{FP+TN}$ as the decision threshold on $f(x)$ sweeps over all values. AUC is the area under it: the probability that a random malignant case gets a higher score than a random benign one.
"""),
        code(r'''
best = search.best_estimator_
y_pred = best.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["benign", "malignant"], digits=3))
print("ROC AUC:", round(roc_auc_score(y_test, best.decision_function(X_test)), 4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["benign", "malignant"],
                                        cmap="Blues", ax=axes[0])
axes[0].set_title("Confusion matrix (test set)")
RocCurveDisplay.from_estimator(best, X_test, y_test, ax=axes[1], name="RBF SVM")
axes[1].plot([0, 1], [0, 1], "k:"); axes[1].set_title("ROC curve (test set)")
plt.show()
'''),
        md(r"""
## 7 · Using the SVM score, not just the label

`decision_function` returns $f(x)$, the signed distance from the boundary in "margin units". Patients **inside the street** ($|f(x)| < 1$) are the ones the model is least sure about. In practice they're exactly the cases to send for a second opinion.
"""),
        code(r'''
f_test = best.decision_function(X_test)
plt.figure(figsize=(9, 3.6))
plt.hist(f_test[y_test == 0], bins=30, alpha=0.6, color=NEG, label="benign (truth)")
plt.hist(f_test[y_test == 1], bins=30, alpha=0.6, color=POS, label="malignant (truth)")
plt.axvspan(-1, 1, color="#F3E9C6", alpha=0.6, label="inside the street |f|<1")
plt.axvline(0, color="k"); plt.xlabel("SVM decision score f(x)"); plt.legend(); plt.show()

uncertain = np.abs(f_test) < 1
print(f"{uncertain.sum()} of {len(f_test)} test patients are inside the street.")
print(f"accuracy outside the street: {(y_pred[~uncertain] == y_test.to_numpy()[~uncertain]).mean():.3f}")
print(f"accuracy inside the street : {(y_pred[uncertain] == y_test.to_numpy()[uncertain]).mean():.3f}")
'''),
        md(r"""
### Missing a cancer is worse than a false alarm

By default the threshold is $f(x) = 0$. Lowering it flags more patients as malignant: fewer **false negatives** (missed cancers), at the cost of more false positives.

> 📘 **Definition: Decision threshold.** The value $t$ such that the model predicts positive when $f(x) > t$. The standard SVM uses $t = 0$. Moving $t$ trades recall against specificity. `class_weight="balanced"` (or a custom weight) does something similar during training by raising C for the rarer class.
"""),
        code(r'''
rows = []
for thr in [0.5, 0, -0.5, -1.0]:
    pred = (f_test > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({"threshold": thr, "missed cancers (FN)": fn, "false alarms (FP)": fp,
                 "sensitivity": round(tp / (tp + fn), 3), "specificity": round(tn / (tn + fp), 3)})
pd.DataFrame(rows)
'''),
        md(r"""
## 8 · A picture for intuition (2-D projection)

The real SVM lives in 30 dimensions. To *see* something, we squash the data to 2-D with PCA (covered in its own folder later) and train an SVM there.

> 📘 **Definition: Principal component analysis (PCA).** A linear transformation that projects the (centred) data onto orthogonal directions, the *principal components*, ordered by how much of the data's variance they capture. Keeping the first two gives the 2-D view that preserves the most variance. This is for intuition only; the real model above uses all 30 features.
"""),
        code(r'''
from sklearn.decomposition import PCA

viz = make_pipeline(StandardScaler(), PCA(2)).fit(X_train)
Z_train, Z_test = viz.transform(X_train), viz.transform(X_test)
m2d = SVC(kernel="rbf", C=search.best_params_["svc__C"], gamma="scale").fit(Z_train, y_train)

xx, yy = np.meshgrid(np.linspace(Z_train[:, 0].min() - 1, Z_train[:, 0].max() + 1, 400),
                     np.linspace(Z_train[:, 1].min() - 1, Z_train[:, 1].max() + 1, 400))
F = m2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.figure(figsize=(7.5, 6))
plt.contourf(xx, yy, F, levels=[F.min() - 1, 0, F.max() + 1], colors=["#d6e9f3", "#fbe0d8"])
plt.contour(xx, yy, F, levels=[-1, 0, 1], colors=[NEG, "k", POS], linestyles=["--", "-", "--"])
plt.scatter(*Z_test[y_test == 0].T, c=NEG, marker="s", edgecolor="k", s=30, label="benign (test)")
plt.scatter(*Z_test[y_test == 1].T, c=POS, edgecolor="k", s=30, label="malignant (test)")
plt.xlabel("principal component 1"); plt.ylabel("principal component 2")
plt.title(f"SVM in a 2-D PCA view (test accuracy here: {m2d.score(Z_test, y_test):.1%})")
plt.legend(); plt.show()
'''),
        md(r"""
## Summary

| Step | Lesson |
|---|---|
| Scale features inside a `Pipeline` | otherwise large-unit features dominate the margin |
| Start with a linear SVM | fast and interpretable weights |
| Tune C and γ on a log grid with CV | never on the test set |
| Report precision/recall, not only accuracy | errors don't all cost the same |
| Use `decision_function` | distance from the boundary = confidence; the street = "unsure" zone |

**Your turn:**

1. Swap `SVC` for `LinearSVC` and compare speed and accuracy.
2. Add `class_weight="balanced"` to the grid search and look at the recall for *malignant*.
3. Try `scoring="recall"` in `GridSearchCV`. How do the chosen C and γ change?
"""),
    ]
    return name, cells


# ============================================================ notebook 04 ===
def nb_digits():
    name = "04_svm_real_world_handwritten_digits.ipynb"
    cells = [
        md(f"""
# Bonus real-world SVM: reading handwritten digits ✍️

{badge(name)}

**Dataset:** 1 797 images of handwritten digits (0–9), each 8×8 pixels, so **64 features** per image (UCI optical digits, shipped with scikit-learn).

This shows three things the breast-cancer notebook didn't:

* **10 classes**: `SVC` trains 45 one-vs-one SVMs behind the scenes.
* **Raw pixels as features**: an RBF SVM works well with no hand-made features.
* **Looking at the mistakes.**
"""),
        defs([
            ("One-vs-one", "one-vs-one-and-one-vs-rest", "for $K$ classes, train one binary SVM per pair of classes ($K(K-1)/2 = 45$ for 10 digits) and predict by majority vote."),
            ("Support vector", "support-vector", r"a training example with $\alpha_i>0$; here, the hardest-to-classify images."),
            ("RBF kernel", "rbf-gaussian-kernel", r"$K(x,z)=\exp(-\gamma\lVert x-z\rVert^2)$; similarity between two images' pixel vectors."),
            ("Grid search", "grid-search", "cross-validate every (C, γ) combination in a grid and keep the best."),
            ("Confusion matrix", "confusion-matrix", "for $K$ classes, the $K\times K$ table whose entry $(i, j)$ counts examples of true class $i$ predicted as class $j$."),
            ("Accuracy", "accuracy-precision-recall-specificity", "fraction of test images classified correctly."),
        ]),
        code(r'''
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import ConfusionMatrixDisplay

digits = load_digits()
X, y = digits.data, digits.target
fig, axes = plt.subplots(2, 10, figsize=(12, 2.8))
for ax, img, lab in zip(axes.ravel(), digits.images, digits.target):
    ax.imshow(img, cmap="gray_r"); ax.set_title(lab); ax.axis("off")
plt.show()
'''),
        code(r'''
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                      {"svc__C": [1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1]},
                      cv=5, n_jobs=-1).fit(X_train, y_train)
best = search.best_estimator_
print("best params:", search.best_params_)
print("test accuracy:", round(best.score(X_test, y_test), 4))
print("support vectors per class:", best.named_steps["svc"].n_support_)
'''),
        code(r'''
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, cmap="Blues", ax=ax, colorbar=False)
ax.set_title("Which digits get confused?"); plt.show()
'''),
        md("### The mistakes. Would *you* have got them right?"),
        code(r'''
pred = best.predict(X_test)
wrong = np.where(pred != y_test)[0]
n = min(len(wrong), 12)
fig, axes = plt.subplots(1, max(n, 1), figsize=(1.4 * max(n, 1), 2))
for ax, i in zip(np.atleast_1d(axes), wrong[:n]):
    ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
    ax.set_title(f"true {y_test[i]}\npred {pred[i]}", fontsize=9); ax.axis("off")
plt.show()
print(f"{len(wrong)} mistakes out of {len(y_test)} test images")
'''),
        md(r"""
### What do support vectors look like?

Support vectors are the **hardest, most ambiguous** training examples, the ones closest to the boundaries. Here are some for the digit 8:
"""),
        code(r'''
svc = best.named_steps["svc"]
sv_idx = svc.support_[y_train[svc.support_] == 8][:12]
fig, axes = plt.subplots(1, len(sv_idx), figsize=(1.3 * len(sv_idx), 1.6))
for ax, i in zip(axes, sv_idx):
    ax.imshow(X_train[i].reshape(8, 8), cmap="gray_r"); ax.axis("off")
plt.suptitle("support vectors of class 8", y=1.05); plt.show()
'''),
        md("""
**Your turn:** try a `kernel="linear"` and a `kernel="poly"` SVM. Which is best here, and how many support vectors does each need?
"""),
    ]
    return name, cells


BUILDERS = [nb_from_scratch, nb_easy, nb_real_world, nb_digits]


def main():
    NB_DIR.mkdir(exist_ok=True)
    execute = "--execute" in sys.argv
    for build in BUILDERS:
        name, cells = build()
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata = {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "colab": {"provenance": [], "toc_visible": True},
        }
        path = NB_DIR / name
        if execute:
            from nbconvert.preprocessors import ExecutePreprocessor
            ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(
                nb, {"metadata": {"path": str(NB_DIR)}})
            for c in nb.cells:   # widget output can't render on GitHub, so drop it
                if "interactive" in c.metadata.get("tags", []):
                    c.outputs, c.execution_count = [], None
        nbf.write(nb, path)
        print("wrote", path.name, "(executed)" if execute else "")


if __name__ == "__main__":
    main()
