# 2 · SVM Vocabulary: every term in one picture

> **Goal of this page:** a reference you can come back to. Each term has a plain-English meaning, its formula, and a link to where it is first used in a worked example. Don't memorise it now. Skim it, then return whenever a word is unclear.

[⬅ What is SVM](01-what-is-svm.md) · [SVM home](README.md) · [Next: Example 1 ➡](03-example-1-hard-margin-2-support-vectors.md)

---

![Anatomy of an SVM](images/02_anatomy.png)

## The basic objects

| Term | Plain English | Formula / symbol |
|---|---|---|
| **Feature vector** | The numbers describing one example (one dot on the plot). | $x = (x_1, x_2, \dots, x_d)$ |
| **Label** | Which class the example belongs to. SVMs use **+1 and −1** (not 1 and 0), because it makes the formulas neat. | $y \in \lbrace +1, -1 \rbrace$ |
| **Weight vector / normal vector** | An arrow perpendicular (⟂) to the boundary. Its *direction* sets the tilt of the line; its *length* sets how wide the street is. | $w$ |
| **Bias** | Shifts the line without rotating it. | $b$ |
| **Decision function** | A score for any point. Positive means class +1, negative means class −1. | $f(x) = w \cdot x + b$ |
| **Hyperplane** | A "flat" boundary: a line in 2-D, a plane in 3-D, a hyperplane in more dimensions. | $\lbrace x : w\cdot x + b = c \rbrace$ |

## The street (margin)

| Term | Plain English | Formula |
|---|---|---|
| **Decision boundary** (separating hyperplane) | The middle of the street, where the score is exactly 0. | $w \cdot x + b = 0$ |
| **Positive margin hyperplane** | The edge of the street on the +1 side. | $w \cdot x + b = +1$ |
| **Negative margin hyperplane** | The edge of the street on the −1 side. | $w \cdot x + b = -1$ |
| **Margin (width)** | Width of the whole street. Bigger is better. Derived in [Example 1](03-example-1-hard-margin-2-support-vectors.md#step-5--how-wide-is-the-street). | $\dfrac{2}{\lVert w \rVert}$ |
| **Functional margin** of a point | "How confidently correct" a point is. ≥ 1 means on or beyond its own margin line. Negative means misclassified. | $y_i\, f(x_i)$ |
| **Geometric margin** of a point | Actual distance from the point to the boundary. | $\dfrac{y_i\, f(x_i)}{\lVert w \rVert}$ |
| **Support vectors** | The points that sit **on** a margin line (or, in the soft-margin case, inside the street or on the wrong side). They alone determine the boundary. | points with $\alpha_i > 0$ |

> **Why are the margin lines at ±1 and not ±5?** Pure convention. You can multiply $w$ and $b$ by any positive number without moving the line. We *choose* the scale so the closest points have a score of exactly ±1. That fixes the scale and makes the width equal to $2/\lVert w\rVert$.

## Hard margin vs soft margin

| Term | Plain English | Formula |
|---|---|---|
| **Hard margin** | **No** point may enter the street. Only possible when the data is perfectly separable, and very sensitive to outliers. | $y_i (w\cdot x_i + b) \ge 1 \ \ \forall i$ |
| **Soft margin** | Points *may* enter the street or even cross it, but each violation costs a penalty. | $y_i (w\cdot x_i + b) \ge 1 - \xi_i$ |
| **Slack variable** $\xi_i$ ("xi") | How far point $i$ breaks the rule. $\xi_i = 0$: fine. $0 < \xi_i \le 1$: inside the street but still on the correct side. $\xi_i > 1$: misclassified. | $\xi_i = \max(0,\ 1 - y_i f(x_i))$ |
| **C** (regularisation / penalty parameter) | How expensive a violation is. **Large C** means violations are costly, giving a narrow street that tries to classify every training point. **Small C** means violations are cheap, giving a wide street that tolerates mistakes. | appears in $\tfrac12\lVert w\rVert^2 + C\sum_i \xi_i$ |
| **Hinge loss** | The penalty for one point: zero if it is beyond its margin line, then growing linearly. It equals the slack. | $\max(0,\ 1 - y_i f(x_i))$ |

First used in [Example 3: soft margin](05-example-3-soft-margin.md).

## The optimisation words

| Term | Plain English | Formula |
|---|---|---|
| **Primal problem** | The original question: find $w, b$ with the widest street. | $\min_{w,b}\ \tfrac12 \lVert w\rVert^2$ s.t. $y_i(w\cdot x_i+b)\ge 1$ |
| **Lagrange multiplier** $\alpha_i$ ("alpha") | One per training point: how hard that point "pushes" on the street. $\alpha_i = 0$ means the point doesn't matter; $\alpha_i > 0$ means it is a support vector. | $\alpha_i \ge 0$ |
| **Lagrangian** | Objective and constraints merged into a single function using the multipliers. | $L = \tfrac12\lVert w\rVert^2 - \sum_i \alpha_i [y_i(w\cdot x_i+b)-1]$ |
| **Dual problem** | An equivalent problem written only in terms of the $\alpha$'s and **dot products between points**. That's what solvers actually solve, and what makes kernels possible. | $\max_\alpha \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j\, x_i\cdot x_j$ |
| **KKT conditions** | The checklist an optimal solution must pass. Used to *verify* a hand solution. | see [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-5--the-kkt-checklist) |
| **Box constraint** | In the soft-margin dual, each $\alpha_i$ is capped at $C$. | $0 \le \alpha_i \le C$ |

First used in [Example 2: three support vectors](04-example-2-three-support-vectors-and-the-dual.md).

## Kernels

| Term | Plain English | Formula |
|---|---|---|
| **Feature map** $\varphi$ | A function that sends each point to a new, usually higher-dimensional space where a straight boundary works. | e.g. $\varphi(x) = (x,\ x^2)$ |
| **Kernel** $K$ | A shortcut that computes the dot product in the new space **without ever building** $\varphi(x)$. | $K(x, z) = \varphi(x)\cdot\varphi(z)$ |
| **Kernel trick** | Replace every $x_i\cdot x_j$ in the dual by $K(x_i,x_j)$. You get a curved boundary while still solving a "straight line" problem. | |
| **Linear kernel** | No lifting at all. | $K(x,z) = x\cdot z$ |
| **Polynomial kernel** | Adds products of features up to degree $d$. | $K(x,z) = (x\cdot z + r)^d$ |
| **RBF / Gaussian kernel** | Similarity that decays with distance; the most popular non-linear kernel. | $K(x,z) = e^{-\gamma\lVert x - z\rVert^2}$ |
| **γ** (gamma) | RBF "reach". Large γ gives each point a tiny zone of influence (wiggly boundary, risk of overfitting). Small γ gives smooth boundaries. | |

First used in [Example 4: the kernel trick](06-example-4-kernel-trick.md).

## One-line summary of the whole algorithm

```math
\min_{w,\,b,\,\xi}\ \ \underbrace{\tfrac12\lVert w\rVert^2}_{\text{wide street}} \;+\; C\underbrace{\sum_{i=1}^{n}\xi_i}_{\text{total violation}}
\qquad\text{subject to}\qquad y_i\,(w\cdot x_i + b)\ \ge\ 1-\xi_i,\quad \xi_i \ge 0
```

By the end of this folder you will understand every symbol in that line, and you will have solved it by hand.

---

[⬅ What is SVM](01-what-is-svm.md) · [SVM home](README.md) · [Next: Example 1 ➡](03-example-1-hard-margin-2-support-vectors.md)
