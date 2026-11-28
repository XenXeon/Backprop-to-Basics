# 3 · Example 1: Hard margin with 2 support vectors (solved by hand)

> **Goal of this page:** solve a complete SVM with nothing but a pencil, using geometry. Along the way we derive the two most important formulas: the **margin width** $2/\lVert w\rVert$ and the **hard-margin optimisation problem**.
>
> **New ideas:** decision function, scaling to ±1, margin width, primal problem.

[⬅ Vocabulary](02-vocabulary.md) · [SVM home](README.md) · [Next: Example 2 ➡](04-example-2-three-support-vectors-and-the-dual.md)

---

## The data

| Point | $x_1$ | $x_2$ | Class $y$ |
|:-:|:-:|:-:|:-:|
| A | 1 | 1 | −1 |
| B | 0 | 1 | −1 |
| C | 1 | 0 | −1 |
| D | 3 | 3 | +1 |
| E | 4 | 3 | +1 |
| F | 3 | 4 | +1 |

![Example 1, step by step](images/03_example1_steps.png)

**Task:** find the line $w_1x_1 + w_2x_2 + b = 0$ with the widest street.

> 📘 **Definition: Weight vector and bias.** The *weight vector* $w\in\mathbb{R}^d$ and the *bias* $b\in\mathbb{R}$ are the parameters of a linear classifier. $w$ is perpendicular (*normal*) to the boundary and points towards the +1 side; $b$ shifts the boundary without rotating it.
>
> 📘 **Definition: Decision function.** $f(x) = w\cdot x + b$. The SVM predicts $\hat y = \text{sign}\big(f(x)\big)$.
>
> 📘 **Definition: Decision boundary.** The set $\lbrace x : f(x) = 0\rbrace$, here the line $w_1x_1 + w_2x_2 + b = 0$.

---

## Step 1 · Look at the data

The blue squares sit near the origin and the red circles near (3, 3). A straight line clearly separates them, so a **hard margin** (nobody allowed inside the street) is possible.

> 📘 **Definition: Hard margin.** The requirement that **every** training point lies on the correct side of the boundary and **outside** the street: $y_i(w\cdot x_i + b) \ge 1$ for all $i$. It can only be met when the data is [linearly separable](02-vocabulary.md#linearly-separable).

## Step 2 · Find the points that will touch the street

The street grows until it touches the first point on each side. For two well-behaved clusters, the first points it touches are the **closest pair across the classes**.

Compute a few distances between a −1 point and a +1 point:

| Pair | Distance |
|---|---|
| A(1,1) ↔ D(3,3) | $\sqrt{2^2+2^2}=\sqrt8\approx 2.83$ ← smallest |
| A(1,1) ↔ E(4,3) | $\sqrt{3^2+2^2}=\sqrt{13}\approx 3.61$ |
| B(0,1) ↔ D(3,3) | $\sqrt{3^2+2^2}=\sqrt{13}\approx 3.61$ |
| C(1,0) ↔ D(3,3) | $\sqrt{2^2+3^2}=\sqrt{13}\approx 3.61$ |

So our guess is that **A and D are the support vectors**.

## Step 3 · The boundary is the perpendicular bisector

With only two support vectors, the widest street is centred exactly between them and runs perpendicular to the segment joining them.

> 📘 **Definition: Perpendicular bisector.** The perpendicular bisector of a segment $AD$ is the set of points equally far from $A$ and $D$. It is the line (hyperplane) through the midpoint $\tfrac{A+D}{2}$ with normal vector $D - A$.

So:

- **Midpoint** of A and D: $\big(\tfrac{1+3}{2}, \tfrac{1+3}{2}\big) = (2, 2)$
- **Direction** from A to D: $D - A = (2, 2)$, so the normal vector $w$ points along $(1, 1)$.

So $w = (k, k)$ for some positive number $k$ we still need to find.

## Step 4 · Fix the scale using the ±1 rule

Multiplying $w$ and $b$ by any positive number gives the *same* line, so we must pick one scale. The standard choice:

> 📘 **Definition: Canonical form.** $(w, b)$ is in canonical form when $\min_i\, y_i(w\cdot x_i + b) = 1$: the closest points to the boundary score exactly $+1$ or $-1$.
>
> 📘 **Definition: Positive and negative margin hyperplanes.** For $(w, b)$ in canonical form, $H_+ = \lbrace x : w\cdot x + b = +1\rbrace$ (the edge of the street on the +1 side) and $H_- = \lbrace x : w\cdot x + b = -1\rbrace$ (the edge on the −1 side).

So the support vectors D and A must score exactly +1 and −1:

```math
\begin{aligned}
\text{D (class +1):}\quad & w\cdot D + b = 3k + 3k + b = 6k + b = +1\\
\text{A (class −1):}\quad & w\cdot A + b = \;\,k + \;\,k + b = 2k + b = -1
\end{aligned}
```

Subtract the second line from the first: $4k = 2$, so $k = \tfrac12$. Then $b = -1 - 2k = -2$.

```math
\boxed{\,w = \left(\tfrac12,\ \tfrac12\right),\qquad b = -2\,}
\qquad\Longrightarrow\qquad
\tfrac12x_1 + \tfrac12x_2 - 2 = 0 \;\;\Longleftrightarrow\;\; x_1 + x_2 = 4
```

- Positive margin line: $\tfrac12x_1+\tfrac12x_2-2 = +1 \iff x_1 + x_2 = 6$ (passes through D).
- Negative margin line: $\tfrac12x_1+\tfrac12x_2-2 = -1 \iff x_1 + x_2 = 2$ (passes through A).
- The midpoint (2, 2) satisfies $x_1+x_2=4$. ✓

## Step 5 · How wide is the street?

The distance from any point $x_0$ to the line $w\cdot x+b=0$ is the classic formula

```math
\text{distance}(x_0) = \frac{|w\cdot x_0 + b|}{\lVert w\rVert}.
```

A support vector has $|w\cdot x_0+b| = 1$, so each half of the street is $1/\lVert w\rVert$ and the **whole street** is

```math
\text{margin width} = \frac{2}{\lVert w\rVert}.
```

> 📘 **Definition: Euclidean norm.** $\lVert w\rVert = \sqrt{w\cdot w} = \sqrt{w_1^2 + \dots + w_d^2}$, the length of the vector $w$.
>
> 📘 **Definition: Geometric margin of a point.** $\dfrac{y_i(w\cdot x_i+b)}{\lVert w\rVert}$, the signed distance from $x_i$ to the boundary (positive when $x_i$ is on its correct side).
>
> 📘 **Definition: Margin width.** The distance between the two margin hyperplanes $H_+$ and $H_-$, equal to $2/\lVert w\rVert$ when $(w,b)$ is in canonical form.

Here $\lVert w\rVert = \sqrt{\left(\tfrac12\right)^2+\left(\tfrac12\right)^2} = \tfrac{1}{\sqrt2}$, so the width is $2\sqrt2 \approx 2.83$. That's exactly the distance between A and D, as it should be. ✓

> 💡 **The key insight:** *a short $w$ means a wide street.* Maximising the street is the same as making $\lVert w\rVert$ as small as possible.

## Step 6 · Check every point

A hard-margin solution is valid only if **every** point is on or beyond its own margin line, i.e. $y_i\,f(x_i) \ge 1$.

> 📘 **Definition: Functional margin.** The functional margin of example $(x_i, y_i)$ is $y_i\, f(x_i) = y_i(w\cdot x_i + b)$. It is positive exactly when the point is classified correctly, and ≥ 1 when it is on or beyond its own margin hyperplane.

| Point | $f(x) = \tfrac12x_1+\tfrac12x_2-2$ | $y$ | $y\cdot f(x)$ | OK? |
|:-:|:-:|:-:|:-:|:-:|
| A(1,1) | −1 | −1 | **1** (on margin → support vector) | ✓ |
| B(0,1) | −1.5 | −1 | 1.5 | ✓ |
| C(1,0) | −1.5 | −1 | 1.5 | ✓ |
| D(3,3) | +1 | +1 | **1** (on margin → support vector) | ✓ |
| E(4,3) | +1.5 | +1 | 1.5 | ✓ |
| F(3,4) | +1.5 | +1 | 1.5 | ✓ |

All good, so this is the SVM. Notice B, C, E and F play **no role**: delete them and the answer is identical.

## Step 7 · Use the model

Classify new points by the **sign** of $f(x)$:

| New point | $f(x)$ | Prediction | Comment |
|:-:|:-:|:-:|---|
| (4, 4) | +2 | **+1** | far from the boundary, confident |
| (2, 3) | +0.5 | **+1** | inside the street, so less confident |
| (0, 3) | −0.5 | **−1** | inside the street on the −1 side |
| (0, 0) | −2 | **−1** | confident |

---

## The formula behind what we just did

We wanted the **widest street** such that **every point is on its correct side, outside the street**:

```math
\max_{w,\,b}\ \frac{2}{\lVert w\rVert}
\quad\text{subject to}\quad y_i\,(w\cdot x_i + b) \ge 1 \ \text{ for every } i.
```

Maximising $2/\lVert w\rVert$ is the same as minimising $\lVert w\rVert$, which is the same as minimising $\tfrac12\lVert w\rVert^2$. The square removes an awkward square root, and the ½ makes the derivative clean. This gives the famous **hard-margin primal problem**:

```math
\boxed{\ \min_{w,\,b}\ \tfrac12\lVert w\rVert^2 \quad\text{subject to}\quad y_i\,(w\cdot x_i + b) \ge 1,\quad i = 1,\dots,n\ }
```

> 📘 **Definition: Primal problem.** The optimisation problem stated in the original variables, here $w$ and $b$. (The word "primal" distinguishes it from the *dual* problem of [Example 2](04-example-2-three-support-vectors-and-the-dual.md).)
>
> 📘 **Definition: Quadratic program (QP).** An optimisation problem $\min_u \tfrac12 u^\top P u + q^\top u$ subject to linear constraints $Gu\le h$, $Au = c$. Here $u = (w, b)$, the objective $\tfrac12\lVert w\rVert^2$ is quadratic, and each constraint is linear in $(w, b)$.
>
> 📘 **Definition: Convex optimisation problem.** Minimising a [convex function](02-vocabulary.md#convex-function) subject to convex inequality constraints and linear equality constraints. Every local minimum is a global minimum.

The hard-margin primal is a **convex quadratic program**. So it has exactly one best $w$ and no "local minimum" traps.

## Sneak peek: the α's

There is a second way to write the answer. It will be the star of the next page:

```math
w = \sum_i \alpha_i\, y_i\, x_i
```

With $\alpha_A = \alpha_D = \tfrac14$ and all other $\alpha_i = 0$:

```math
w = \tfrac14\,(+1)(3,3) + \tfrac14\,(-1)(1,1) = \left(\tfrac34-\tfrac14,\ \tfrac34-\tfrac14\right) = \left(\tfrac12,\ \tfrac12\right)\ ✓
```

Only the support vectors get a non-zero $\alpha$. Where do these numbers come from? That's [Example 2](04-example-2-three-support-vectors-and-the-dual.md).

## ⚠️ Why this shortcut won't always work

"Bisect the closest pair" worked here because the problem was nice. In the next example the closest-pair line **misclassifies a point**, and we need a real method.

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb), section *"Example 1"*. It reproduces every number on this page with scikit-learn, in a few lines.

---

[⬅ Vocabulary](02-vocabulary.md) · [SVM home](README.md) · [Next: Example 2 ➡](04-example-2-three-support-vectors-and-the-dual.md)
