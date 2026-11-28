# 4 · Example 2: Three support vectors, Lagrange multipliers and the dual problem

> **Goal of this page:** see the Example 1 shortcut fail, then learn the general method that always works: **Lagrange multipliers**, the **KKT checklist** and the **dual problem**. All solved by hand.
>
> **New ideas:** Lagrangian, multipliers $\alpha_i$, KKT conditions, dual problem, strong duality.

[⬅ Example 1](03-example-1-hard-margin-2-support-vectors.md) · [SVM home](README.md) · [Next: Example 3 ➡](05-example-3-soft-margin.md)

---

## The data

| Point | $x_1$ | $x_2$ | $y$ |
|:-:|:-:|:-:|:-:|
| A | 1 | 1 | −1 |
| B | 0 | 0 | −1 |
| C | 0 | 1 | −1 |
| D | 2 | −1 | −1 |
| E | 0 | 4 | +1 |
| F | 3 | 1 | +1 |
| G | 3 | 3 | +1 |
| H | 4 | 2 | +1 |

![Naive answer vs correct answer](images/04_example2.png)

---

## Step 1 · Try the Example 1 shortcut (and watch it fail)

The closest pair across classes is **A(1,1) ↔ F(3,1)**, distance 2. Bisecting it gives the vertical line $x_1 = 2$:

```math
w = (1, 0),\quad b = -2 \qquad (\text{check: } f(F) = 3-2 = 1,\ f(A) = 1-2 = -1)
```

Now check the other points:

- **E(0, 4)**, a +1 point: $f(E) = 0 - 2 = -2$. It lands on the **−1 side**. ❌
- **D(2, −1)**, a −1 point: $f(D) = 2 - 2 = 0$. It sits **exactly on the boundary**, in the middle of the street. ❌

**Lesson:** the street is not always held up by just the closest pair. Here E pushes on the street too and forces it to tilt. We need a method that decides *which* points matter and *how much*, automatically.

## Step 2 · The general tool: Lagrange multipliers

Our problem (from Example 1) is

```math
\min_{w,b}\ \tfrac12\lVert w\rVert^2 \quad\text{subject to}\quad y_i(w\cdot x_i+b) - 1 \ \ge\ 0 \quad\text{for each point } i.
```

The trick (Joseph-Louis Lagrange, 1788) is to give every constraint its own **multiplier** $\alpha_i \ge 0$. Think of it as a *force*: how hard point $i$ pushes on the street. Then we fold everything into a single function, the **Lagrangian**:

```math
L(w, b, \alpha) \;=\; \tfrac12\lVert w\rVert^2 \;-\; \sum_i \alpha_i\,\big[\,y_i(w\cdot x_i + b) - 1\,\big]
```

> 📘 **Definition: Lagrange multiplier.** For an optimisation problem $\min_u g_0(u)$ subject to constraints $c_i(u)\ge 0$, a Lagrange multiplier is a number $\alpha_i \ge 0$ attached to constraint $i$. Here $u = (w, b)$ and $c_i(w,b) = y_i(w\cdot x_i+b) - 1$: one multiplier per training point.
>
> 📘 **Definition: Lagrangian.** $L(u, \alpha) = g_0(u) - \sum_i \alpha_i\, c_i(u)$: the objective minus each constraint weighted by its multiplier. (With $\alpha_i\ge0$ and $c_i\ge0$, every subtracted term is ≥ 0, so $L$ never exceeds the objective at a feasible point.)
>
> 📘 **Definition: Gradient / partial derivative.** $\partial L/\partial w$ is the vector of derivatives of $L$ with respect to each component of $w$. Setting it to zero finds the points where $L$ is flat in every direction of $w$.

At the optimum, the derivatives with respect to $w$ and $b$ must vanish:

```math
\frac{\partial L}{\partial w} = w - \sum_i \alpha_i y_i x_i = 0 \;\;\Longrightarrow\;\; \boxed{\,w = \sum_i \alpha_i\, y_i\, x_i\,}
```

```math
\frac{\partial L}{\partial b} = -\sum_i \alpha_i y_i = 0 \;\;\Longrightarrow\;\; \boxed{\,\sum_i \alpha_i\, y_i = 0\,}
```

And one more rule, **complementary slackness**: for every point,

```math
\alpha_i\,\big[\,y_i(w\cdot x_i+b) - 1\,\big] = 0 .
```

In words: **either** a point sits exactly on its margin line, **or** its force $\alpha_i$ is zero. Points away from the street exert no force. That's why only support vectors matter.

> 📘 **Definition: Stationarity.** The condition that the gradient of the Lagrangian with respect to the primal variables is zero. For the SVM: $w = \sum_i\alpha_iy_ix_i$ and $\sum_i\alpha_iy_i = 0$.
>
> 📘 **Definition: Complementary slackness.** For every constraint, $\alpha_i\, c_i(u) = 0$: either the constraint is **active** ($c_i(u) = 0$, the point is on its margin hyperplane) or its multiplier is zero.
>
> 📘 **Definition: Support vector** *(precise version)*. A training point $x_i$ with $\alpha_i > 0$ at the optimal solution. By complementary slackness, every support vector of a hard-margin SVM lies on $H_+$ or $H_-$, and by stationarity, $w$ is built from support vectors only.

## Step 3 · Guess the support vectors

From the picture, the street must squeeze between **A** (−1) on one side and **E and F** (+1) on the other. Our guess: **SV = {A, E, F}**, all other $\alpha_i = 0$.

## Step 4 · Solve for $w$ and $b$

Each support vector lies exactly on its margin line, $y_i(w\cdot x_i + b) = 1$. With three support vectors and three unknowns ($w_1, w_2, b$), we get three linear equations:

```math
\begin{aligned}
\text{A}(1,1),\ y=-1:&\quad w_1 + w_2 + b = -1 \\
\text{E}(0,4),\ y=+1:&\quad 0w_1 + 4w_2 + b = +1 \\
\text{F}(3,1),\ y=+1:&\quad 3w_1 + w_2 + b = +1
\end{aligned}
```

- F − A: $2w_1 = 2 \Rightarrow w_1 = 1$
- Put $w_1 = 1$ into F: $w_2 + b = -2$. Subtract from E: $3w_2 = 3 \Rightarrow w_2 = 1$, so $b = -3$.

```math
\boxed{\,w = (1,\,1),\qquad b = -3\,}\qquad\Longrightarrow\qquad x_1 + x_2 = 3
```

Margin width $= 2/\lVert w\rVert = 2/\sqrt2 = \sqrt2 \approx 1.41$.

## Step 5 · The KKT checklist

A guess is only correct if it passes **all four** of these checks, the **Karush-Kuhn-Tucker (KKT) conditions**. Because the SVM problem is convex, passing all four *proves* we found the global optimum.

> 📘 **Definition: KKT conditions.** For $\min_u g_0(u)$ subject to $c_i(u)\ge 0$ with Lagrangian $L = g_0 - \sum_i\alpha_ic_i$, a pair $(u, \alpha)$ satisfies the KKT conditions if
> 1. **Stationarity:** $\nabla_u L(u,\alpha) = 0$;
> 2. **Dual feasibility:** $\alpha_i \ge 0$ for all $i$;
> 3. **Primal feasibility:** $c_i(u) \ge 0$ for all $i$;
> 4. **Complementary slackness:** $\alpha_i\,c_i(u) = 0$ for all $i$.
>
> **Theorem (KKT).** If the problem is convex and [strong duality](02-vocabulary.md#weak-and-strong-duality) holds (both true for SVMs), then $(u, \alpha)$ satisfies the KKT conditions **if and only if** $u$ is an optimal primal solution and $\alpha$ an optimal dual solution.

**✔ Check 1: Stationarity.** Can we write $w = \sum\alpha_i y_i x_i$ with $\sum\alpha_i y_i = 0$?

```math
\alpha_E\,(0,4) + \alpha_F\,(3,1) - \alpha_A\,(1,1) = (1,1), \qquad \alpha_E + \alpha_F - \alpha_A = 0
```

Component by component:

```math
\begin{aligned}
x_1:&\quad 3\alpha_F - \alpha_A = 1\\
x_2:&\quad 4\alpha_E + \alpha_F - \alpha_A = 1\\
\text{balance:}&\quad \alpha_A = \alpha_E + \alpha_F
\end{aligned}
```

Substitute $\alpha_A$: from $x_1$, $2\alpha_F - \alpha_E = 1$. From $x_2$, $3\alpha_E = 1$. So

```math
\boxed{\,\alpha_E = \tfrac13,\qquad \alpha_F = \tfrac23,\qquad \alpha_A = 1\,}
```

**✔ Check 2: Dual feasibility.** All $\alpha_i \ge 0$. ✓ (If any had come out *negative*, our guess would be wrong.)

**✔ Check 3: Primal feasibility.** Every point satisfies $y_i f(x_i) \ge 1$ with $f(x) = x_1 + x_2 - 3$:

| Point | $f(x)$ | $y\,f(x)$ | $\alpha$ | |
|:-:|:-:|:-:|:-:|---|
| A(1,1) | −1 | **1** | 1 | support vector |
| B(0,0) | −3 | 3 | 0 | |
| C(0,1) | −2 | 2 | 0 | |
| D(2,−1) | −2 | 2 | 0 | |
| E(0,4) | +1 | **1** | 1/3 | support vector |
| F(3,1) | +1 | **1** | 2/3 | support vector |
| G(3,3) | +3 | 3 | 0 | |
| H(4,2) | +3 | 3 | 0 | |

**✔ Check 4: Complementary slackness.** Every point with $\alpha_i > 0$ has $y_i f(x_i) = 1$, and every point with $y_i f(x_i) > 1$ has $\alpha_i = 0$. ✓

**All four pass, so this is the SVM.** 🎉

> ### 🧭 Recipe: solving a small SVM by hand
> 1. **Guess** the support vectors from the picture.
> 2. Write $y_i(w\cdot x_i + b) = 1$ for each guessed SV and **solve** for $w, b$.
> 3. Find the $\alpha$'s from $w = \sum\alpha_i y_i x_i$ and $\sum \alpha_i y_i = 0$.
> 4. Run the **KKT checklist**. If any $\alpha < 0$ or any point has $y f(x) < 1$, change the guess and repeat.

**What a wrong guess looks like.** Suppose we had guessed SV = {B, E, F}. Solving gives $w = (\tfrac12, \tfrac12)$, $b = -1$. Then A(1,1) has $f(A) = 0$, so $y\,f = 0 < 1$. Check 3 fails, and we know immediately to try another guess.

---

## Step 6 · The dual problem

Guess-and-check is fine for 8 points, hopeless for 8000. Computers use a different but **equivalent** problem.

> 📘 **Definition: Lagrange dual function.** $q(\alpha) = \min_{u} L(u, \alpha)$, the smallest value of the Lagrangian over the primal variables for fixed multipliers. For every $\alpha\ge0$, $q(\alpha)$ is a lower bound on the optimal value of the primal problem.
>
> 📘 **Definition: Dual problem.** $\max_{\alpha\ge 0}\ q(\alpha)$: find the multipliers that give the **best** (highest) lower bound.

For the SVM, the minimum over $w$ and $b$ is reached exactly where stationarity holds. So to get $q(\alpha)$, take the Lagrangian and substitute $w = \sum_i\alpha_i y_i x_i$ (and use $\sum\alpha_i y_i = 0$ to make $b$ disappear):

```math
\begin{aligned}
L &= \tfrac12\Big\lVert\sum_i\alpha_iy_ix_i\Big\rVert^2 - \sum_i\alpha_iy_i\Big(\sum_j\alpha_jy_jx_j\Big)\cdot x_i - b\underbrace{\sum_i\alpha_iy_i}_{=0} + \sum_i\alpha_i\\[4pt]
&= \tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,(x_i\cdot x_j) - \sum_{i,j}\alpha_i\alpha_jy_iy_j\,(x_i\cdot x_j) + \sum_i\alpha_i\\[4pt]
&= \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j\,y_iy_j\,(x_i\cdot x_j)
\end{aligned}
```

This gives the **hard-margin dual problem**:

```math
\boxed{\ \max_{\alpha}\ \ \sum_{i}\alpha_i \;-\; \tfrac12\sum_{i}\sum_{j}\alpha_i\alpha_j\,y_iy_j\,(x_i\cdot x_j)
\qquad\text{subject to}\qquad \alpha_i \ge 0,\quad \sum_i\alpha_iy_i = 0\ }
```

Three things to notice:

1. **The unknowns are the $\alpha$'s**, one per training point, not $w$ and $b$.
2. **The data appears only as dot products** $x_i\cdot x_j$. This is the door to the [kernel trick](06-example-4-kernel-trick.md).
3. The solver finds the $\alpha$'s, and the non-zero ones *are* the support vectors. No guessing.

### Verify strong duality by hand

> 📘 **Definition: Dot product.** For $x, z\in\mathbb{R}^d$, $x\cdot z = \sum_{j=1}^d x_jz_j$. For example, $(1,1)\cdot(0,4) = 0 + 4 = 4$.
>
> 📘 **Definition: Gram matrix.** For points $x_1, \dots, x_n$, the $n\times n$ matrix $K$ with entries $K_{ij} = x_i\cdot x_j$ (or, for a kernel SVM, $K_{ij} = K(x_i,x_j)$).

The dot products between our three SVs form the Gram matrix:

| · | A(1,1) | E(0,4) | F(3,1) |
|---|:-:|:-:|:-:|
| **A** | 2 | 4 | 4 |
| **E** | 4 | 16 | 4 |
| **F** | 4 | 4 | 10 |

Let $v_i = \alpha_i y_i$: $v_A = -1$, $v_E = \tfrac13$, $v_F = \tfrac23$. Then

```math
\sum_{i,j} v_iv_jK_{ij} = 2(1) + 16\left(\tfrac19\right) + 10\left(\tfrac49\right) + 2\left[4\left(-\tfrac13\right) + 4\left(-\tfrac23\right) + 4\left(\tfrac29\right)\right]
= 2 + \tfrac{56}{9} + 2\left(-4 + \tfrac89\right) = 2 .
```

(That's just $\lVert w\rVert^2 = 1^2 + 1^2 = 2$, computed the long way.)

- **Dual value:** $\sum\alpha_i - \tfrac12\cdot 2 = (1 + \tfrac13 + \tfrac23) - 1 = 1$
- **Primal value:** $\tfrac12\lVert w\rVert^2 = \tfrac12\cdot 2 = 1$

**They are equal.** This is **strong duality**: solving the dual gives exactly the same answer as the primal.

> 📘 **Definition: Weak duality.** For any feasible $(w, b)$ and any $\alpha\ge0$, $q(\alpha) \le \tfrac12\lVert w\rVert^2$: every dual value is ≤ every primal value. The difference between the best of each is the **duality gap**.
>
> 📘 **Definition: Strong duality.** The duality gap is zero: $\max_\alpha q(\alpha) = \min_{w,b}\tfrac12\lVert w\rVert^2$. It holds for convex problems with linear constraints that have at least one feasible point (*Slater's condition*), so it holds for every solvable SVM.

### Predicting with α's only

Once we have the $\alpha$'s, we never need $w$ explicitly:

```math
f(x) = \sum_{i \in SV} \alpha_i\,y_i\,(x_i\cdot x) + b
```

For a new point $x = (2, 2)$:

```math
f = 1\cdot(-1)\underbrace{(1,1)\cdot(2,2)}_{4} + \tfrac13(+1)\underbrace{(0,4)\cdot(2,2)}_{8} + \tfrac23(+1)\underbrace{(3,1)\cdot(2,2)}_{8} - 3 = -4 + \tfrac83 + \tfrac{16}{3} - 3 = 1
```

That's the same as $w\cdot x + b = 2 + 2 - 3 = 1$. ✓ Prediction: **+1** (on the positive margin line).

And $b$ can be recovered from any support vector $s$: $b = y_s - w\cdot x_s$. For example, from A: $b = -1 - 2 = -3$. ✓

---

## Primal vs dual at a glance

| | Primal | Dual |
|---|---|---|
| Unknowns | $w$ ($d$ numbers) and $b$ | $\alpha$ ($n$ numbers, one per point) |
| Constraints | $y_i(w\cdot x_i+b)\ge1$ | $\alpha_i\ge0,\ \sum\alpha_iy_i=0$ |
| Data enters as | raw features $x_i$ | dot products $x_i\cdot x_j$ only |
| Good when | many points, few features, linear model | kernels; few points, many features |
| Tells you SVs? | indirectly | directly ($\alpha_i>0$) |

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb), section *"Example 2"*. It solves this dual numerically and prints α = (1, 1/3, 2/3).

---

[⬅ Example 1](03-example-1-hard-margin-2-support-vectors.md) · [SVM home](README.md) · [Next: Example 3 ➡](05-example-3-soft-margin.md)
