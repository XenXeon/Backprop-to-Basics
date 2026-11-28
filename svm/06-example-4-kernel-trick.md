# 6 · Example 4: The kernel trick (curved boundaries)

> **Goal of this page:** some data can't be split by any straight line, no matter how soft the margin. We'll **lift** the data into a higher dimension where a straight line *does* work, solve that SVM by hand, and then see the **kernel trick**: getting the same answer without ever computing the lifted points.
>
> **New ideas:** feature map $\varphi$, kernel $K$, polynomial and RBF kernels, γ.

[⬅ Example 3](05-example-3-soft-margin.md) · [SVM home](README.md) · [Next: Math cheat-sheet ➡](07-math-cheatsheet.md)

---

## Part A · A problem no straight line can solve

Seven points on a number line:

| $x$ | −3 | −2 | −1 | 0 | 1 | 2 | 3 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| $y$ | +1 | +1 | −1 | −1 | −1 | +1 | +1 |

In 1-D a "straight line" boundary is a single cut point: left of it is one class, right of it is the other. But the classes go **+ + − − − + +**. No single cut works. Slack variables won't save us either, since any cut misclassifies at least two points.

What we'd like is a rule like "**−1 if $|x|$ is small, +1 if $|x|$ is large**". That's not a straight line in $x$, but it *is* a straight line in $x^2$.

> 📘 **Definition: Non-linearly separable.** A dataset that is not [linearly separable](02-vocabulary.md#linearly-separable): no hyperplane $w\cdot x + b = 0$ puts every example on its correct side.

## Part B · Lift the data

Give each point a second coordinate, $x^2$. This is a **feature map**:

```math
\varphi(x) = (x,\ x^2)
```

> 📘 **Definition: Feature map and feature space.** A *feature map* is a function $\varphi:\mathbb{R}^d\to\mathcal{F}$ that sends each input to a new space $\mathcal{F}$ equipped with a dot product, the *feature space*. $\mathcal{F}$ is usually higher-dimensional, possibly infinite-dimensional. Here $d = 1$ and $\mathcal{F} = \mathbb{R}^2$.

| $x$ | −3 | −2 | −1 | 0 | 1 | 2 | 3 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| $\varphi(x)$ | (−3, 9) | (−2, 4) | (−1, 1) | (0, 0) | (1, 1) | (2, 4) | (3, 9) |
| $y$ | +1 | +1 | −1 | −1 | −1 | +1 | +1 |

![Lifting the data onto a parabola](images/06_kernel_lift_1d.gif)

In the lifted 2-D space the −1 points sit low ($x^2\le1$) and the +1 points sit high ($x^2\ge4$). A horizontal line separates them.

## Part C · Solve the hard-margin SVM in the lifted space (by hand)

Call the lifted coordinates $z = (z_1, z_2) = (x, x^2)$.

**Guess the support vectors.** The closest −1 and +1 points vertically are $z_2 = 1$ (at $x=\pm1$) and $z_2 = 4$ (at $x = \pm2$). The data is symmetric left-right, so $w_1 = 0$ and $w = (0, w_2)$.

**Margin equations:**

```math
\begin{aligned}
\varphi(2) = (2, 4),\ y=+1:&\quad 4w_2 + b = +1\\
\varphi(1) = (1, 1),\ y=-1:&\quad 1w_2 + b = -1
\end{aligned}
\qquad\Longrightarrow\qquad 3w_2 = 2,\quad
\boxed{\,w = \left(0,\ \tfrac23\right),\quad b = -\tfrac53\,}
```

The boundary is $\tfrac23 z_2 - \tfrac53 = 0$, i.e. $z_2 = x^2 = 2.5$.

**Back in the original 1-D space**, the rule is

```math
\text{predict } -1 \text{ if } |x| < \sqrt{2.5} \approx 1.58,\qquad \text{predict } +1 \text{ otherwise.}
```

A straight line in the lifted space becomes **two cut points** (a "curved" boundary) in the original space.

**Find the α's.** By symmetry, give the four support vectors $(\pm1, 1)$ and $(\pm2, 4)$ the same $\alpha$:

```math
w = \alpha\big[(2,4) + (-2,4) - (1,1) - (-1,1)\big] = \alpha\,(0,\ 6) = \left(0, \tfrac23\right) \;\Longrightarrow\; \alpha = \tfrac19
```

All positive ✓, $\sum\alpha_iy_i = \tfrac19(1+1-1-1)=0$ ✓, and every other point has $y f > 1$ (e.g. $f(\varphi(3)) = 6 - \tfrac53 = \tfrac{13}{3}$, $f(\varphi(0)) = -\tfrac53$) ✓. KKT passes.

> 📝 Here four support vectors determine only two unknowns, so the α's are **not unique**. Other splits such as $(\alpha_{-2},\alpha_{-1},\alpha_1,\alpha_2) = (\tfrac1{18}, 0, \tfrac29, \tfrac16)$ give the same $w$. The *boundary* is always unique, the α's sometimes aren't. Our symmetric choice is just the prettiest.

![Example 4 solution](images/06_example4_kernel.png)

## Part D · The kernel trick: skip the lifting

Look at the dual problem and the prediction formula from [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-6--the-dual-problem). The data appears **only** inside dot products. In the lifted space those are $\varphi(x_i)\cdot\varphi(x_j)$. Expand one:

```math
\varphi(x)\cdot\varphi(z) = (x, x^2)\cdot(z, z^2) = xz + x^2z^2 \;=:\; K(x, z)
```

$K$ is a **kernel**: a function of the *original* numbers that equals the dot product in the lifted space.

> 📘 **Definition: Kernel.** A function $K:\mathbb{R}^d\times\mathbb{R}^d\to\mathbb{R}$ for which there is a feature map $\varphi$ with $K(x,z) = \varphi(x)\cdot\varphi(z)$ for all $x, z$.
>
> 📘 **Definition: Kernel trick.** In an algorithm that uses the data **only** through dot products $x_i\cdot x_j$, replace every dot product by $K(x_i, x_j)$. The algorithm then works in the feature space of $K$ without ever computing $\varphi$. For the SVM, the dual becomes $\max_\alpha \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_jK(x_i,x_j)$ with the same constraints.

So we can write the prediction without ever building $\varphi$:

```math
f(x) = \sum_{i\in SV}\alpha_i\,y_i\,K(x_i, x) + b
```

### Hand check: classify $x = 0.5$ with the kernel only

| SV $x_i$ | $y_i$ | $\alpha_i$ | $K(x_i, 0.5) = 0.5\,x_i + 0.25\,x_i^2$ | $\alpha_iy_iK$ |
|:-:|:-:|:-:|:-:|:-:|
| −2 | +1 | 1/9 | −1 + 1 = 0 | 0 |
| 2 | +1 | 1/9 | 1 + 1 = 2 | 2/9 |
| −1 | −1 | 1/9 | −0.5 + 0.25 = −0.25 | +0.25/9 |
| 1 | −1 | 1/9 | 0.5 + 0.25 = 0.75 | −0.75/9 |

```math
f(0.5) = \frac{0 + 2 + 0.25 - 0.75}{9} - \frac53 = \frac{1.5}{9} - \frac53 = \frac16 - \frac{10}{6} = -1.5 \;\Rightarrow\; \text{predict } -1
```

Direct check through the lifting: $w\cdot\varphi(0.5)+b = \tfrac23(0.25) - \tfrac53 = -1.5$. ✓ **Same answer, no lifting needed.**

### Why this is a big deal

For this tiny example lifting was cheap. But kernels can correspond to feature spaces with **thousands, millions, or even infinitely many** dimensions, while $K(x,z)$ still costs about as much as a single dot product. The SVM solves a *linear* problem in that huge space, at the price of working with an $n\times n$ table of kernel values.

The same idea in 2-D: circles become separable once we add $z = x_1^2 + x_2^2$:

![Lifting circles into 3-D](images/06_kernel_lift_3d.gif)

## Part E · Popular kernels

| Kernel | $K(x, z)$ | Feature space | When to use |
|---|---|---|---|
| **Linear** | $x\cdot z$ | the original features | lots of features (text), or the data is roughly linear. Fast. |
| **Polynomial** | $(\gamma\, x\cdot z + r)^p$ | all products of features up to degree $p$ | feature interactions matter |
| **RBF / Gaussian** | $\exp\left(-\gamma\lVert x-z\rVert^2\right)$ | infinite-dimensional | **default choice** for non-linear problems |
| **Sigmoid** | $\tanh(\kappa\, x\cdot z + r)$ | (not always a valid kernel) | rarely; historical link to neural nets |

Our example's kernel $xz + x^2z^2$ is a cousin of the polynomial kernel with $p = 2$.

> 📘 **Definition: Linear kernel.** $K(x,z) = x\cdot z$ (feature map $\varphi(x) = x$, i.e. no lifting).
>
> 📘 **Definition: Polynomial kernel.** $K(x,z) = (\gamma\,x\cdot z + r)^p$ with degree $p\in\lbrace 1,2,\dots\rbrace$, $\gamma>0$ and $r\ge0$. Its feature space contains all products of up to $p$ of the original features.
>
> 📘 **Definition: RBF (Gaussian) kernel.** $K(x,z) = \exp\left(-\gamma\lVert x-z\rVert^2\right)$ with $\gamma>0$; "RBF" means *radial basis function*, because $K$ depends only on the distance $\lVert x - z\rVert$. Its feature space is infinite-dimensional.

**What makes a valid kernel?**

> 📘 **Definition: Positive semi-definite (PSD) matrix.** A symmetric matrix $M$ with $v^\top M v\ge 0$ for every vector $v$ (equivalently, all eigenvalues ≥ 0).
>
> 📘 **Definition: Valid (Mercer) kernel.** A symmetric function $K$ such that for **every** finite set of points $x_1,\dots,x_n$ the kernel matrix $K_{ij} = K(x_i,x_j)$ is positive semi-definite (*Mercer's condition*). Exactly these functions can be written as $\varphi(x)\cdot\varphi(z)$ for some feature map. For a valid kernel, the SVM dual stays convex and has a global optimum.

![Kernels compared](images/06_kernels_compare.png)

### The RBF kernel's γ

The RBF kernel measures **similarity**: $K = 1$ for identical points, falling towards 0 as they move apart. **γ** controls how fast it falls.

> 📘 **Definition: γ (gamma).** The positive parameter in the RBF kernel $e^{-\gamma\lVert x-z\rVert^2}$. The quantity $1/\sqrt{\gamma}$ acts as a length scale: points much farther apart than that have $K\approx0$ and so barely influence each other. Like C, γ is a hyperparameter.

In practice:

- **small γ**: each point influences a wide area, giving a smooth, almost linear boundary (may underfit)
- **large γ**: each point only influences its immediate neighbourhood, giving wiggly islands around training points (overfits)

γ and C interact, so they're tuned **together** with a grid search.

> 📘 **Definition: Grid search.** Evaluating every combination of hyperparameter values from a predefined grid (e.g. all pairs from $C\in\lbrace0.1,1,10,100\rbrace$ and $\gamma\in\lbrace0.01,0.1,1,10\rbrace$) with cross-validation, and keeping the combination with the best score.

![RBF: gamma vs C](images/06_rbf_gamma_C.png)

## Try it yourself

- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb), section *"Example 4"*: the custom kernel above in scikit-learn.
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/02_svm_easy_dataset.ipynb): interactive γ and C sliders on moons and circles.

---

[⬅ Example 3](05-example-3-soft-margin.md) · [SVM home](README.md) · [Next: Math cheat-sheet ➡](07-math-cheatsheet.md)
