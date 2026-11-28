# 5 · Example 3: Soft margin, slack variables, C and the hinge loss

> **Goal of this page:** real data is noisy. We'll see one bad point wreck a hard-margin SVM, then fix it with **slack variables**. We'll compute the soft-margin objective **by hand** for different values of **C**, prove which answer is optimal with the soft-margin KKT conditions, and meet the **hinge loss**.
>
> **New ideas:** outliers, slack $\xi_i$, penalty $C$, hinge loss, box constraint $0\le\alpha_i\le C$.

[⬅ Example 2](04-example-2-three-support-vectors-and-the-dual.md) · [SVM home](README.md) · [Next: Example 4 ➡](06-example-4-kernel-trick.md)

---

## Part A · One noisy point ruins the hard margin

Start from the [Example 1](03-example-1-hard-margin-2-support-vectors.md) data, whose street was **2.83** wide. Now a lab assistant records one more −1 point, **O₁ = (2.5, 2.5)**, probably a measurement error.

> 📘 **Definition: Outlier.** An observation that lies far from the rest of the data of its class, typically because of a measurement or labelling error, so it isn't representative of the pattern we want to learn.

The data is still separable, so a hard margin still exists. The new closest pair is O₁ ↔ D(3,3), and the same steps as Example 1 give

```math
w = (2, 2),\quad b = -11,\qquad \text{width} = \frac{2}{\lVert w\rVert} = \frac{2}{2\sqrt2} \approx 0.71
```

![One outlier shrinks the street](images/05_one_outlier.png)

**One suspicious point shrank the street by 75%.** The hard margin trusts every point completely, so it is extremely sensitive to noise.

## Part B · Two noisy points: hard margin becomes impossible

Add a second noisy point, **O₂ = (1.5, 1.5)** labelled **+1**. Look along the diagonal: A(−), O₂(+), O₁(−), D(+). They alternate, so **no straight line can separate them**. The hard-margin constraints $y_i f(x_i)\ge 1$ have **no solution at all**.

> 📘 **Definition: Feasible / infeasible.** A *feasible point* of an optimisation problem is a choice of variables that satisfies every constraint. A problem with no feasible point is *infeasible*. The hard-margin SVM is feasible **if and only if** the data is linearly separable.

Our full dataset for the rest of the page:

| Point | $x$ | $y$ | | Point | $x$ | $y$ |
|:-:|:-:|:-:|---|:-:|:-:|:-:|
| A | (1, 1) | −1 | | D | (3, 3) | +1 |
| B | (0, 1) | −1 | | E | (4, 3) | +1 |
| C | (1, 0) | −1 | | F | (3, 4) | +1 |
| O₁ | (2.5, 2.5) | −1 | | O₂ | (1.5, 1.5) | +1 |

## Part C · The fix: let points break the rule, for a price

Give every point a **slack variable** $\xi_i \ge 0$ ("xi") that relaxes its constraint:

```math
y_i\,(w\cdot x_i + b) \;\ge\; 1 - \xi_i
```

| $\xi_i$ | Meaning |
|---|---|
| $\xi_i = 0$ | point is on or beyond its margin line. Perfect. |
| $0 < \xi_i \le 1$ | point is **inside the street** but still on the correct side |
| $\xi_i > 1$ | point is on the **wrong side**: misclassified |

> 📘 **Definition: Slack variable.** A variable $\xi_i\ge0$, one per training example, that relaxes the margin constraint to $y_i(w\cdot x_i+b)\ge 1-\xi_i$. It measures by how much example $i$ violates the hard-margin requirement, in units of $1/\lVert w\rVert$ (half the street width).

Slack can't be free, otherwise we'd set every $\xi_i$ huge and ignore the data. So we **pay** $C$ per unit of slack:

```math
\boxed{\ \min_{w,\,b,\,\xi}\ \ \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i
\qquad\text{subject to}\qquad y_i(w\cdot x_i+b)\ge 1-\xi_i,\quad \xi_i\ge 0\ }
```

This is the **soft-margin SVM**. $C$ is a knob *you* choose:

- **Small C:** slack is cheap, so the model prefers a **wide street** and tolerates violations.
- **Large C:** slack is expensive, so the model prefers a **narrow street** with few violations. As $C\to\infty$ we're back to the hard margin.

> 📘 **Definition: Soft-margin SVM (C-SVM).** The optimisation problem in the box above. Unlike the hard margin, it is feasible for **every** dataset (take $w = 0$, $b=0$, $\xi_i = 1$).
>
> 📘 **Definition: Regularisation parameter C.** The constant $C>0$ that sets the trade-off between the margin term $\tfrac12\lVert w\rVert^2$ and the total violation $\sum_i\xi_i$. It is a [hyperparameter](02-vocabulary.md#hyperparameter): chosen by you, not learned.

### The hinge loss

For fixed $w, b$, the smallest legal slack is $\xi_i = \max\big(0,\ 1 - y_i f(x_i)\big)$. Plugging that in removes the constraints entirely:

```math
\min_{w,\,b}\ \ \tfrac12\lVert w\rVert^2 \;+\; C\sum_i \underbrace{\max\big(0,\ 1 - y_i\,(w\cdot x_i+b)\big)}_{\text{hinge loss}}
```

![Hinge loss](images/05_hinge_loss.png)

The **hinge loss** is zero for points safely past their margin line and grows linearly as a point intrudes. This is the "regularisation + loss" form you'll see across all of machine learning, and it's how SVMs are trained by [gradient descent](08-how-computers-solve-svm.md).

> 📘 **Definition: Loss function.** A function $\ell(y, f(x))\ge0$ giving the cost of producing score $f(x)$ when the true label is $y$.
>
> 📘 **Definition: 0-1 loss.** $\ell_{0\text{-}1}(y,f(x)) = 1$ if $y\,f(x)\le 0$ (a mistake), else $0$. It counts errors, but it is not convex and has zero slope almost everywhere, so it can't be minimised efficiently.
>
> 📘 **Definition: Hinge loss.** $\ell_{\text{hinge}}(y, f(x)) = \max\big(0,\ 1 - y\,f(x)\big)$. It is convex, it is never smaller than the 0-1 loss, and at the soft-margin optimum $\xi_i = \ell_{\text{hinge}}(y_i, f(x_i))$.
>
> 📘 **Definition: Regularisation.** Adding a penalty on model complexity to the training objective: minimise (total loss) + λ·(complexity). Here the complexity term is $\tfrac12\lVert w\rVert^2$, and $C$ plays the role of $1/\lambda$.

---

## Part D · By hand: which street is best?

Let's compare three candidate streets. By symmetry every candidate is of the form $w = (a, a)$, so $f(x) = a\,(x_1+x_2) + b$. It helps to precompute $s = x_1 + x_2$ for each point: A: 2, B: 1, C: 1, O₁: 5 | D: 6, E: 7, F: 7, O₂: 3.

### Candidate 1: the Example 1 street, $w=(\tfrac12,\tfrac12),\ b=-2$, so $f = \tfrac{s}{2}-2$

| Point | $s$ | $f$ | $y$ | $y f$ | $\xi = \max(0, 1-yf)$ |
|:-:|:-:|:-:|:-:|:-:|:-:|
| A | 2 | −1 | −1 | 1 | 0 |
| B, C | 1 | −1.5 | −1 | 1.5 | 0, 0 |
| O₁ | 5 | +0.5 | −1 | −0.5 | **1.5** |
| D | 6 | +1 | +1 | 1 | 0 |
| E, F | 7 | +1.5 | +1 | 1.5 | 0, 0 |
| O₂ | 3 | −0.5 | +1 | −0.5 | **1.5** |

$\tfrac12\lVert w\rVert^2 = \tfrac12\left(\tfrac14+\tfrac14\right) = \tfrac14$, and $\sum\xi = 3$.

### Candidate 2: a wider street, $w=(\tfrac13,\tfrac13),\ b=-\tfrac43$, so $f = \tfrac{s-4}{3}$

| Point | $s$ | $f$ | $y$ | $y f$ | $\xi$ |
|:-:|:-:|:-:|:-:|:-:|:-:|
| A | 2 | −2/3 | −1 | 2/3 | **1/3** |
| B, C | 1 | −1 | −1 | 1 | 0, 0 |
| O₁ | 5 | +1/3 | −1 | −1/3 | **4/3** |
| D | 6 | +2/3 | +1 | 2/3 | **1/3** |
| E, F | 7 | +1 | +1 | 1 | 0, 0 |
| O₂ | 3 | −1/3 | +1 | −1/3 | **4/3** |

$\tfrac12\lVert w\rVert^2 = \tfrac12\cdot\tfrac29 = \tfrac19$, and $\sum\xi = \tfrac13+\tfrac43+\tfrac13+\tfrac43 = \tfrac{10}{3}$.

### Candidate 3: the narrow Part A street, $w=(2,2),\ b=-11$

Only O₂ violates: $f(O_2) = 6 - 11 = -5$, so $\xi = 6$. Then $\tfrac12\lVert w\rVert^2 = 4$ and $\sum\xi = 6$.

### Total cost $\ \tfrac12\lVert w\rVert^2 + C\sum\xi$

| Candidate | width | $\tfrac12\lVert w\rVert^2$ | $\sum\xi$ | cost at **C = 1** | cost at **C = 0.1** |
|---|:-:|:-:|:-:|:-:|:-:|
| 1 · medium street | 2.83 | 0.250 | 3.000 | **3.250** ✅ best | 0.550 |
| 2 · wide street | 4.24 | 0.111 | 3.333 | 3.444 | **0.444** ✅ best |
| 3 · narrow street | 0.71 | 4.000 | 6.000 | 10.000 | 4.600 |

**The best street depends on C.** With C = 1, violations are expensive enough that the medium street wins. With C = 0.1, violations are cheap and the wider street wins. The narrow street never wins: squeezing around O₁ just makes O₂'s error enormous.

![Soft margin solutions for C=1 and C=0.1](images/05_example3_soft_margin.png)

(The coloured bars show each point's slack $\xi$, its distance from its own margin line, measured in units of $1/\lVert w\rVert$.)

---

## Part E · Proving it's optimal: the soft-margin KKT checklist

Comparing three candidates doesn't prove there isn't a fourth, better one. For that we use KKT again. The soft margin adds one twist: **each $\alpha_i$ is capped at $C$**. The conditions become

| Point's situation | $y_i f(x_i)$ | $\alpha_i$ |
|---|:-:|:-:|
| outside the street | $> 1$ | $= 0$ |
| exactly on its margin line | $= 1$ | $0 \le \alpha_i \le C$ |
| inside the street or misclassified ($\xi_i > 0$) | $< 1$ | $= C$ |

plus, as before, $w = \sum\alpha_iy_ix_i$ and $\sum \alpha_i y_i = 0$.

> 📘 **Definition: Free and bounded support vectors.** In the soft-margin SVM, a support vector is **free** if $0<\alpha_i<C$. Then complementary slackness forces $\xi_i = 0$ and $y_if(x_i) = 1$, so it lies exactly on its margin hyperplane. It is **bounded** if $\alpha_i = C$, which allows $\xi_i\ge0$: it is on the margin, inside the street or misclassified.

### Check Candidate 1 at C = 1

- O₁ and O₂ have $\xi > 0$, so $\alpha_{O_1} = \alpha_{O_2} = C = 1$.
- A and D are on their margin lines, so they have unknown $\alpha_A, \alpha_D \in [0, 1]$. Everyone else has $\alpha = 0$.

**Balance** $\sum\alpha_iy_i = 0$: $\alpha_D + \alpha_{O_2} - \alpha_A - \alpha_{O_1} = 0 \Rightarrow \alpha_D = \alpha_A =: a$.

**Stationarity:**

```math
w = a\,(3,3) - a\,(1,1) + 1\cdot(1.5,1.5) - 1\cdot(2.5,2.5) = (2a - 1)\,(1, 1) = \left(\tfrac12, \tfrac12\right) \;\Longrightarrow\; a = \tfrac34
```

$0 \le \tfrac34 \le C = 1$ ✓. Every row of the table is satisfied ✓, so **Candidate 1 is the optimum for C = 1.**

> **Bonus:** for a general $C$ the same algebra gives $a = \tfrac14 + \tfrac C2$, and $a \le C$ requires $C \ge \tfrac12$. So Candidate 1 is optimal for **every** $C \ge \tfrac12$. Making C bigger can't help here, because the outliers sit on the wrong side and a narrower street would only make their errors worse.

### Check Candidate 2 at C = 0.1

Now A, D, O₁, O₂ all have $\xi>0$, so they all get $\alpha = C = 0.1$. B, C, E, F are exactly on the margin lines. By symmetry give each of them the same $\beta$. Balance holds automatically (two of each class), and

```math
w = 0.1\big[(3,3)+(1.5,1.5)-(1,1)-(2.5,2.5)\big] + \beta\big[(4,3)+(3,4)-(0,1)-(1,0)\big] = (0.1 + 6\beta)(1,1) = \left(\tfrac13,\tfrac13\right)
```

so $\beta = \tfrac{7}{180} \approx 0.039$, which is between 0 and $C = 0.1$ ✓. **Candidate 2 is the optimum for C = 0.1.**

### Strong duality, again

For C = 1, the soft-margin dual objective is $\sum\alpha_i - \tfrac12\lVert w\rVert^2 = \left(\tfrac34+\tfrac34+1+1\right) - \tfrac14 = 3.25$, exactly the primal cost from the table. ✓

### The full picture (computed in the notebook)

| C | optimal $w$ | street width |
|---|---|:-:|
| $C \ge \tfrac12$ | $(\tfrac12,\tfrac12)$ | 2.83 |
| $\tfrac13 \le C \le \tfrac12$ | $(C, C)$ (shrinks smoothly) | $\sqrt2/C$ |
| $\tfrac1{21} \le C \le \tfrac13$ | $(\tfrac13,\tfrac13)$ | 4.24 |

---

## Part F · The soft-margin dual

Repeating the Lagrange derivation from [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-6--the-dual-problem) with the extra $\xi$ terms, the slacks **cancel out completely** and the only change is an upper bound on each $\alpha$:

```math
\boxed{\ \max_{\alpha}\ \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,(x_i\cdot x_j)
\qquad\text{s.t.}\qquad 0 \le \alpha_i \le C,\quad \sum_i\alpha_iy_i = 0\ }
```

<details>
<summary><b>Show the derivation</b></summary>

Lagrangian with multipliers $\alpha_i\ge0$ for the margin constraints and $\mu_i \ge 0$ for $\xi_i\ge0$:

```math
L = \tfrac12\lVert w\rVert^2 + C\sum_i\xi_i - \sum_i\alpha_i\big[y_i(w\cdot x_i+b) - 1 + \xi_i\big] - \sum_i\mu_i\xi_i
```

Setting derivatives to zero:

```math
\frac{\partial L}{\partial w}=0 \Rightarrow w=\sum_i\alpha_iy_ix_i,\qquad
\frac{\partial L}{\partial b}=0 \Rightarrow \sum_i\alpha_iy_i=0,\qquad
\frac{\partial L}{\partial \xi_i}=0 \Rightarrow C-\alpha_i-\mu_i=0 .
```

The last one says $\alpha_i = C - \mu_i \le C$. Substituting back, every $\xi_i$ term is multiplied by $C - \alpha_i - \mu_i = 0$ and vanishes, leaving exactly the hard-margin dual plus the cap $\alpha_i\le C$.

</details>

This tiny change (the **box constraint**) is the only difference a solver sees between hard and soft margins.

> 📘 **Definition: Box constraint.** The constraint $0\le\alpha_i\le C$ on each dual variable of the soft-margin SVM. The feasible α's form an $n$-dimensional box, cut by the hyperplane $\sum_i\alpha_iy_i = 0$.

## Part G · Building intuition for C

![C sweep animation](images/05_C_sweep.gif)

- As C grows, the street narrows and fewer points are allowed inside.
- As C shrinks, the street widens and more points become support vectors.
- **There is no universally "right" C.** In practice it's chosen by **cross-validation**: try several values and keep the one that does best on held-out data. The [real-world notebook](notebooks/03_svm_real_world_breast_cancer.ipynb) does exactly this.

> 📘 **Definition: Overfitting and underfitting.** A model *overfits* when it fits the training data (including its noise) much better than new data: high training accuracy, low test accuracy. It *underfits* when it is too simple to capture the real pattern, so both are low. Very large C tends to overfit noisy data; very small C tends to underfit.
>
> 📘 **Definition: k-fold cross-validation.** Split the training data into $k$ equal parts (folds). For each fold, train on the other $k-1$ folds and score on that fold. The average of the $k$ scores estimates performance on unseen data and is used to pick hyperparameters such as C.

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb), section *"Example 3"*. Drag a slider for C and watch the street, the slacks and the α's change.

---

[⬅ Example 2](04-example-2-three-support-vectors-and-the-dual.md) · [SVM home](README.md) · [Next: Example 4 ➡](06-example-4-kernel-trick.md)
