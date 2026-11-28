# 9 · Exercises (with full solutions)

> Pencil and paper first, then open the solution. Each exercise mirrors one of the worked examples. You can check any numeric answer in the [from-scratch notebook](notebooks/01_svm_from_scratch.ipynb) by changing the data in the first cell.

[⬅ How computers solve SVMs](08-how-computers-solve-svm.md) · [SVM home](README.md)

---

### Exercise 0 · Definitions (⭐, do this first)

Write the precise definition of each term, with its formula, without looking. Then compare with the solution (or the [vocabulary page](02-vocabulary.md)).

1. Linearly separable dataset
2. Functional margin and geometric margin of an example
3. Canonical form of $(w, b)$, and the positive and negative margin hyperplanes
4. Support vector (the precise, α-based version) and free vs bounded support vector
5. Slack variable, and the hinge loss
6. The four KKT conditions for the hard-margin SVM
7. Strong duality
8. Kernel, and a valid (Mercer) kernel

<details><summary>Solution</summary>

1. $\lbrace(x_i, y_i)\rbrace$ is linearly separable if there exist $w, b$ with $y_i(w\cdot x_i+b) > 0$ for every $i$.
2. Functional margin: $y_i(w\cdot x_i + b)$. Geometric margin: $y_i(w\cdot x_i + b)/\lVert w\rVert$, the signed distance from $x_i$ to the boundary.
3. $(w,b)$ is in canonical form if $\min_i y_i(w\cdot x_i+b) = 1$. Then $H_+ = \lbrace x: w\cdot x + b = +1\rbrace$ and $H_- = \lbrace x: w\cdot x+b=-1\rbrace$.
4. A support vector is a training point with $\alpha_i > 0$ in the optimal dual solution. It is free if $0<\alpha_i<C$ (then $y_if(x_i) = 1$), and bounded if $\alpha_i = C$ (then $y_if(x_i)\le1$).
5. Slack: $\xi_i\ge0$ with $y_i(w\cdot x_i+b)\ge1-\xi_i$; at the optimum $\xi_i = \max(0, 1-y_if(x_i))$. Hinge loss: $\max(0,\ 1-y\,f(x))$.
6. Stationarity: $w = \sum_i\alpha_iy_ix_i$ and $\sum_i\alpha_iy_i = 0$. Primal feasibility: $y_i(w\cdot x_i+b)\ge1$. Dual feasibility: $\alpha_i\ge0$. Complementary slackness: $\alpha_i\big[y_i(w\cdot x_i+b)-1\big] = 0$.
7. The optimal value of the dual problem equals the optimal value of the primal problem (zero duality gap).
8. A kernel is a function with $K(x,z) = \varphi(x)\cdot\varphi(z)$ for some feature map $\varphi$. $K$ is a valid (Mercer) kernel if it is symmetric and its Gram matrix $[K(x_i,x_j)]$ is positive semi-definite for every finite set of points.

</details>

---

### Exercise 1 · Reading a model (⭐)

An SVM has $w = (2, -1)$ and $b = 1$.
(a) Classify $(1, 1)$ and $(0, 3)$. (b) How wide is the street? (c) Is $(0, 0.5)$ inside the street?

<details><summary>Solution</summary>

(a) $f(1,1) = 2 - 1 + 1 = 2 \Rightarrow +1$. $\ f(0,3) = 0 - 3 + 1 = -2 \Rightarrow -1$.

(b) $\lVert w\rVert = \sqrt{4+1} = \sqrt5$, so the width is $2/\sqrt5 \approx 0.894$.

(c) $f(0, 0.5) = -0.5 + 1 = 0.5$. Since $|f| < 1$, **yes**, it's inside the street (on the +1 side).

</details>

---

### Exercise 2 · Hard margin, two support vectors (⭐, like Example 1)

Class −1: $(0,0)$, $(-1,1)$. Class +1: $(2,0)$, $(3,1)$. Find $w$, $b$, the support vectors and the margin width.

<details><summary>Solution</summary>

Closest cross-class pair: $(0,0)\leftrightarrow(2,0)$, distance 2. The others are $\sqrt{10}$ or more.

$w \parallel (2,0)-(0,0)$, so $w = (k, 0)$. The margin equations give $2k + b = 1$ and $0 + b = -1$, so $k = 1$ and $b = -1$.

$w = (1, 0),\ b = -1$: the boundary is $x_1 = 1$. Check: $f(-1,1) = -2$ ✓, $f(3,1) = 2$ ✓. Width $= 2/1 = 2$. Support vectors: $(0,0)$ and $(2,0)$, each with $\alpha = \tfrac12$ (check: $\tfrac12(2,0) - \tfrac12(0,0) = (1,0)$ ✓).

</details>

---

### Exercise 3 · Three support vectors and the α's (⭐⭐, like Example 2)

Class −1: $(0,0)$, $(2,0)$, $(1,-1)$. Class +1: $(1,2)$, $(1,3)$. Guess the support vectors, solve for $w, b$, find the α's and run the KKT checklist.

<details><summary>Solution</summary>

Guess SV = $\lbrace (0,0), (2,0), (1,2)\rbrace$. Margin equations:

```math
b=-1,\qquad 2w_1+b=-1,\qquad w_1+2w_2+b=1 \;\Rightarrow\; w=(0,1),\ b=-1
```

The boundary is $x_2 = 1$, and the width is 2.

α's: $\alpha_p(1,2) - \alpha_1(0,0) - \alpha_2(2,0) = (0,1)$ and $\alpha_p = \alpha_1 + \alpha_2$.
From the $x_2$ component, $2\alpha_p = 1$, so $\alpha_p = \tfrac12$. From $x_1$: $\alpha_p - 2\alpha_2 = 0$, so $\alpha_2 = \tfrac14$ and then $\alpha_1 = \tfrac14$.

KKT: all α ≥ 0 ✓. $f(1,-1) = -2$ ✓, $f(1,3) = 2$ ✓. SVs on their margins ✓. **Optimal.**

</details>

---

### Exercise 4 · Spot the fake (⭐⭐, KKT)

For the data of Exercise 3, a classmate claims the optimal multipliers are $\alpha_{(0,0)} = \tfrac12$, $\alpha_{(2,0)} = 0$, $\alpha_{(1,2)} = \tfrac12$. Show without solving anything else that this can't be optimal.

<details><summary>Solution</summary>

Stationarity gives $w = \tfrac12(1,2) - \tfrac12(0,0) = (\tfrac12, 1)$. Both points with $\alpha>0$ must sit exactly on their margins:

- $(0,0)$, $y=-1$: $0 + b = -1 \Rightarrow b = -1$
- $(1,2)$, $y=+1$: $\tfrac12 + 2 + b = 1 \Rightarrow b = -1.5$

These two values of $b$ contradict each other, so complementary slackness can't hold. **Not optimal.**

</details>

---

### Exercise 5 · Slack and the soft-margin cost (⭐⭐, like Example 3)

Class −1: $(0,0)$, $(1,1)$, $(2.5, 0)$. Class +1: $(3,0)$, $(4,1)$, $(1.5, 2)$.
For the candidate $w=(1,0)$, $b=-2$ and $C = 0.5$: compute every $\xi_i$, say which points are misclassified, and compute the total cost $\tfrac12\lVert w\rVert^2 + C\sum\xi_i$.

<details><summary>Solution</summary>

$f(x) = x_1 - 2$.

| Point | $y$ | $f$ | $yf$ | $\xi$ |
|---|:-:|:-:|:-:|:-:|
| (0,0) | −1 | −2 | 2 | 0 |
| (1,1) | −1 | −1 | 1 | 0 |
| (2.5,0) | −1 | 0.5 | −0.5 | **1.5** (misclassified) |
| (3,0) | +1 | 1 | 1 | 0 |
| (4,1) | +1 | 2 | 2 | 0 |
| (1.5,2) | +1 | −0.5 | −0.5 | **1.5** (misclassified) |

Cost $= \tfrac12(1) + 0.5\,(3) = 2$.

</details>

---

### Exercise 6 · A polynomial kernel by hand (⭐⭐, like Example 4)

Let $K(x,z) = (x\cdot z + 1)^2$ in 2-D, with $x = (1,2)$ and $z = (3,-1)$.
(a) Compute $K(x,z)$ directly.
(b) The matching feature map is $\varphi(x) = (x_1^2,\ x_2^2,\ \sqrt2x_1x_2,\ \sqrt2x_1,\ \sqrt2x_2,\ 1)$. Compute $\varphi(x)\cdot\varphi(z)$ and confirm it matches.

<details><summary>Solution</summary>

(a) $x\cdot z = 3 - 2 = 1$, so $K = (1+1)^2 = 4$.

(b) $\varphi(x) = (1, 4, 2\sqrt2, \sqrt2, 2\sqrt2, 1)$ and $\varphi(z) = (9, 1, -3\sqrt2, 3\sqrt2, -\sqrt2, 1)$.
Dot product: $9 + 4 - 12 + 6 - 4 + 1 = 4$ ✓.

The kernel needed 3 multiplications; the explicit route needed a 6-D vector per point. For degree $d$ in $p$ dimensions the gap explodes.

</details>

---

### Exercise 7 · Feel the RBF γ (⭐)

Compute $K(x,z) = e^{-\gamma\lVert x-z\rVert^2}$ for $x = (0,0)$, $z=(1,1)$ with $\gamma = 0.5$ and with $\gamma = 5$. What does this say about how "far" each point's influence reaches?

<details><summary>Solution</summary>

$\lVert x - z\rVert^2 = 2$. With $\gamma=0.5$: $e^{-1}\approx 0.37$, so the points are still fairly similar. With $\gamma = 5$: $e^{-10}\approx 0.000045$, so they're essentially unrelated.

Large γ means each training point only "sees" its immediate neighbours, which gives a wigglier boundary and a higher risk of overfitting.

</details>

---

### Exercise 8 · Concept check (⭐)

1. You delete a training point that is **not** a support vector and retrain. What changes?
2. Why must features be scaled before training an SVM?
3. In Example 3, why does raising C above ½ not change the solution at all?

<details><summary>Solution</summary>

1. Nothing. The solution depends only on support vectors (points with $\alpha_i > 0$).
2. The margin is measured with Euclidean distance (and kernels use dot products or distances), so a feature with a large numeric range dominates the geometry regardless of how informative it is.
3. The two outliers sit on the *wrong* side of every reasonable boundary. Narrowing the street (larger $\lVert w\rVert$) would push them even further past their margin lines and *increase* their slack. So once C is large enough to fix A and D on the margin, there's nothing more to gain.

</details>

---

[⬅ How computers solve SVMs](08-how-computers-solve-svm.md) · [SVM home](README.md)
