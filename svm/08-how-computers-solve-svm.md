# 8 · How computers actually solve SVMs

> **Goal of this page:** our hand method (*guess the support vectors, then check KKT*) can't scale to real datasets. Here is what libraries like **scikit-learn**, **LIBSVM** and **LIBLINEAR** really do, explained without code first and then with small, readable implementations in the notebook.

[⬅ Math cheat-sheet](07-math-cheatsheet.md) · [SVM home](README.md) · [Next: Exercises ➡](09-exercises.md)

---

## Why not just guess-and-check?

With $n$ points, there are $2^n$ possible sets of support vectors. Even 50 points gives about $10^{15}$ guesses. We need algorithms that **walk towards** the optimum.

It also helps to see what the solver is up against. The dual uses an $n\times n$ **kernel matrix** $K_{ij} = K(x_i, x_j)$:

| $n$ (training points) | entries in $K$ | memory (8 bytes each) |
|---:|---:|---:|
| 1 000 | $10^6$ | 8 MB |
| 10 000 | $10^8$ | 800 MB |
| 100 000 | $10^{10}$ | **80 GB** 😱 |

So practical solvers must avoid ever building the whole matrix.

## Four families of solvers

| Approach | Solves | Used by | Good for |
|---|---|---|---|
| 1. General QP solver | dual (or primal) | `cvxopt`, `quadprog`, `scipy` | teaching, ≲ 2 000 points |
| 2. **SMO** (Sequential Minimal Optimisation) | dual, any kernel | **LIBSVM → `sklearn.svm.SVC`** | kernel SVMs up to ~100k points |
| 3. Primal gradient / dual coordinate descent | linear SVM only | **LIBLINEAR → `LinearSVC`**, `SGDClassifier` | millions of points, many features (text) |
| 4. Kernel approximation + linear SVM | approx. kernel SVM | `RBFSampler`, `Nystroem` + `LinearSVC` | huge data that still needs non-linearity |

---

## 1 · General-purpose quadratic programming

The dual is a textbook **quadratic program**:

```math
\min_\alpha\ \tfrac12\alpha^\top Q\alpha - \mathbf 1^\top\alpha
\quad\text{s.t.}\quad 0\le\alpha\le C,\ \ y^\top\alpha = 0,
\qquad Q_{ij}=y_iy_jK(x_i,x_j)
```

Any QP solver (e.g. interior-point methods) can solve it. That is exactly what the notebook does to reproduce our hand examples, in about 10 lines with `scipy.optimize.minimize`. The catch: these solvers need the full matrix $Q$ and cost roughly $O(n^3)$ time. That's fine for teaching, too slow for big data.

## 2 · SMO: change two α's at a time

**SMO** (John Platt, 1998) is the algorithm inside LIBSVM, and therefore inside scikit-learn's `SVC`. Its idea is beautifully simple:

> Pick **two** multipliers $\alpha_i, \alpha_j$. Freeze all the others. Solve the tiny 2-variable problem **exactly, with a formula**. Repeat until every point satisfies KKT.

**Why two and not one?** The constraint $\sum_k\alpha_ky_k = 0$ means that if you change one $\alpha$ alone, the sum breaks. Changing two at once lets them compensate: $y_i\Delta\alpha_i + y_j\Delta\alpha_j = 0$.

### One SMO step

1. **Pick a pair** $(i, j)$ that violates KKT. A good rule is the **maximal violating pair**: the $i$ and $j$ whose errors $E$ disagree the most. That's what the notebook and the animation below use. (Platt's original paper used heuristics; LIBSVM refines the rule with second-order information.)
2. **Errors:** $E_k = f(x_k) - y_k$ for $k = i, j$.
3. **Curvature** along the line where $\alpha_i,\alpha_j$ can move: $\eta = K_{ii} + K_{jj} - 2K_{ij}$. This equals $\lVert\varphi(x_i)-\varphi(x_j)\rVert^2 \ge 0$.
4. **Unconstrained optimum** for $\alpha_j$:

   ```math
   \alpha_j^{\text{new}} = \alpha_j + \frac{y_j\,(E_i - E_j)}{\eta}
   ```

5. **Clip** to the box. Both α's must stay in $[0, C]$ and keep their weighted sum fixed, which gives bounds $[L, H]$:

   ```math
   y_i \ne y_j:\ \ L=\max(0,\alpha_j-\alpha_i),\ H=\min(C,\,C+\alpha_j-\alpha_i)
   \qquad
   y_i = y_j:\ \ L=\max(0,\alpha_i+\alpha_j-C),\ H=\min(C,\,\alpha_i+\alpha_j)
   ```

6. **Compensate:** $\alpha_i^{\text{new}} = \alpha_i + y_iy_j(\alpha_j - \alpha_j^{\text{new}})$.
7. **Update $b$** so that a free support vector sits exactly on its margin.

Each step is a handful of arithmetic operations and only needs **two rows** of the kernel matrix. LIBSVM adds a few engineering tricks:

- **Working-set selection:** choose the pair that improves the objective the most (second-order information).
- **Kernel cache:** keep recently used rows of $K$ in memory (`cache_size` in scikit-learn).
- **Shrinking:** temporarily ignore points that are clearly not going to become support vectors.

![SMO in action](images/08_smo.gif)

*Left: the street after each SMO update. Right: the α's. Points with α = 0 aren't support vectors, and nothing exceeds C.*

**Cost:** usually between $O(n^2)$ and $O(n^3)$. Great up to tens of thousands of points, painful beyond ~100k.

## 3 · Linear SVMs: gradient descent on the hinge loss

If you only need a **linear** SVM, skip the dual entirely and minimise the [hinge-loss form](05-example-3-soft-margin.md#the-hinge-loss) directly:

```math
J(w,b) = \tfrac12\lVert w\rVert^2 + C\sum_i\max\big(0,\ 1-y_i(w\cdot x_i+b)\big)
```

The hinge has a kink at 1, so we use a **sub-gradient**. Only points that violate the margin ($y_if(x_i)<1$) contribute:

```math
\nabla_w J = w - C\!\!\sum_{i:\ y_if(x_i)<1}\!\! y_i x_i, \qquad
\nabla_b J = -C\!\!\sum_{i:\ y_if(x_i)<1}\!\! y_i
```

Then repeat $w \leftarrow w - \eta\,\nabla_w J$, $b \leftarrow b - \eta\,\nabla_b J$.

![Gradient descent on the hinge loss](images/08_hinge_gradient_descent.gif)

Variants used in practice:

- **Stochastic** sub-gradient (one point or a mini-batch per step). The well-known **Pegasos** algorithm; in scikit-learn, `SGDClassifier(loss="hinge")`. It handles data that doesn't fit in memory.
- **Dual coordinate descent** (LIBLINEAR, used by `LinearSVC`). Like SMO, but without the bias in the constraint it can update **one** α at a time in closed form. Very fast on sparse, high-dimensional data like text.

**Cost:** roughly linear in the number of points, $O(n\cdot d)$ per pass. Millions of points are fine.

## 4 · Approximating kernels for huge data

The RBF kernel's feature space is infinite-dimensional, but you can build a **finite random approximation** $z(x)$ with a few hundred dimensions so that $z(x)\cdot z(x') \approx K(x,x')$:

- **Random Fourier features** (`sklearn.kernel_approximation.RBFSampler`)
- **Nyström** (`sklearn.kernel_approximation.Nystroem`): uses a random subset of training points as landmarks

Then train a fast linear SVM on $z(x)$. You get most of the kernel's power at linear-SVM speed.

---

## The practitioner's checklist

1. **Scale your features** (e.g. `StandardScaler`). SVMs are built on dot products and distances, so a feature measured in thousands drowns out one measured in decimals. This is the #1 beginner mistake.
2. **Start simple:** try `LinearSVC` first. If it underfits, move to `SVC(kernel="rbf")`.
3. **Tune C and γ together** with cross-validation on a **log grid**, e.g. $C\in\lbrace 0.1, 1, 10, 100\rbrace$, $\gamma\in\lbrace 0.001, 0.01, 0.1, 1\rbrace$ (`GridSearchCV`).
4. **Imbalanced classes?** Use `class_weight="balanced"`. It gives the rare class a larger C.
5. **More than two classes?** SVMs are binary at heart. `SVC` trains one SVM per **pair** of classes (one-vs-one); `LinearSVC` trains one per class against the rest (one-vs-rest). Both are automatic.
6. **Need probabilities?** The SVM score $f(x)$ is not a probability. `SVC(probability=True)` fits a sigmoid on top (**Platt scaling**) using extra internal cross-validation, so it's slower.
7. **Use a `Pipeline`**, so the scaler is fit only on training folds and no information leaks from the test set.

### Which scikit-learn class should I use?

```mermaid
flowchart TD
  A{"How many training points?"} -->|"more than ~100k"| B["LinearSVC or SGDClassifier(loss='hinge')<br/>(+ RBFSampler / Nystroem if non-linear)"]
  A -->|"fewer than ~100k"| C{"Is a linear boundary enough?"}
  C -->|"yes / many features"| D["LinearSVC"]
  C -->|"no / not sure"| E["SVC(kernel='rbf')<br/>tune C and gamma"]
```

| Class | Kernel | Solver | Notes |
|---|---|---|---|
| `SVC` | any | LIBSVM (SMO) | the classic; exposes `support_vectors_`, `dual_coef_` |
| `NuSVC` | any | LIBSVM | uses ν ∈ (0, 1] instead of C: ≈ fraction of SVs / errors |
| `LinearSVC` | linear only | LIBLINEAR | much faster; squared hinge by default |
| `SGDClassifier(loss="hinge")` | linear only | SGD | streaming / out-of-core |
| `SVR`, `LinearSVR` | – | – | the regression version (ε-insensitive loss) |

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/backprop-to-basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb), sections *"Solver 1/2/3"*. A QP solver, SMO and hinge-loss gradient descent, each in under 40 lines, all checked against scikit-learn.

---

[⬅ Math cheat-sheet](07-math-cheatsheet.md) · [SVM home](README.md) · [Next: Exercises ➡](09-exercises.md)
