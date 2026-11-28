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

> 📘 **Definition: Big-O notation.** A cost is $O(g(n))$ if, for large $n$, it is at most a constant times $g(n)$. For example, $O(n^2)$ means doubling the number of points roughly quadruples the time (or memory).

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

Here $\mathbf 1$ is the all-ones vector, and $\alpha^\top Q\alpha = \sum_{i,j}\alpha_i\alpha_jQ_{ij}$.

> 📘 **Definition: Interior-point method.** A general algorithm for convex optimisation problems (including QPs) that approaches the optimum from *inside* the feasible region, solving a sequence of smoothed problems with Newton's method. Each step solves a linear system involving the full $n\times n$ matrix.

Any QP solver can solve it. That is exactly what the notebook does to reproduce our hand examples, in about 10 lines with `scipy.optimize.minimize`. The catch: these solvers need the full matrix $Q$ and cost roughly $O(n^3)$ time. That's fine for teaching, too slow for big data.

## 2 · SMO: change two α's at a time

**SMO** (John Platt, 1998) is the algorithm inside LIBSVM, and therefore inside scikit-learn's `SVC`. Its idea is beautifully simple:

> Pick **two** multipliers $\alpha_i, \alpha_j$. Freeze all the others. Solve the tiny 2-variable problem **exactly, with a formula**. Repeat until every point satisfies KKT.

> 📘 **Definition: Sequential Minimal Optimisation (SMO).** An iterative algorithm for the SVM dual. At each iteration it chooses two multipliers (the *working set*), maximises the dual over those two with all others held fixed (a closed-form update followed by clipping to the box), and stops when every example satisfies the KKT conditions to within a tolerance.
>
> 📘 **Definition: Working set.** The subset of dual variables optimised in one iteration while the rest stay fixed. In SMO it has exactly two elements.

**Why two and not one?** The constraint $\sum_k\alpha_ky_k = 0$ means that if you change one $\alpha$ alone, the sum breaks. Changing two at once lets them compensate: $y_i\Delta\alpha_i + y_j\Delta\alpha_j = 0$.

### One SMO step

1. **Pick a pair** $(i, j)$ that violates KKT. A good rule is the **maximal violating pair**: the $i$ and $j$ whose errors $E$ disagree the most. That's what the notebook and the animation below use. (Platt's original paper used heuristics; LIBSVM refines the rule with second-order information.)
   > 📘 **Definition: KKT violation.** Example $k$ *violates* KKT (beyond a tolerance) if its multiplier doesn't match its position: $\alpha_k = 0$ but $y_kf(x_k) < 1$; or $\alpha_k = C$ but $y_kf(x_k) > 1$; or $0<\alpha_k<C$ but $y_kf(x_k)\ne1$.

2. **Errors:** $E_k = f(x_k) - y_k$ for $k = i, j$, the gap between the current score and the label.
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
- **Kernel cache:** keep recently used rows of $K$ in memory (`cache_size` in scikit-learn), instead of storing the whole matrix.
- **Shrinking:** temporarily remove from consideration the examples whose α's appear settled at a bound (0 or C), then re-check them at the end.

![SMO in action](images/08_smo.gif)

*Left: the street after each SMO update. Right: the α's. Points with α = 0 aren't support vectors, and nothing exceeds C.*

**Cost:** usually between $O(n^2)$ and $O(n^3)$. Great up to tens of thousands of points, painful beyond ~100k.

## 3 · Linear SVMs: gradient descent on the hinge loss

If you only need a **linear** SVM, skip the dual entirely and minimise the [hinge-loss form](05-example-3-soft-margin.md#the-hinge-loss) directly:

```math
J(w,b) = \tfrac12\lVert w\rVert^2 + C\sum_i\max\big(0,\ 1-y_i(w\cdot x_i+b)\big)
```

The hinge has a kink at 1, so we use a **sub-gradient**.

> 📘 **Definition: Sub-gradient.** For a convex function $J$, a vector $s$ is a sub-gradient at $u$ if $J(v)\ge J(u) + s\cdot(v-u)$ for every $v$. Where $J$ is differentiable it equals the gradient; at a kink any slope between the left and right slopes qualifies.

Only points that violate the margin ($y_if(x_i)<1$) contribute:

```math
\nabla_w J = w - C\!\!\sum_{i:\ y_if(x_i)<1}\!\! y_i x_i, \qquad
\nabla_b J = -C\!\!\sum_{i:\ y_if(x_i)<1}\!\! y_i
```

Then repeat $w \leftarrow w - s\,\nabla_w J$, $b \leftarrow b - s\,\nabla_b J$.

> 📘 **Definition: Gradient descent.** An iterative method that minimises $J(u)$ by repeating $u\leftarrow u - s\,\nabla J(u)$, where $s>0$ is the *step size* or *learning rate*. With a sub-gradient in place of $\nabla J$ it is called *sub-gradient descent*.

![Gradient descent on the hinge loss](images/08_hinge_gradient_descent.gif)

Variants used in practice:

- **Stochastic** sub-gradient (one point or a mini-batch per step). The well-known **Pegasos** algorithm; in scikit-learn, `SGDClassifier(loss="hinge")`. It handles data that doesn't fit in memory.
- **Dual coordinate descent** (LIBLINEAR, used by `LinearSVC`). Like SMO, but without the bias in the constraint it can update **one** α at a time in closed form. Very fast on sparse, high-dimensional data like text.

> 📘 **Definition: Stochastic gradient descent (SGD).** Gradient descent in which $\nabla J$ is replaced at each step by an estimate computed from one randomly chosen example or a small random *mini-batch*. Each step is cheap, and on average it points downhill.
>
> 📘 **Definition: Coordinate descent.** A method that, at each step, optimises the objective over **one** variable with all others held fixed, cycling through the variables.
>
> 📘 **Definition: Sparse data.** Data in which most feature values are zero (e.g. word counts in text, where each document uses few of the possible words). Algorithms that skip the zeros run much faster.

**Cost:** roughly linear in the number of points, $O(n\cdot d)$ per pass. Millions of points are fine.

## 4 · Approximating kernels for huge data

The RBF kernel's feature space is infinite-dimensional, but you can build a **finite random approximation** $z(x)$ with a few hundred dimensions so that $z(x)\cdot z(x') \approx K(x,x')$:

- **Random Fourier features** (`sklearn.kernel_approximation.RBFSampler`)
- **Nyström** (`sklearn.kernel_approximation.Nystroem`): uses a random subset of training points as landmarks

> 📘 **Definition: Random Fourier features.** For the RBF kernel, the map $z(x) = \sqrt{2/D}\,\big(\cos(\omega_1\cdot x + c_1), \dots, \cos(\omega_D\cdot x + c_D)\big)$ with random $\omega_k \sim \mathcal N(0, 2\gamma I)$ and $c_k$ uniform on $[0, 2\pi]$. Then $z(x)\cdot z(x')\approx K(x,x')$, and the error shrinks as $D$ grows.
>
> 📘 **Definition: Nyström approximation.** Approximating the $n\times n$ kernel matrix by $K \approx K_{nm}K_{mm}^{-1}K_{mn}$, using the kernel values against $m\ll n$ randomly chosen *landmark* points.

Then train a fast linear SVM on $z(x)$. You get most of the kernel's power at linear-SVM speed.

---

## The practitioner's checklist

1. **Scale your features** (e.g. `StandardScaler`). SVMs are built on dot products and distances, so a feature measured in thousands drowns out one measured in decimals. This is the #1 beginner mistake.

   > 📘 **Definition: Standardisation.** Replace each feature $x_j$ by $(x_j - \mu_j)/\sigma_j$, where $\mu_j$ and $\sigma_j$ are its mean and standard deviation computed **on the training set only**. Afterwards each feature has mean 0 and standard deviation 1.
2. **Start simple:** try `LinearSVC` first. If it underfits, move to `SVC(kernel="rbf")`.
3. **Tune C and γ together** with cross-validation on a **log grid**, e.g. $C\in\lbrace 0.1, 1, 10, 100\rbrace$, $\gamma\in\lbrace 0.001, 0.01, 0.1, 1\rbrace$ (`GridSearchCV`).
4. **Imbalanced classes?** Use `class_weight="balanced"`. It gives the rare class a larger C.

   > 📘 **Definition: Imbalanced classes / class weights.** A dataset is *imbalanced* when one class has many more examples than the other. *Class weights* replace C by $C\cdot c_{y_i}$ for each example, so mistakes on the rare class cost more. "Balanced" sets $c_k = n / (2\,n_k)$, where $n_k$ is the size of class $k$.
5. **More than two classes?** SVMs are binary at heart. `SVC` trains one SVM per **pair** of classes (one-vs-one); `LinearSVC` trains one per class against the rest (one-vs-rest). Both are automatic.

   > 📘 **Definition: One-vs-one / one-vs-rest.** For $K$ classes, *one-vs-one* trains $K(K-1)/2$ binary classifiers, one per pair of classes, and predicts by majority vote. *One-vs-rest* trains $K$ classifiers, each separating one class from all the others, and predicts the class whose classifier gives the highest score.
6. **Need probabilities?** The SVM score $f(x)$ is not a probability. `SVC(probability=True)` fits a sigmoid on top (**Platt scaling**) using extra internal cross-validation, so it's slower.

   > 📘 **Definition: Platt scaling.** Estimating $P(y=+1\mid x) = 1/\big(1 + \exp(A\,f(x) + B)\big)$, with $A$ and $B$ fitted by maximum likelihood on held-out SVM scores.
7. **Use a `Pipeline`**, so the scaler is fit only on training folds and no information leaks from the test set.

   > 📘 **Definition: Data leakage.** Using any information from validation or test data during training or tuning (e.g. computing the scaler's mean on all data before splitting). It makes the measured performance over-optimistic. A scikit-learn *Pipeline* chains preprocessing and model so each step is fitted on training data only.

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

> 📘 **Definition: ν-SVM.** A reparametrisation of the soft-margin SVM that replaces C by $\nu\in(0,1]$. ν is an upper bound on the fraction of margin errors and a lower bound on the fraction of support vectors.
>
> 📘 **Definition: Support vector regression (SVR) and ε-insensitive loss.** SVR predicts a real number $f(x)$ and uses the loss $\max(0,\ |y - f(x)| - \varepsilon)$: errors smaller than $\varepsilon$ are free. It's the regression analogue of the hinge loss.

## Try it yourself

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb), sections *"Solver 1/2/3"*. A QP solver, SMO and hinge-loss gradient descent, each in under 40 lines, all checked against scikit-learn.

---

[⬅ Math cheat-sheet](07-math-cheatsheet.md) · [SVM home](README.md) · [Next: Exercises ➡](09-exercises.md)
