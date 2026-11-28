# 7 · SVM math cheat-sheet

> Every formula from the worked examples, in one place, in the order they build on each other. Each block links back to the example where it was introduced. The full definitions, with plain-English explanations, are on the [vocabulary page](02-vocabulary.md).

[⬅ Example 4](06-example-4-kernel-trick.md) · [SVM home](README.md) · [Next: How computers solve SVMs ➡](08-how-computers-solve-svm.md)

---

## 0. Key definitions (exam-style, one line each)

| Term | Definition |
|---|---|
| [Linearly separable](02-vocabulary.md#linearly-separable) | $\exists\, w, b$ with $y_i(w\cdot x_i+b) > 0$ for all $i$. |
| [Decision function](02-vocabulary.md#decision-function) | $f(x) = w\cdot x + b$; prediction $\hat y = \text{sign}(f(x))$. |
| [Functional margin](02-vocabulary.md#functional-margin) | $y_i f(x_i)$; positive iff $x_i$ is correctly classified. |
| [Geometric margin](02-vocabulary.md#geometric-margin) | $y_i f(x_i)/\lVert w\rVert$: signed distance from $x_i$ to the boundary. |
| [Margin of a classifier](02-vocabulary.md#margin-of-a-classifier) | $\rho = \min_i y_if(x_i)/\lVert w\rVert$: distance to the closest training point. |
| [Canonical form](02-vocabulary.md#canonical-form) | scaling of $(w,b)$ with $\min_i y_if(x_i) = 1$, so that $\rho = 1/\lVert w\rVert$. |
| [Margin hyperplanes](02-vocabulary.md#positive-and-negative-margin-hyperplanes) | $H_\pm = \lbrace x : w\cdot x + b = \pm1\rbrace$. |
| [Support vector](02-vocabulary.md#support-vector) | a training point with $\alpha_i > 0$ at the optimum. |
| [Free / bounded SV](02-vocabulary.md#free-and-bounded-support-vectors) | $0<\alpha_i<C$ (on the margin) / $\alpha_i = C$ (on, inside or past the margin). |
| [Slack variable](02-vocabulary.md#slack-variable) | $\xi_i\ge0$ with $y_if(x_i)\ge1-\xi_i$; at the optimum $\xi_i = \max(0, 1-y_if(x_i))$. |
| [Hinge loss](02-vocabulary.md#hinge-loss) | $\max(0,\ 1 - y\,f(x))$. |
| [C](02-vocabulary.md#regularisation-parameter-c) | weight of the total slack against $\tfrac12\lVert w\rVert^2$; upper bound on each $\alpha_i$. |
| [Lagrangian](02-vocabulary.md#lagrangian) | $L = g_0(u) - \sum_i\alpha_ic_i(u)$ for constraints $c_i(u)\ge0$, $\alpha_i \ge 0$. |
| [Dual problem](02-vocabulary.md#dual-problem) | $\max_{\alpha\ge0} \min_u L(u,\alpha)$. |
| [Strong duality](02-vocabulary.md#weak-and-strong-duality) | optimal primal value = optimal dual value. |
| [KKT conditions](02-vocabulary.md#kkt-conditions) | stationarity, primal feasibility, dual feasibility, complementary slackness. |
| [Complementary slackness](02-vocabulary.md#complementary-slackness) | $\alpha_i\,c_i(u) = 0$ for every constraint. |
| [Kernel](02-vocabulary.md#kernel) | $K(x,z) = \varphi(x)\cdot\varphi(z)$ for some feature map $\varphi$. |
| [Valid (Mercer) kernel](02-vocabulary.md#valid-mercer-kernel) | symmetric $K$ whose Gram matrix is PSD for every finite point set. |

## 1. Model

```math
f(x) = w\cdot x + b, \qquad \hat y = \text{sign}\big(f(x)\big), \qquad y\in\lbrace -1,+1\rbrace
```

## 2. Geometry ([Example 1](03-example-1-hard-margin-2-support-vectors.md))

```math
\text{distance from } x_0 \text{ to boundary} = \frac{|w\cdot x_0+b|}{\lVert w\rVert}, \qquad
\text{margin lines: } w\cdot x+b=\pm1, \qquad
\text{margin width} = \frac{2}{\lVert w\rVert}
```

## 3. Hard-margin primal ([Example 1](03-example-1-hard-margin-2-support-vectors.md#the-formula-behind-what-we-just-did))

```math
\min_{w,b}\ \tfrac12\lVert w\rVert^2 \quad\text{s.t.}\quad y_i(w\cdot x_i+b)\ge1\quad\forall i
```

## 4. Lagrangian and stationarity ([Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-2--the-general-tool-lagrange-multipliers))

```math
L(w,b,\alpha)=\tfrac12\lVert w\rVert^2-\sum_i\alpha_i\big[y_i(w\cdot x_i+b)-1\big],\qquad \alpha_i\ge0
```

```math
\nabla_w L = 0\ \Rightarrow\ w=\sum_i\alpha_iy_ix_i, \qquad \partial_b L=0\ \Rightarrow\ \sum_i\alpha_iy_i=0
```

## 5. Soft-margin primal ([Example 3](05-example-3-soft-margin.md#part-c--the-fix-let-points-break-the-rule-for-a-price))

```math
\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2+C\sum_i\xi_i \quad\text{s.t.}\quad y_i(w\cdot x_i+b)\ge1-\xi_i,\ \ \xi_i\ge0
```

Equivalent unconstrained **hinge-loss** form:

```math
\min_{w,b}\ \tfrac12\lVert w\rVert^2+C\sum_i\max\big(0,\ 1-y_i(w\cdot x_i+b)\big)
```

## 6. Dual (hard margin: drop the upper bound) ([Examples 2](04-example-2-three-support-vectors-and-the-dual.md#step-6--the-dual-problem) and [3](05-example-3-soft-margin.md#part-f--the-soft-margin-dual))

```math
\max_\alpha\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,K(x_i,x_j) \quad\text{s.t.}\quad 0\le\alpha_i\le C,\ \ \sum_i\alpha_iy_i=0
```

with $K(x_i,x_j)=x_i\cdot x_j$ for a linear SVM. In matrix form, with $Q_{ij} = y_iy_jK(x_i,x_j)$:

```math
\max_\alpha\ \mathbf 1^\top\alpha-\tfrac12\,\alpha^\top Q\,\alpha \quad\text{s.t.}\quad 0\le\alpha\le C,\ \ y^\top\alpha=0
```

## 7. KKT conditions ([Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-5--the-kkt-checklist), [Example 3](05-example-3-soft-margin.md#part-e--proving-its-optimal-the-soft-margin-kkt-checklist))

| $\alpha_i$ | $y_if(x_i)$ | Point is… |
|:-:|:-:|---|
| $0$ | $\ge 1$ | outside the street (not a support vector) |
| $0<\alpha_i<C$ | $= 1$ | exactly on the margin (**free** support vector) |
| $C$ | $\le 1$ | inside the street or misclassified (**bounded** support vector, $\xi_i=1-y_if(x_i)$) |

## 8. Recovering the model from α

```math
w=\sum_{i\in SV}\alpha_iy_ix_i, \qquad
b = y_s - \sum_{i\in SV}\alpha_iy_iK(x_i,x_s)\ \ \text{for any free SV } s, \qquad
f(x)=\sum_{i\in SV}\alpha_iy_iK(x_i,x)+b
```

(In practice, $b$ is averaged over all free support vectors for numerical stability.)

**Useful identities at the optimum (hard margin):** $\ \lVert w\rVert^2=\sum_i\alpha_i\ $ and primal value = dual value = $\tfrac12\lVert w\rVert^2$. In [Example 2](04-example-2-three-support-vectors-and-the-dual.md): $\sum\alpha_i = 1+\tfrac13+\tfrac23 = 2 = \lVert(1,1)\rVert^2$. ✓

## 9. Kernels ([Example 4](06-example-4-kernel-trick.md))

```math
K(x,z)=\varphi(x)\cdot\varphi(z)
```

| Name | $K(x,z)$ | Hyper-parameters |
|---|---|---|
| Linear | $x\cdot z$ | C |
| Polynomial | $(\gamma\, x\cdot z+r)^p$ | C, degree p, γ, r |
| RBF | $\exp(-\gamma\lVert x-z\rVert^2)$ | C, γ |

## 10. How the pieces connect

```mermaid
flowchart LR
  A["Widest street<br/>max 2/‖w‖"] --> B["Hard-margin primal<br/>min ½‖w‖²"]
  B -->|"noisy data:<br/>add slack ξ, penalty C"| C["Soft-margin primal"]
  C -->|"substitute ξ = hinge"| D["Hinge-loss form<br/>→ gradient descent"]
  C -->|"Lagrange multipliers α"| E["Dual problem<br/>0 ≤ α ≤ C"]
  E -->|"replace x·z by K(x,z)"| F["Kernel SVM<br/>curved boundaries"]
  E -->|"solve 2 α's at a time"| G["SMO / LIBSVM"]
```

---

[⬅ Example 4](06-example-4-kernel-trick.md) · [SVM home](README.md) · [Next: How computers solve SVMs ➡](08-how-computers-solve-svm.md)
