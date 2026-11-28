# 2 · SVM Vocabulary: definitions of every term

> **How to use this page.** Every term gets three things:
>
> - a **📘 Definition**: the precise, textbook statement you'd write in an exam;
> - an **💬 In plain English** explanation of what it means;
> - a pointer to **where it's first used** in a worked example.
>
> You don't need to memorise it now. Skim it once, then come back whenever a word in a lesson is unclear. Every lesson links here.

[⬅ What is SVM](01-what-is-svm.md) · [SVM home](README.md) · [Next: Example 1 ➡](03-example-1-hard-margin-2-support-vectors.md)

---

![Anatomy of an SVM](images/02_anatomy.png)

## Index

| Section | Terms |
|---|---|
| [A · Math background](#a--math-background) | [vector](#vector-and-feature-vector), [dot product](#dot-product), [norm](#euclidean-norm), [hyperplane](#hyperplane), [half-space](#half-space), [distance to a hyperplane](#distance-from-a-point-to-a-hyperplane), [linear separability](#linearly-separable), [sign function](#sign-function), [convex function](#convex-function), [convex optimisation problem](#convex-optimisation-problem), [quadratic program](#quadratic-program), [gradient](#gradient), [sub-gradient](#sub-gradient) |
| [B · The classifier](#b--the-classifier) | [training set](#training-set), [label](#label), [binary classifier](#binary-classifier), [linear classifier](#linear-classifier), [weight vector](#weight-vector-normal-vector), [bias](#bias), [decision function](#decision-function), [decision boundary](#decision-boundary) |
| [C · The margin](#c--the-margin) | [functional margin](#functional-margin), [geometric margin](#geometric-margin), [margin of a classifier](#margin-of-a-classifier), [canonical form](#canonical-form), [positive / negative margin hyperplane](#positive-and-negative-margin-hyperplanes), [margin width](#margin-width), [maximum-margin hyperplane](#maximum-margin-hyperplane), [support vector](#support-vector), [free / bounded support vector](#free-and-bounded-support-vectors) |
| [D · Hard and soft margins](#d--hard-and-soft-margins) | [hard-margin SVM](#hard-margin-svm), [outlier](#outlier), [slack variable](#slack-variable), [soft-margin SVM](#soft-margin-svm), [C](#regularisation-parameter-c), [loss function](#loss-function), [0-1 loss](#0-1-loss), [hinge loss](#hinge-loss), [regularisation](#regularisation) |
| [E · Optimisation and duality](#e--optimisation-and-duality) | [primal problem](#primal-problem), [feasible point](#feasible-point), [Lagrange multiplier](#lagrange-multiplier), [Lagrangian](#lagrangian), [dual function](#lagrange-dual-function), [dual problem](#dual-problem), [weak / strong duality](#weak-and-strong-duality), [KKT conditions](#kkt-conditions), [stationarity](#stationarity), [primal / dual feasibility](#primal-and-dual-feasibility), [complementary slackness](#complementary-slackness), [box constraint](#box-constraint) |
| [F · Kernels](#f--kernels) | [feature map](#feature-map-and-feature-space), [kernel](#kernel), [Gram matrix](#gram-matrix-kernel-matrix), [positive semi-definite](#positive-semi-definite-matrix), [valid (Mercer) kernel](#valid-mercer-kernel), [kernel trick](#kernel-trick), [linear](#linear-kernel), [polynomial](#polynomial-kernel), [RBF kernel](#rbf-gaussian-kernel), [γ](#gamma-γ) |
| [G · Solvers](#g--solvers) | [SMO](#sequential-minimal-optimisation-smo), [working set](#working-set), [KKT violation](#kkt-violation), [(stochastic) gradient descent](#gradient-descent-and-stochastic-gradient-descent), [coordinate descent](#coordinate-descent) |
| [H · Training and evaluating in practice](#h--training-and-evaluating-in-practice) | [hyperparameter](#hyperparameter), [train / test set](#training-validation-and-test-sets), [overfitting / underfitting](#overfitting-and-underfitting), [cross-validation](#k-fold-cross-validation), [grid search](#grid-search), [standardisation](#standardisation-feature-scaling), [class weights](#class-weights), [data leakage](#data-leakage), [confusion matrix](#confusion-matrix), [accuracy, precision, recall, specificity](#accuracy-precision-recall-specificity), [ROC / AUC](#roc-curve-and-auc), [one-vs-one / one-vs-rest](#one-vs-one-and-one-vs-rest), [Platt scaling](#platt-scaling) |

---

## A · Math background

#### Vector and feature vector
📘 **Definition.** A *vector* in $\mathbb{R}^d$ is an ordered list of $d$ real numbers $x = (x_1, \dots, x_d)$. A *feature vector* is a vector whose entries (*features*) are measurements describing one example.

💬 **In plain English:** one dot on the plot. In 2-D, its two coordinates are the two measurements.

#### Dot product
📘 **Definition.** For $x, z \in \mathbb{R}^d$, the *dot product* (inner product) is $x\cdot z = \sum_{j=1}^{d} x_j z_j$. Geometrically, $x\cdot z = \lVert x\rVert\,\lVert z\rVert\cos\theta$, where $\theta$ is the angle between them.

💬 **In plain English:** a single number measuring how much two vectors point the same way. It is positive if they point roughly together, zero if perpendicular, negative if opposite.

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md).

#### Euclidean norm
📘 **Definition.** The *Euclidean norm* (length) of $x\in\mathbb{R}^d$ is $\lVert x\rVert = \sqrt{x\cdot x} = \sqrt{x_1^2+\dots+x_d^2}$. The distance between two points is $\lVert x - z\rVert$.

💬 **In plain English:** the length of the arrow, by Pythagoras.

#### Hyperplane
📘 **Definition.** For a non-zero vector $w\in\mathbb{R}^d$ and a number $b\in\mathbb{R}$, the set $H = \lbrace x\in\mathbb{R}^d : w\cdot x + b = 0\rbrace$ is a *hyperplane*: a flat subset of dimension $d-1$. The vector $w$ is perpendicular (*normal*) to $H$.

💬 **In plain English:** a line in 2-D, a flat plane in 3-D, and the same idea in more dimensions.

**First used in:** [Lesson 1](01-what-is-svm.md).

#### Half-space
📘 **Definition.** A hyperplane $w\cdot x + b = 0$ splits $\mathbb{R}^d$ into two open *half-spaces*: $\lbrace x : w\cdot x+b > 0\rbrace$ and $\lbrace x : w\cdot x+b < 0\rbrace$.

💬 **In plain English:** the two sides of the line.

#### Distance from a point to a hyperplane
📘 **Definition.** The (perpendicular) distance from a point $x_0$ to the hyperplane $w\cdot x+b=0$ is $\dfrac{|w\cdot x_0 + b|}{\lVert w\rVert}$. Without the absolute value, $\dfrac{w\cdot x_0 + b}{\lVert w\rVert}$ is the *signed distance*: positive on the side $w$ points to.

💬 **In plain English:** how far you'd walk, at right angles, from the point to the line.

**First used in:** [Example 1, step 5](03-example-1-hard-margin-2-support-vectors.md#step-5--how-wide-is-the-street).

#### Linearly separable
📘 **Definition.** A labelled dataset $\lbrace(x_i, y_i)\rbrace_{i=1}^n$ with $y_i\in\lbrace -1,+1\rbrace$ is *linearly separable* if there exist $w\in\mathbb{R}^d$ and $b\in\mathbb{R}$ such that $y_i(w\cdot x_i + b) > 0$ for every $i$.

💬 **In plain English:** some straight line (hyperplane) has all the +1 points on one side and all the −1 points on the other, with no exceptions.

**First used in:** [Lesson 1](01-what-is-svm.md) and [Example 3](05-example-3-soft-margin.md).

#### Sign function
📘 **Definition.** $\text{sign}(t) = +1$ if $t > 0$ and $-1$ if $t < 0$. (The value at $t=0$ is a convention; points exactly on the boundary are rare and can be assigned either class.)

💬 **In plain English:** keep only whether a number is positive or negative.

#### Convex function
📘 **Definition.** A function $g$ is *convex* if for all points $u, v$ and every $\theta\in[0,1]$: $\ g(\theta u + (1-\theta)v) \le \theta\, g(u) + (1-\theta)\, g(v)$.

💬 **In plain English:** the graph is shaped like a bowl. The straight chord between any two points on the graph never goes below the graph.

#### Convex optimisation problem
📘 **Definition.** Minimising a convex function subject to constraints $c_i(u) \le 0$ with each $c_i$ convex, and equality constraints that are affine (linear plus constant). **Key property:** every local minimum is a global minimum.

💬 **In plain English:** a "bowl-shaped" problem: if you keep walking downhill you're guaranteed to reach the very best answer, with no false bottoms to get stuck in. The SVM is one, which is why its answer is unique and reliable.

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md#the-formula-behind-what-we-just-did).

#### Quadratic program
📘 **Definition.** A *quadratic program* (QP) is an optimisation problem of the form $\min_u\ \tfrac12 u^\top P u + q^\top u$ subject to linear constraints $Gu \le h$ and $Au = c$. If the matrix $P$ is positive semi-definite, the QP is convex.

💬 **In plain English:** the objective is a quadratic "bowl" and every constraint is a straight-line condition. Both the SVM primal and dual are QPs.

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md#the-formula-behind-what-we-just-did).

#### Gradient
📘 **Definition.** The *gradient* of a differentiable function $g:\mathbb{R}^d\to\mathbb{R}$ is the vector of partial derivatives $\nabla g = \left(\frac{\partial g}{\partial u_1}, \dots, \frac{\partial g}{\partial u_d}\right)$. At a minimum of a smooth function with no constraints, $\nabla g = 0$.

💬 **In plain English:** the direction of steepest uphill slope. Walking the opposite way goes downhill.

**First used in:** [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-2--the-general-tool-lagrange-multipliers).

#### Sub-gradient
📘 **Definition.** For a convex function $g$, a vector $s$ is a *sub-gradient* at $u$ if $g(v) \ge g(u) + s\cdot(v-u)$ for all $v$. Where $g$ is differentiable, the only sub-gradient is the gradient; at a kink there are many.

💬 **In plain English:** a stand-in for the slope at a sharp corner (like the hinge loss at 1), so gradient descent still works there.

**First used in:** [How computers solve SVMs](08-how-computers-solve-svm.md#3--linear-svms-gradient-descent-on-the-hinge-loss).

---

## B · The classifier

#### Training set
📘 **Definition.** A finite collection of labelled examples $\lbrace(x_i, y_i)\rbrace_{i=1}^{n}$, where $x_i\in\mathbb{R}^d$ is a feature vector and $y_i$ its label. $n$ is the number of examples and $d$ the number of features.

💬 **In plain English:** the examples we learn from: dots whose correct class we already know.

#### Label
📘 **Definition.** The class of an example. In SVMs, $y_i\in\lbrace -1,+1\rbrace$ for a two-class (binary) problem.

💬 **In plain English:** the right answer for that example. SVMs use ±1 instead of 0/1 because then "correct side" is simply $y_i f(x_i) > 0$.

#### Binary classifier
📘 **Definition.** A function $h:\mathbb{R}^d \to \lbrace -1,+1\rbrace$ that assigns a label to every possible input.

💬 **In plain English:** a rule that looks at a new example and says "+1" or "−1".

#### Linear classifier
📘 **Definition.** A binary classifier of the form $h(x) = \text{sign}(w\cdot x + b)$ for some $w\in\mathbb{R}^d$, $b\in\mathbb{R}$. Its decision boundary is a hyperplane.

💬 **In plain English:** a classifier that splits space with a straight line. A linear SVM is one.

#### Weight vector (normal vector)
📘 **Definition.** The vector $w\in\mathbb{R}^d$ in the decision function $f(x) = w\cdot x + b$. It is normal (perpendicular) to the decision boundary and points towards the +1 side.

💬 **In plain English:** an arrow at right angles to the line. Its direction sets the tilt of the line; its length sets how wide the street is (longer $w$ means a narrower street).

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md).

#### Bias
📘 **Definition.** The scalar $b\in\mathbb{R}$ in $f(x) = w\cdot x + b$ (also called the *intercept* or *offset*). The boundary's distance from the origin is $|b|/\lVert w\rVert$.

💬 **In plain English:** slides the line without turning it.

#### Decision function
📘 **Definition.** The real-valued score $f(x) = w\cdot x + b$ (for a kernel SVM, $f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$). The SVM predicts $\hat y = \text{sign}(f(x))$, and $f(x)/\lVert w\rVert$ is the signed distance to the boundary.

💬 **In plain English:** a score for any point. Its sign gives the class; its size says how far from the boundary, so how confident.

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md).

#### Decision boundary
📘 **Definition.** The set of points where the decision function is zero: $\lbrace x : f(x) = 0\rbrace$. For a linear SVM it is the hyperplane $w\cdot x + b = 0$, also called the *separating hyperplane*.

💬 **In plain English:** the line down the middle of the street, where the prediction flips.

---

## C · The margin

#### Functional margin
📘 **Definition.** The *functional margin* of example $(x_i,y_i)$ with respect to $(w,b)$ is $y_i\,(w\cdot x_i + b) = y_i f(x_i)$. It is positive if and only if $x_i$ is classified correctly.

💬 **In plain English:** "how confidently correct" a point is. ≥ 1 means the point is on or beyond its own edge of the street; between 0 and 1 means inside the street; negative means on the wrong side.

**First used in:** [Example 1, step 6](03-example-1-hard-margin-2-support-vectors.md#step-6--check-every-point).

#### Geometric margin
📘 **Definition.** The *geometric margin* of $(x_i, y_i)$ is $\dfrac{y_i\,(w\cdot x_i + b)}{\lVert w\rVert}$: the signed Euclidean distance from $x_i$ to the decision boundary, positive when $x_i$ is on its correct side. Unlike the functional margin, it does not change if $(w, b)$ is multiplied by a positive constant.

💬 **In plain English:** the real, measurable distance from the point to the line, in the units of your data.

#### Margin of a classifier
📘 **Definition.** For a training set, the *margin* of the classifier $(w,b)$ is the smallest geometric margin over all training points: $\displaystyle\rho(w,b) = \min_{i}\ \frac{y_i(w\cdot x_i + b)}{\lVert w\rVert}$.

💬 **In plain English:** half the width of the street: the distance from the line to the closest point.

#### Canonical form
📘 **Definition.** Since $(w,b)$ and $(kw, kb)$ define the same hyperplane for every $k>0$, we fix the scale by requiring $\min_i\, y_i(w\cdot x_i + b) = 1$. A pair $(w,b)$ scaled this way is in *canonical form*. Then the closest points satisfy $|f(x_i)| = 1$ and the margin equals $1/\lVert w\rVert$.

💬 **In plain English:** a convention, not a law of nature. We stretch $w$ and $b$ so the closest points score exactly ±1. That's why "±1" appears everywhere.

**First used in:** [Example 1, step 4](03-example-1-hard-margin-2-support-vectors.md#step-4--fix-the-scale-using-the-1-rule).

#### Positive and negative margin hyperplanes
📘 **Definition.** For $(w,b)$ in canonical form, the *positive margin hyperplane* is $H_{+} = \lbrace x : w\cdot x+b = +1\rbrace$ and the *negative margin hyperplane* is $H_{-} = \lbrace x : w\cdot x+b = -1\rbrace$. Both are parallel to the decision boundary, one on each side.

💬 **In plain English:** the two edges of the street. Positive = the +1 side's edge, negative = the −1 side's edge.

**First used in:** [Example 1, step 4](03-example-1-hard-margin-2-support-vectors.md#step-4--fix-the-scale-using-the-1-rule).

#### Margin width
📘 **Definition.** The distance between $H_+$ and $H_-$, which equals $\dfrac{2}{\lVert w\rVert}$ (each is at distance $1/\lVert w\rVert$ from the boundary).

💬 **In plain English:** the width of the whole street. The SVM makes it as big as possible.

**First used in:** [Example 1, step 5](03-example-1-hard-margin-2-support-vectors.md#step-5--how-wide-is-the-street).

#### Maximum-margin hyperplane
📘 **Definition.** For a linearly separable training set, the separating hyperplane $(w,b)$ that maximises the margin $\rho(w,b)$. It is unique, and it is the solution of the hard-margin SVM.

💬 **In plain English:** the line with the widest street.

**First used in:** [Lesson 1](01-what-is-svm.md).

#### Support vector
📘 **Definition.** A training example $x_i$ whose Lagrange multiplier is positive, $\alpha_i > 0$, in the optimal solution of the SVM dual problem. By complementary slackness, every support vector satisfies $y_i f(x_i) \le 1$: it lies on its margin hyperplane, inside the street, or on the wrong side. The classifier $w = \sum_i \alpha_i y_i x_i$ depends **only** on the support vectors.

💬 **In plain English:** the points that touch or push into the street. They hold the street in place; every other point could be deleted without changing the answer.

**First used in:** [Lesson 1](01-what-is-svm.md), formally in [Example 2](04-example-2-three-support-vectors-and-the-dual.md).

> 📝 **Fine print.** A point can lie exactly on a margin hyperplane and still have $\alpha_i = 0$ (it touches the street but isn't needed to hold it). Strictly speaking it isn't a support vector. This only happens in "tied" situations, like [Example 4](06-example-4-kernel-trick.md).

#### Free and bounded support vectors
📘 **Definition.** In the soft-margin SVM ($0\le\alpha_i\le C$), a support vector is *free* (or *unbounded*) if $0 < \alpha_i < C$, which forces $y_i f(x_i) = 1$: it lies exactly on its margin hyperplane. It is *bounded* if $\alpha_i = C$, which allows $y_i f(x_i) \le 1$: it is on the margin, inside the street or misclassified.

💬 **In plain English:** free ones sit neatly on the edge of the street; bounded ones are the troublemakers pushing their maximum allowed force.

**First used in:** [Example 3, part E](05-example-3-soft-margin.md#part-e--proving-its-optimal-the-soft-margin-kkt-checklist).

---

## D · Hard and soft margins

#### Hard-margin SVM
📘 **Definition.** The optimisation problem $\displaystyle\min_{w,b}\ \tfrac12\lVert w\rVert^2$ subject to $y_i(w\cdot x_i + b) \ge 1$ for $i=1,\dots,n$. It has a solution if and only if the data is linearly separable, and its solution is the maximum-margin hyperplane.

💬 **In plain English:** nobody is allowed inside the street. Very strict, so a single outlier can ruin it.

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md#the-formula-behind-what-we-just-did).

#### Outlier
📘 **Definition.** An observation that lies far from the bulk of the data of its class (for example because of a measurement or labelling error), so that it is atypical of the process that generated the data.

💬 **In plain English:** a weird point that doesn't fit with the others in its class.

**First used in:** [Example 3](05-example-3-soft-margin.md).

#### Slack variable
📘 **Definition.** In the soft-margin SVM, each example has a *slack variable* $\xi_i \ge 0$ that relaxes its constraint to $y_i(w\cdot x_i + b) \ge 1 - \xi_i$. At the optimum, $\xi_i = \max\big(0,\ 1 - y_i f(x_i)\big)$. So $\xi_i = 0$: on or beyond its margin; $0 < \xi_i \le 1$: inside the street but correctly classified; $\xi_i > 1$: misclassified.

💬 **In plain English:** how much a point breaks the "stay out of the street" rule, measured in units of half the street width.

**First used in:** [Example 3, part C](05-example-3-soft-margin.md#part-c--the-fix-let-points-break-the-rule-for-a-price).

#### Soft-margin SVM
📘 **Definition.** The optimisation problem (also called the *C-SVM*) $\displaystyle\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2 + C\sum_{i=1}^{n}\xi_i$ subject to $y_i(w\cdot x_i + b) \ge 1 - \xi_i$ and $\xi_i \ge 0$. It has a solution for any dataset.

💬 **In plain English:** points may enter the street or even cross it, but every bit of violation costs a penalty.

**First used in:** [Example 3, part C](05-example-3-soft-margin.md#part-c--the-fix-let-points-break-the-rule-for-a-price).

#### Regularisation parameter C
📘 **Definition.** The constant $C > 0$ in the soft-margin objective that weighs the total slack $\sum_i \xi_i$ against the margin term $\tfrac12\lVert w\rVert^2$. In the dual it appears as the upper bound $\alpha_i \le C$. As $C\to\infty$ the soft margin tends to the hard margin.

💬 **In plain English:** the price of a violation. Large C: violations are expensive, so you get a narrow street that tries to classify everything. Small C: violations are cheap, so you get a wide street that tolerates mistakes.

**First used in:** [Example 3](05-example-3-soft-margin.md).

#### Loss function
📘 **Definition.** A function $\ell(y, f(x)) \ge 0$ giving the cost of producing score $f(x)$ when the true label is $y$. Training minimises the (regularised) sum of losses over the training set.

💬 **In plain English:** a penalty for each prediction: zero when it's good, bigger when it's worse.

#### 0-1 loss
📘 **Definition.** $\ell_{0\text{-}1}(y, f(x)) = 1$ if $y f(x) \le 0$ (a mistake) and $0$ otherwise.

💬 **In plain English:** simply counts mistakes. It's what we really care about, but it's flat almost everywhere and jumps at 0, so it can't be minimised with calculus.

#### Hinge loss
📘 **Definition.** $\ell_{\text{hinge}}(y, f(x)) = \max\big(0,\ 1 - y\,f(x)\big)$. It is convex, it is always $\ge$ the 0-1 loss, and at the optimum of the soft-margin SVM it equals the slack $\xi_i$. The soft-margin SVM is equivalent to $\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \ell_{\text{hinge}}(y_i, f(x_i))$.

💬 **In plain English:** zero for points safely past their margin line, then growing in a straight line the further a point intrudes. A smooth-enough stand-in for counting mistakes.

**First used in:** [Example 3](05-example-3-soft-margin.md#the-hinge-loss).

#### Regularisation
📘 **Definition.** Adding a penalty on model complexity to the training objective: minimise (data loss) + λ·(complexity). In the SVM, the complexity term is $\tfrac12\lVert w\rVert^2$ and C plays the role of $1/\lambda$.

💬 **In plain English:** a "keep it simple" term. In SVMs, "simple" means "wide street", which tends to generalise better to new data.

---

## E · Optimisation and duality

#### Primal problem
📘 **Definition.** The original constrained optimisation problem, stated in the original variables. For the SVM, that means the hard- or soft-margin problem in $(w, b)$ or $(w, b, \xi)$.

💬 **In plain English:** the question as first asked: find the widest street.

**First used in:** [Example 1](03-example-1-hard-margin-2-support-vectors.md#the-formula-behind-what-we-just-did).

#### Feasible point
📘 **Definition.** A choice of the variables that satisfies every constraint of the problem. The set of all such points is the *feasible set*. A problem is *infeasible* if this set is empty.

💬 **In plain English:** an answer that follows all the rules, even if it isn't the best one. The hard-margin problem is infeasible when the data can't be separated.

#### Lagrange multiplier
📘 **Definition.** For a problem $\min_u g_0(u)$ subject to constraints $c_i(u) \ge 0$, a *Lagrange multiplier* is a number $\alpha_i \ge 0$ attached to constraint $i$. In the SVM there is one per training example, attached to $y_i(w\cdot x_i + b) - 1 \ge 0$.

💬 **In plain English:** how hard point $i$ "pushes" on the street. Zero means the point doesn't matter; positive means it's a support vector.

**First used in:** [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-2--the-general-tool-lagrange-multipliers).

#### Lagrangian
📘 **Definition.** The function combining objective and constraints: $L(u, \alpha) = g_0(u) - \sum_i \alpha_i\, c_i(u)$. For the hard-margin SVM: $L(w,b,\alpha) = \tfrac12\lVert w\rVert^2 - \sum_i \alpha_i\big[y_i(w\cdot x_i+b) - 1\big]$.

💬 **In plain English:** one formula that holds both "make the street wide" and "respect every point", with the α's setting how much each constraint counts.

**First used in:** [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-2--the-general-tool-lagrange-multipliers).

#### Lagrange dual function
📘 **Definition.** $q(\alpha) = \min_{u} L(u, \alpha)$: for fixed multipliers, the lowest value of the Lagrangian over the primal variables. For every $\alpha \ge 0$, $q(\alpha)$ is a lower bound on the optimal primal value.

💬 **In plain English:** for any choice of "forces", a guaranteed floor under the best possible answer.

#### Dual problem
📘 **Definition.** The problem of finding the best lower bound: $\max_{\alpha\ge0} q(\alpha)$. For the soft-margin SVM it becomes $\displaystyle\max_\alpha \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j y_iy_j\,(x_i\cdot x_j)$ subject to $0\le\alpha_i\le C$ and $\sum_i\alpha_iy_i = 0$. (For the hard margin, drop the upper bound $C$.)

💬 **In plain English:** an equivalent problem whose unknowns are the α's (one per point) and in which the data only appears through dot products. Solvers solve this, and it's what makes kernels possible.

**First used in:** [Example 2, step 6](04-example-2-three-support-vectors-and-the-dual.md#step-6--the-dual-problem).

#### Weak and strong duality
📘 **Definition.** *Weak duality*: the optimal dual value is always ≤ the optimal primal value (for a minimisation problem). The difference is the *duality gap*. *Strong duality*: the gap is zero, so the two optimal values are equal. Strong duality holds for convex problems with affine constraints that have a feasible point (this is guaranteed by *Slater's condition*), so it holds for the SVM.

💬 **In plain English:** the floor from the dual always sits below the true answer; for SVMs it touches it exactly, so solving the dual is as good as solving the primal.

**First used in:** [Example 2, step 6](04-example-2-three-support-vectors-and-the-dual.md#verify-strong-duality-by-hand).

#### KKT conditions
📘 **Definition.** The *Karush–Kuhn–Tucker conditions* for $\min g_0(u)$ subject to $c_i(u)\ge 0$ are: **stationarity**, **primal feasibility**, **dual feasibility** and **complementary slackness** (defined below). For a convex problem where strong duality holds (such as the SVM), a point $(u^{\star}, \alpha^{\star})$ satisfies all four **if and only if** $u^{\star}$ is optimal for the primal and $\alpha^{\star}$ for the dual.

💬 **In plain English:** a four-item checklist. Pass all four and you've *proved* you have the best answer.

**First used in:** [Example 2, step 5](04-example-2-three-support-vectors-and-the-dual.md#step-5--the-kkt-checklist).

#### Stationarity
📘 **Definition.** The gradient of the Lagrangian with respect to the primal variables is zero. For the SVM: $w = \sum_i \alpha_i y_i x_i$ and $\sum_i \alpha_i y_i = 0$ (and in the soft margin, $C - \alpha_i - \mu_i = 0$).

💬 **In plain English:** you can't improve by nudging $w$ or $b$; the forces from the points balance exactly.

#### Primal and dual feasibility
📘 **Definition.** *Primal feasibility*: every original constraint holds, $y_i f(x_i) \ge 1 - \xi_i$ and $\xi_i\ge0$. *Dual feasibility*: every multiplier has the right sign (and bound), $0 \le \alpha_i\ (\le C)$.

💬 **In plain English:** the answer follows the rules, and no point "pulls" (negative force).

#### Complementary slackness
📘 **Definition.** For each constraint, the product of its multiplier and its slack in the constraint is zero: $\alpha_i\big[y_i f(x_i) - 1 + \xi_i\big] = 0$ (and $\mu_i\xi_i = 0$ in the soft margin). So either the constraint is *active* (holds with equality) or its multiplier is zero.

💬 **In plain English:** a point either touches the street (and may push on it), or it's away from the street and exerts no force at all.

**First used in:** [Example 2, step 2](04-example-2-three-support-vectors-and-the-dual.md#step-2--the-general-tool-lagrange-multipliers).

#### Box constraint
📘 **Definition.** The constraint $0 \le \alpha_i \le C$ on each dual variable of the soft-margin SVM (named because the feasible α's form a box).

💬 **In plain English:** no point is allowed to push harder than C. That's the only thing a solver sees that differs between hard and soft margins.

**First used in:** [Example 3, part F](05-example-3-soft-margin.md#part-f--the-soft-margin-dual).

---

## F · Kernels

#### Feature map and feature space
📘 **Definition.** A *feature map* is a function $\varphi: \mathbb{R}^d \to \mathcal{F}$ into a space $\mathcal{F}$ that has a dot product (the *feature space*), possibly of much higher, even infinite, dimension.

💬 **In plain English:** a recipe that gives every point extra coordinates (like adding $x^2$), so that data which is tangled in the original space becomes separable by a flat boundary.

**First used in:** [Example 4, part B](06-example-4-kernel-trick.md#part-b--lift-the-data).

#### Kernel
📘 **Definition.** A function $K: \mathbb{R}^d\times\mathbb{R}^d \to \mathbb{R}$ such that $K(x, z) = \varphi(x)\cdot\varphi(z)$ for some feature map $\varphi$.

💬 **In plain English:** a shortcut that gives the dot product *after* lifting, computed directly from the original points, without ever building $\varphi(x)$. It can be read as a measure of similarity.

**First used in:** [Example 4, part D](06-example-4-kernel-trick.md#part-d--the-kernel-trick-skip-the-lifting).

#### Gram matrix (kernel matrix)
📘 **Definition.** For points $x_1,\dots,x_n$ and kernel $K$, the $n\times n$ matrix with entries $K_{ij} = K(x_i, x_j)$. For the linear kernel, $K_{ij} = x_i\cdot x_j$.

💬 **In plain English:** a table of how similar every pair of training points is. The dual problem only needs this table.

**First used in:** [Example 2, step 6](04-example-2-three-support-vectors-and-the-dual.md#verify-strong-duality-by-hand).

#### Positive semi-definite matrix
📘 **Definition.** A symmetric matrix $M$ is *positive semi-definite* (PSD) if $v^\top M v \ge 0$ for every vector $v$. Equivalently, all its eigenvalues are ≥ 0.

💬 **In plain English:** the matrix version of "non-negative". It guarantees the dual objective is a bowl (concave when maximising), so it has one best answer.

#### Valid (Mercer) kernel
📘 **Definition.** A symmetric function $K$ is a *valid kernel* if for every finite set of points its Gram matrix is positive semi-definite (*Mercer's condition*). Exactly these functions can be written as $K(x,z) = \varphi(x)\cdot\varphi(z)$ for some feature map.

💬 **In plain English:** the test for whether a "similarity" function really corresponds to a dot product in some lifted space, and so can be used in an SVM.

**First used in:** [Example 4, part E](06-example-4-kernel-trick.md#part-e--popular-kernels).

#### Kernel trick
📘 **Definition.** In any algorithm that uses the data only through dot products $x_i\cdot x_j$, replacing each dot product by $K(x_i,x_j)$. The algorithm then runs implicitly in the feature space of $K$.

💬 **In plain English:** get a curved boundary in the original space by solving a straight-line problem in a lifted space, without ever computing the lifted points.

**First used in:** [Example 4, part D](06-example-4-kernel-trick.md#part-d--the-kernel-trick-skip-the-lifting).

#### Linear kernel
📘 **Definition.** $K(x,z) = x\cdot z$, i.e. $\varphi(x) = x$.

💬 **In plain English:** no lifting at all: an ordinary linear SVM.

#### Polynomial kernel
📘 **Definition.** $K(x,z) = (\gamma\, x\cdot z + r)^p$ with degree $p\in\lbrace1,2,\dots\rbrace$, $\gamma>0$, $r\ge0$. Its feature space contains all products of up to $p$ original features.

💬 **In plain English:** lets the SVM use interactions between features, such as $x_1x_2$ or $x_1^2$.

#### RBF (Gaussian) kernel
📘 **Definition.** $K(x,z) = \exp\left(-\gamma\lVert x-z\rVert^2\right)$ with $\gamma > 0$. *RBF* stands for *radial basis function*. Its feature space is infinite-dimensional.

💬 **In plain English:** a similarity score: 1 for identical points, falling towards 0 as points move apart. The default choice for non-linear problems.

**First used in:** [Example 4, part E](06-example-4-kernel-trick.md#part-e--popular-kernels).

#### Gamma (γ)
📘 **Definition.** The positive parameter of the RBF (and polynomial) kernel. In the RBF kernel, $1/\sqrt{\gamma}$ is a length scale: points farther apart than a few multiples of it are considered unrelated.

💬 **In plain English:** the reach of each training point. Large γ: tiny reach, so a wiggly boundary that may overfit. Small γ: long reach, so a smooth boundary that may underfit.

**First used in:** [Example 4, part E](06-example-4-kernel-trick.md#the-rbf-kernels-γ).

---

## G · Solvers

#### Sequential Minimal Optimisation (SMO)
📘 **Definition.** An algorithm for the SVM dual that repeatedly selects two multipliers $(\alpha_i, \alpha_j)$, solves the dual exactly in those two variables with all others fixed (a closed-form update followed by clipping to the box), and stops when the KKT conditions hold within a tolerance. Two at a time is the minimum, because of the equality constraint $\sum_i\alpha_iy_i = 0$.

💬 **In plain English:** instead of solving one huge problem, solve thousands of tiny 2-variable problems, each with a formula.

**First used in:** [How computers solve SVMs](08-how-computers-solve-svm.md#2--smo-change-two-αs-at-a-time).

#### Working set
📘 **Definition.** The subset of dual variables a decomposition method (like SMO) optimises at one iteration while keeping the others fixed. In SMO it has size two.

💬 **In plain English:** the α's being worked on right now.

#### KKT violation
📘 **Definition.** A training example whose current $(\alpha_i, y_if(x_i))$ breaks the KKT table: for instance $\alpha_i = 0$ but $y_if(x_i) < 1$, or $\alpha_i = C$ but $y_if(x_i) > 1$, or $0<\alpha_i<C$ but $y_if(x_i) \ne 1$, by more than a tolerance.

💬 **In plain English:** a point whose force doesn't match where it sits. Solvers fix the worst offenders first.

#### Gradient descent and stochastic gradient descent
📘 **Definition.** *Gradient descent* minimises $J(u)$ by repeating $u \leftarrow u - s\,\nabla J(u)$ with a step size (*learning rate*) $s > 0$. *Stochastic* gradient descent (SGD) replaces $\nabla J$ by an estimate computed from one example or a small random batch. With a sub-gradient in place of the gradient, both work for the hinge loss.

💬 **In plain English:** take small steps downhill. SGD looks at a few points per step, so it handles huge datasets.

**First used in:** [How computers solve SVMs](08-how-computers-solve-svm.md#3--linear-svms-gradient-descent-on-the-hinge-loss).

#### Coordinate descent
📘 **Definition.** An optimisation method that, at each step, minimises the objective exactly (or approximately) with respect to a single variable while keeping all others fixed, cycling through the variables.

💬 **In plain English:** improve one α at a time. LIBLINEAR uses it on the dual of the linear SVM.

---

## H · Training and evaluating in practice

#### Hyperparameter
📘 **Definition.** A setting chosen *before* training that is not learned by the optimisation itself. For SVMs: C, the kernel and its parameters (γ, degree, r).

💬 **In plain English:** a knob you set; the solver then finds $w$, $b$, α for that setting.

#### Training, validation and test sets
📘 **Definition.** A *training set* is used to fit the model; a *validation set* (or cross-validation) to choose hyperparameters; and a *test set*, kept untouched until the end, to estimate performance on new data.

💬 **In plain English:** study material, practice exams and the real exam. Peeking at the real exam while studying makes your score meaningless.

**First used in:** [Notebook 02](notebooks/02_svm_easy_dataset.ipynb), [Notebook 03](notebooks/03_svm_real_world_breast_cancer.ipynb).

#### Overfitting and underfitting
📘 **Definition.** *Overfitting*: the model fits the training data (including its noise) much better than it fits new data, so training performance is high but test performance is low. *Underfitting*: the model is too simple to capture the real pattern, so both are low.

💬 **In plain English:** memorising the answers vs. not studying enough. In SVMs, very large C or γ tends to overfit; very small C or γ tends to underfit.

#### k-fold cross-validation
📘 **Definition.** Split the training data into $k$ equal parts (*folds*). For each fold, train on the other $k-1$ folds and evaluate on that fold. The average of the $k$ scores estimates performance on new data. *Stratified* CV keeps the class proportions the same in every fold.

💬 **In plain English:** give the model $k$ different practice exams and average the results, so one lucky or unlucky split doesn't fool you.

#### Grid search
📘 **Definition.** Evaluating every combination of hyperparameter values from a predefined grid (e.g. $C\in\lbrace0.1,1,10\rbrace \times \gamma\in\lbrace0.01,0.1\rbrace$) by cross-validation and keeping the best.

💬 **In plain English:** try every knob setting on a list and keep the winner.

#### Standardisation (feature scaling)
📘 **Definition.** Transforming each feature $j$ to $z_j = (x_j - \mu_j)/\sigma_j$, where $\mu_j$ and $\sigma_j$ are the feature's mean and standard deviation **on the training set**. Afterwards each feature has mean 0 and standard deviation 1.

💬 **In plain English:** put all features on the same scale, so a feature measured in thousands doesn't drown out one measured in decimals. Essential for SVMs, because margins and kernels are based on distances.

#### Class weights

📘 **Definition.** Per-class multipliers $c_k > 0$ on the penalty: the soft-margin objective becomes $\tfrac12\lVert w\rVert^2 + C\sum_i c_{y_i}\xi_i$, so the box constraint becomes $0\le\alpha_i\le C\,c_{y_i}$. The "balanced" choice is $c_k = n/(2\,n_k)$, where $n_k$ is the number of examples in class $k$.

💬 **In plain English:** make mistakes on one class (usually the rare or important one) cost more.

#### Data leakage
📘 **Definition.** Any use of information from the validation or test data while training or tuning the model, for example fitting the scaler on all data before splitting. It makes performance estimates over-optimistic.

💬 **In plain English:** accidentally letting the model peek at the exam. Fitting the scaler inside a `Pipeline` prevents it.

#### Confusion matrix
📘 **Definition.** For a binary classifier with a designated *positive* class, the 2×2 table of counts: true positives (TP, positive predicted positive), false positives (FP, negative predicted positive), true negatives (TN) and false negatives (FN).

💬 **In plain English:** a scoreboard of which kinds of mistakes the model makes.

#### Accuracy, precision, recall, specificity
📘 **Definition.**
- $\text{accuracy} = \dfrac{TP+TN}{TP+TN+FP+FN}$
- $\text{precision} = \dfrac{TP}{TP+FP}$
- $\text{recall} = \text{sensitivity} = \dfrac{TP}{TP+FN}$
- $\text{specificity} = \dfrac{TN}{TN+FP}$
- $F_1 = \dfrac{2\cdot\text{precision}\cdot\text{recall}}{\text{precision}+\text{recall}}$

💬 **In plain English:** accuracy is the share of all answers that are right. Precision: when it says "positive", how often is it right? Recall: of all real positives, how many did it find? Specificity: of all real negatives, how many did it correctly clear?

#### ROC curve and AUC
📘 **Definition.** The *ROC curve* plots the true-positive rate (recall) against the false-positive rate ($1-$specificity) as the decision threshold on $f(x)$ varies. *AUC* is the area under this curve. It equals the probability that a randomly chosen positive example gets a higher score than a randomly chosen negative one.

💬 **In plain English:** how well the scores rank positives above negatives, across every possible threshold. 1.0 is perfect; 0.5 is coin-flipping.

#### One-vs-one and one-vs-rest
📘 **Definition.** Ways to build a $K$-class classifier from binary classifiers. *One-vs-one* (OvO) trains $K(K-1)/2$ classifiers, one for each pair of classes, and predicts by majority vote. *One-vs-rest* (OvR) trains $K$ classifiers, each separating one class from all the others, and predicts the class with the highest score.

💬 **In plain English:** a round-robin tournament between classes (OvO) vs. each class against everyone else (OvR).

#### Platt scaling
📘 **Definition.** Turning SVM scores into probabilities by fitting a logistic function $P(y=+1\mid x) = \dfrac{1}{1+\exp(A\,f(x)+B)}$, with $A, B$ fitted on held-out data.

💬 **In plain English:** a calibration step that converts "distance from the line" into "probability of being +1".

---

## The whole algorithm in one line

```math
\min_{w,\,b,\,\xi}\ \ \underbrace{\tfrac12\lVert w\rVert^2}_{\text{wide street}} \;+\; C\underbrace{\sum_{i=1}^{n}\xi_i}_{\text{total violation}}
\qquad\text{subject to}\qquad y_i\,(w\cdot x_i + b)\ \ge\ 1-\xi_i,\quad \xi_i \ge 0
```

By the end of this folder you will understand every symbol in that line, and you will have solved it by hand.

---

[⬅ What is SVM](01-what-is-svm.md) · [SVM home](README.md) · [Next: Example 1 ➡](03-example-1-hard-margin-2-support-vectors.md)
