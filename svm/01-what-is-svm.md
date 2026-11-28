# 1 · What is a Support Vector Machine?

> **Goal of this page:** build the intuition. No heavy math yet, just pictures and one big idea.

[⬅ SVM home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)

---

## The problem: draw a line between two groups

Imagine a doctor measures two numbers for each patient, say *tumour size* ($x_1$) and *cell irregularity* ($x_2$). Each patient is either **benign** (−1) or **malignant** (+1). We plot every patient as a dot and want a rule that can label a **new** patient.

The simplest rule is a straight line: one side means +1, the other side means −1.

> 📘 **Definition: Binary classifier.** A function $h$ that assigns every possible input $x\in\mathbb{R}^d$ a label $h(x)\in\lbrace -1, +1\rbrace$. It is learned from a **training set** $\lbrace (x_i, y_i)\rbrace_{i=1}^n$ of examples whose labels are known.
>
> 📘 **Definition: Hyperplane.** For a non-zero vector $w\in\mathbb{R}^d$ and a number $b$, the set $\lbrace x : w\cdot x + b = 0\rbrace$. In 2-D it's a line, in 3-D a plane.
>
> 📘 **Definition: Linear classifier.** A binary classifier of the form $h(x) = \text{sign}(w\cdot x + b)$. It predicts +1 on one side of the hyperplane $w\cdot x+b=0$ and −1 on the other.
>
> 📘 **Definition: Linearly separable.** A training set is linearly separable if some $(w, b)$ classifies every training example correctly: $y_i(w\cdot x_i + b) > 0$ for all $i$.
>
> ([All definitions](02-vocabulary.md#a--math-background))

But look at the left picture: **lots of lines** separate the training data perfectly. Which one should we trust on new patients?

![Many lines vs the SVM line](images/01_many_lines.png)

## The SVM idea: make the street as wide as possible

Picture the line as the **middle of a street**. The street extends equally to both sides until it **touches the first data point** on each side.

- A line that passes very close to some points has a **narrow street**. A tiny bit of noise in a new patient's measurements could push them onto the wrong side.
- A line with a **wide street** leaves a safety buffer on both sides, so it is more likely to be right on new data.

> **SVM in one sentence:** *Of all the lines that separate the classes, choose the one whose street (margin) is the widest.*

Now the same idea stated precisely:

> 📘 **Definition: Margin of a classifier.** For a separating hyperplane $(w, b)$, the margin is the distance from the hyperplane to the **closest** training point: $\displaystyle\rho(w,b) = \min_i \frac{y_i\,(w\cdot x_i + b)}{\lVert w\rVert}$. The street is $2\rho$ wide.
>
> 📘 **Definition: Maximum-margin hyperplane.** For linearly separable data, the separating hyperplane with the largest margin $\rho(w, b)$. It is unique.
>
> 📘 **Definition: Support Vector Machine (SVM).** A linear classifier $h(x)=\text{sign}(w\cdot x+b)$ whose $(w, b)$ is chosen by maximising the margin. The soft-margin version ([Example 3](05-example-3-soft-margin.md)) also allows a penalised amount of violations, and the kernel version ([Example 4](06-example-4-kernel-trick.md)) maximises the margin in a transformed feature space.

This animation tries every possible tilt of the line and, for each tilt, builds the widest street it can. The SVM is the tilt where the street is widest:

![Searching for the widest street](images/01_widest_street.gif)

## Why the name "support vectors"?

Look at the circled points in the left-hand side picture above. Only **those few points** touch the edges of the street. They hold the street in place, the way pillars *support* a roof.

- Move a support vector and the street moves.
- Move (or delete) any other point, as long as it stays outside the street, and **nothing changes**.

So the final model depends **only on the support vectors**. That is unusual and useful: an SVM trained on 10 000 points might be described by just 30 of them.

> 📘 **Definition: Support vector** *(first version)*. For a hard-margin SVM, a training point that lies exactly on an edge of the street, i.e. at distance $\rho$ from the boundary, **and** is needed to hold the boundary in place. The fully precise definition, "a training point with Lagrange multiplier $\alpha_i > 0$", arrives in [Example 2](04-example-2-three-support-vectors-and-the-dual.md#step-2--the-general-tool-lagrange-multipliers). ([Vocabulary](02-vocabulary.md#support-vector))

## What SVMs can do (preview of the whole course)

| Situation | What SVM uses | Where we learn it |
|---|---|---|
| Classes perfectly separable by a line | **Hard-margin** SVM | [Example 1](03-example-1-hard-margin-2-support-vectors.md), [Example 2](04-example-2-three-support-vectors-and-the-dual.md) |
| Some noisy / overlapping points | **Soft-margin** SVM (slack variables, C, hinge loss) | [Example 3](05-example-3-soft-margin.md) |
| Boundary needs to be curved | **Kernel trick** | [Example 4](06-example-4-kernel-trick.md) |
| Thousands of points | Solvers such as **SMO** and **gradient descent** | [How computers solve SVMs](08-how-computers-solve-svm.md) |

## Key takeaways

- An SVM is a **classifier**: it predicts a label (+1 or −1) for a new point.
- It draws the separating line (in 3-D a *plane*, in more dimensions a *hyperplane*) that leaves the **widest margin**.
- The model is defined by a few critical points called **support vectors**.

---

[⬅ SVM home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)
