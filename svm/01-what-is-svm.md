# 1 · What is a Support Vector Machine?

> **Goal of this page:** build the intuition. No heavy math yet, just pictures and one big idea.

[⬅ SVM home](README.md) · [Next: Vocabulary ➡](02-vocabulary.md)

---

## The problem: draw a line between two groups

Imagine a doctor measures two numbers for each patient, say *tumour size* ($x_1$) and *cell irregularity* ($x_2$). Each patient is either **benign** (−1) or **malignant** (+1). We plot every patient as a dot and want a rule that can label a **new** patient.

The simplest rule is a straight line: one side means +1, the other side means −1.

But look at the left picture: **lots of lines** separate the training data perfectly. Which one should we trust on new patients?

![Many lines vs the SVM line](images/01_many_lines.png)

## The SVM idea: make the street as wide as possible

Picture the line as the **middle of a street**. The street extends equally to both sides until it **touches the first data point** on each side.

- A line that passes very close to some points has a **narrow street**. A tiny bit of noise in a new patient's measurements could push them onto the wrong side.
- A line with a **wide street** leaves a safety buffer on both sides, so it is more likely to be right on new data.

> **SVM in one sentence:** *Of all the lines that separate the classes, choose the one whose street (margin) is the widest.*

This animation tries every possible tilt of the line and, for each tilt, builds the widest street it can. The SVM is the tilt where the street is widest:

![Searching for the widest street](images/01_widest_street.gif)

## Why the name "support vectors"?

Look at the circled points in the right-hand picture above. Only **those few points** touch the edges of the street. They hold the street in place, the way pillars *support* a roof.

- Move a support vector and the street moves.
- Move (or delete) any other point, as long as it stays outside the street, and **nothing changes**.

So the final model depends **only on the support vectors**. That is unusual and useful: an SVM trained on 10 000 points might be described by just 30 of them.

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
