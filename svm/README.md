# Support Vector Machines (SVM): from zero to real-world

> Learn SVMs the way you'd learn them from a patient tutor: **pictures first, then small examples solved by hand, then the formulas, then code on real data.** Every new idea is introduced because the previous example *needed* it.

![Searching for the widest street](images/01_widest_street.gif)

## 🗺️ Learning path

Work through these in order. Each page ends with a link to the next one.

| # | Lesson | What you'll learn | New ideas |
|:-:|---|---|---|
| 1 | [What is an SVM?](01-what-is-svm.md) | The "widest street" intuition | classifier, margin, support vectors |
| 2 | [Vocabulary](02-vocabulary.md) | The formal definition of every term, each with a plain-English explanation (a reference page) | hyperplane, ±1 margins, slack, C, α, kernel… |
| 3 | [Example 1: hard margin, 2 support vectors](03-example-1-hard-margin-2-support-vectors.md) | Solve an SVM with geometry, by hand | margin width $2/\lVert w\rVert$, primal problem |
| 4 | [Example 2: 3 support vectors and the dual](04-example-2-three-support-vectors-and-the-dual.md) | Why the shortcut fails; the method that always works | Lagrange multipliers, **KKT**, **dual problem** |
| 5 | [Example 3: soft margin](05-example-3-soft-margin.md) | Handling noisy, overlapping data | **slack ξ**, **C**, **hinge loss**, $0\le\alpha\le C$ |
| 6 | [Example 4: the kernel trick](06-example-4-kernel-trick.md) | Curved boundaries with a "straight-line" algorithm | feature map, **kernel**, RBF, γ |
| 7 | [Math cheat-sheet](07-math-cheatsheet.md) | All formulas on one page | |
| 8 | [How computers solve SVMs](08-how-computers-solve-svm.md) | QP solvers, **SMO**, gradient descent, practical tips | LIBSVM, LIBLINEAR, scaling, grid search |
| 9 | [Exercises](09-exercises.md) | 8 problems with full solutions | |

## 💻 Notebooks (run them in your browser, nothing to install)

| Notebook | What it does | Run |
|---|---|---|
| [01 · SVM from scratch](notebooks/01_svm_from_scratch.ipynb) | Re-computes **every hand example** in Python and builds three solvers yourself: dual QP, **SMO**, hinge-loss gradient descent. Includes a C slider. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/01_svm_from_scratch.ipynb) |
| [02 · Easy dataset: Iris 🌸](notebooks/02_svm_easy_dataset.ipynb) | Separable vs overlapping classes, choosing C, why scaling matters, 3-class SVM, kernels on moons and circles with γ/C sliders | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/02_svm_easy_dataset.ipynb) |
| [03 · Real world: breast-cancer diagnosis 🩺](notebooks/03_svm_real_world_breast_cancer.ipynb) | A complete project: EDA, pipeline, linear vs RBF, grid search, confusion matrix, ROC, using the margin as confidence, trading off missed cancers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/03_svm_real_world_breast_cancer.ipynb) |
| [04 · Bonus real world: handwritten digits ✍️](notebooks/04_svm_real_world_handwritten_digits.ipynb) | 10-class image classification from raw pixels; looking at mistakes and at support vectors | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/svm/notebooks/04_svm_real_world_handwritten_digits.ipynb) |

The notebooks are saved **with their outputs**, so you can also just read them here on GitHub.

## 🧩 How the examples build on each other

```mermaid
flowchart TD
  E1["Example 1<br/>2 support vectors<br/><i>geometry is enough</i>"] -->|"the shortcut misclassifies a point"| E2["Example 2<br/>3 support vectors<br/><i>Lagrange, KKT, dual</i>"]
  E2 -->|"noisy data: no perfect line exists"| E3["Example 3<br/>soft margin<br/><i>slack, C, hinge loss</i>"]
  E3 -->|"no straight line works at all"| E4["Example 4<br/>kernel trick<br/><i>lift to a higher dimension</i>"]
  E4 -->|"thousands of points"| S["How computers solve it<br/><i>SMO, gradient descent</i>"]
  S --> R["Real datasets<br/><i>notebooks 02-04</i>"]
```

## 📦 What's in this folder

```
svm/
├── 01-what-is-svm.md … 09-exercises.md   ← lessons (read in order)
├── notebooks/                            ← Colab notebooks (saved with outputs)
├── images/                               ← all figures and GIF animations
└── scripts/
    ├── make_figures.py                   ← regenerates every image from the lesson numbers
    └── build_notebooks.py                ← regenerates (and optionally executes) the notebooks
```

## ✅ Prerequisites

- High-school algebra: solving 2–3 linear equations, dot products, the distance formula.
- That's it for lessons 1–6. Derivatives appear in lesson 4 but every step is shown.
- For the notebooks: basic Python. No installation is needed if you use Colab.

## 📚 Going further

- C. Cortes & V. Vapnik, *Support-Vector Networks*, Machine Learning 20 (1995). The original soft-margin paper.
- J. Platt, *Sequential Minimal Optimization* (1998). The SMO algorithm.
- C.-C. Chang & C.-J. Lin, *LIBSVM: A Library for Support Vector Machines* (2011). What scikit-learn's `SVC` runs.
- A. Ng, *CS229 Lecture Notes: Support Vector Machines*. A classic, slightly more mathematical treatment.
- [scikit-learn SVM user guide](https://scikit-learn.org/stable/modules/svm.html)

---

[⬅ Back to all topics](../README.md)
