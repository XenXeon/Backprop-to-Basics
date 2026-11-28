# Recipe for a new topic folder

Use [`svm/`](svm/README.md) as the reference implementation. Every topic should feel the same to a learner.

## Principles

1. **Motivate every new idea with an example that needs it.** Show the simple method, let it fail on a slightly harder example, then introduce the fix. (SVM: closest-pair geometry → fails → Lagrange/dual → outliers → soft margin → curved data → kernels.)
2. **Hand-solvable numbers.** Design example data so the answers are clean fractions. Check them with a library *before* writing the lesson.
3. **Picture before formula.** Every lesson opens with a figure or animation.
4. **Every number is reproducible.** Every hand calculation appears again in notebook 01 and matches.
5. **Every term gets a formal definition *and* a plain-English explanation.** The vocabulary page has both for every term. Each lesson also repeats the formal definition in a `> 📘 **Definition: …**` box at the point where the term is first used, so nobody has to guess what a word means. This includes general terms the topic relies on (dot product, convexity, cross-validation, precision…), not just the algorithm's own words.
6. **Notebooks define their terms too.** Each notebook starts with a "📘 Definitions used in this notebook" table (`defs([...])` in `build_notebooks.py`) and adds a `📘` box for any term first used there.

## Lesson checklist

| File | Must contain |
|---|---|
| `README.md` | learning-path table, notebook table with Colab badges, "how the examples build" diagram, prerequisites, further reading |
| `01-intuition.md` | the problem, the one-sentence idea, an animation, takeaways |
| `02-vocabulary.md` | index table, then one `####` entry per term: 📘 formal definition (with formula) · 💬 in plain English · first used in |
| `03…` worked examples | data table → figure → numbered steps (each new term in a 📘 definition box) → verification table → "the formula behind it" → "why this won't always work" → Colab link |
| math cheat-sheet | every formula, each linking back to its example |
| how computers do it | real algorithms, complexity table, practitioner's checklist, which library class to use |
| exercises | 6–10 problems, ⭐ difficulty, solutions in `<details>` |

Every lesson page has **⬅ previous · home · next ➡** links at the top and bottom.

## Notebooks

| Notebook | Purpose |
|---|---|
| `01_<topic>_from_scratch.ipynb` | reproduce every hand example, implement the algorithm in NumPy, compare with the library |
| `02_<topic>_easy_dataset.ipynb` | small classic dataset, lots of plots, `ipywidgets` sliders (tag those cells `interactive`) |
| `03_<topic>_real_world_*.ipynb` | an end-to-end project: EDA, split, pipeline, tuning, honest evaluation, interpretation |

- Only use datasets that ship with scikit-learn/torchvision, or download from a stable URL inside the notebook, so Colab needs no setup.
- Generate notebooks from `scripts/build_notebooks.py` and commit them **executed**, so GitHub shows the outputs.

## Figures

- All figures come from `scripts/make_figures.py`, using the exact numbers from the lessons.
- White background (readable in GitHub dark mode), class colours `#E4572E` (+) and `#2E86AB` (−).
- Animations as GIFs, ideally under 2 MB each (`dpi≈75`, `fps≈10`).

## Math on GitHub

- Display math: fenced ```` ```math ```` blocks (most robust).
- Inline math: `$...$`. Use `\lVert w \rVert` instead of `\|w\|`, and `\lbrace \rbrace` instead of `\{ \}`.
- GitHub blocks some macros (e.g. `\phantom`, `\operatorname`) and shows a red error box instead. After pushing, scroll through each page to check.

## Colab links

Write links as `https://colab.research.google.com/github/XenXeon/Backprop-to-Basics/blob/main/<path>`, then run `python tools/set_github_repo.py <user>/<repo>` once to fill in the real repository everywhere.
