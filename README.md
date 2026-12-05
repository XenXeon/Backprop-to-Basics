# Backprop to Basics 🔙🧠

### Machine learning, taken apart and put back together. By hand.

No black boxes, no "just trust the library". A beginner-friendly, self-contained course on the core algorithms of machine learning and AI. **One folder per algorithm or concept.** Every folder follows the same path:

> 💡 **Intuition** (pictures and animations) → 📖 **Vocabulary** → ✏️ **small examples solved by hand** → 🧮 **the formulas** → 🖥️ **how a computer really does it** → 🧪 **Colab notebooks on easy and real-world data**

Each new idea is introduced only when an example *needs* it. You'll see the simple method fail first, and then learn the fix.

## 📚 Topics

| Topic | Folder | Status |
|---|---|:-:|
| **Support Vector Machines** (hard and soft margin, dual, kernels, SMO) | [`svm/`](svm/README.md) | ✅ complete |
| **Large Language Models and Transformers** (tokens, embeddings, attention, every layer of a transformer, where memory lives, training with RLHF, how ChatGPT generates and reasons, a history from GPT-1 to today's frontier models) | [`llm/`](llm/README.md) | ✅ complete |
| **Agentic AI (LLMs continued)** (tool calling, the agent loop, context windows and memory, how models read images and PDFs, making files and media, skills, MCP, sub-agents, safety) | [`agents/`](agents/README.md) | ✅ complete |
| Linear Regression | `linear-regression/` | 🔜 planned |
| Logistic Regression | `logistic-regression/` | 🔜 planned |
| k-Nearest Neighbours | `knn/` | 🔜 planned |
| Naive Bayes | `naive-bayes/` | 🔜 planned |
| Decision Trees | `decision-trees/` | 🔜 planned |
| Random Forests and Boosting | `ensembles/` | 🔜 planned |
| k-Means Clustering | `k-means/` | 🔜 planned |
| Principal Component Analysis (PCA) | `pca/` | 🔜 planned |
| Neural Networks and Backpropagation | `neural-networks/` | 🔜 planned |
| Convolutional Neural Networks (CNN) | `cnn/` | 🔜 planned |
| Recurrent Neural Networks (RNN, LSTM) | `rnn/` | 🔜 planned |

## 🚀 How to use this repository

**Just reading?** Click a topic above. Everything (math, figures, animations and notebook outputs) renders directly on GitHub.

**Want to run the code?** Every notebook has an **Open in Colab** badge. Click it, then *Runtime → Run all*. Nothing to install.

**Prefer running locally?**

```bash
git clone https://github.com/XenXeon/Backprop-to-Basics.git
cd Backprop-to-Basics
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## 🧭 What every topic folder contains

```
<topic>/
├── README.md                ← learning path, notebook links, prerequisites
├── 01-intuition.md          ← what it is and why, with pictures
├── 02-vocabulary.md         ← every term: formal definition + plain English + where it's used
├── 03..0N-example-*.md      ← worked examples, simplest first, solved by hand
├── 0N-math-cheatsheet.md    ← all formulas on one page
├── 0N-how-computers-*.md    ← real algorithms, complexity, practical tips
├── 0N-exercises.md          ← problems with hidden solutions
├── notebooks/               ← Colab notebooks: from scratch, easy dataset, real-world dataset
├── images/                  ← figures and GIF animations
└── scripts/                 ← code that regenerates every figure and notebook
```

The full recipe for writing a new topic is in [TOPIC_TEMPLATE.md](TOPIC_TEMPLATE.md).

## 🤝 Contributing

Found a typo, a confusing step or a wrong number? Please open an issue or a pull request. Every hand-calculated number in the lessons is reproduced in a notebook, so a mismatch there means something needs fixing.

## 📄 License

[MIT](LICENSE). Use it for learning, teaching or anything else.
