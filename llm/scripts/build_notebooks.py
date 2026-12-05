"""
Build the LLM Colab notebooks from this single readable source file.

    python llm/scripts/build_notebooks.py                 # writes llm/notebooks/*.ipynb (no outputs)
    python llm/scripts/build_notebooks.py --execute       # also runs them so GitHub shows the outputs
    python llm/scripts/build_notebooks.py --execute 02    # only notebooks whose name contains "02"

Editing a notebook in Jupyter/Colab directly is fine too. This script just
makes the first version reproducible. Notebooks 01 and 03 download GPT-2's
tokenizer/weights from the Hugging Face Hub; notebook 02 downloads the
tiny-Shakespeare text from GitHub (with a built-in fallback).
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB_DIR = HERE.parent / "notebooks"
REPO = "XenXeon/Backprop-to-Basics"   # replaced by tools/set_github_repo.py
BRANCH = "main"


def badge(name):
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/llm/notebooks/{name}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, tags=None):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if tags:
        c.metadata["tags"] = list(tags)
    return c


VOCAB = "../02-vocabulary.md"


def defs(rows):
    """Markdown cell: a table of formal definitions, each linking to the vocabulary page."""
    lines = ["### 📘 Definitions used in this notebook", "",
             f"Each term links to its full entry (with a plain-English explanation) on the [vocabulary page]({VOCAB}).", "",
             "| Term | Definition |", "|---|---|"]
    lines += [f"| [{t}]({VOCAB}#{a}) | {d} |" for t, a, d in rows]
    return md("\n".join(lines))


def box(title, text):
    return f"> 📘 **Definition: {title}.** {text}"


# ============================================================ notebook 01 ===
def nb_from_scratch():
    name = "01_llm_from_scratch.ipynb"
    cells = [
        md(f"""
# LLMs from scratch: checking every hand calculation in Python

{badge(name)}

This notebook is the companion to the lessons in the [LLM folder](../README.md). For each worked example we

1. reproduce the **hand-calculated numbers** with NumPy, and
2. check them against a real library (PyTorch, Hugging Face `transformers`).

At the end of Example 4 we build a **complete GPT forward pass in NumPy** and show that it produces exactly the same output as Hugging Face's GPT-2 code.

| Section | Lesson |
|---|---|
| Example 1: a counting language model | [03](../03-example-1-counting-language-model.md) |
| Example 2: BPE, embeddings, softmax | [04](../04-example-2-tokens-and-embeddings.md) |
| Example 3: self-attention | [05](../05-example-3-self-attention.md) |
| Example 4: positions, MLP, LayerNorm, **a full GPT in NumPy** | [06](../06-example-4-the-transformer-block.md) |
| Example 5: memory: fact lookup, superposition, KV cache | [07](../07-example-5-where-memory-lives.md) |
| Example 6: gradients, preferences, GRPO | [08](../08-example-6-training.md) |
| Example 7: sampling, induction head, majority vote | [09](../09-example-7-from-predictor-to-chatgpt.md) |
| Bonus: online softmax (FlashAttention's trick) | [11](../11-how-computers-run-llms.md) |

> **Running in Colab:** click *Runtime → Run all*. Everything needed is pre-installed.
"""),
        defs([
            ("Language model", "language-model", r"$P(t_1..t_n)=\prod_k P_\theta(t_k\mid t_{<k})$."),
            ("Cross-entropy", "cross-entropy-loss", r"$\mathcal L=-\frac1N\sum_k\ln P_\theta(t_k\mid t_{<k})$."),
            ("Perplexity", "perplexity", r"$e^{\mathcal L}$."),
            ("Softmax", "softmax", r"$\text{softmax}(z)_v=e^{z_v}/\sum_u e^{z_u}$."),
            ("BPE", "byte-pair-encoding-bpe", "repeatedly merge the most frequent adjacent symbol pair."),
            ("Embedding", "embedding-and-embedding-matrix", r"row $e_i$ of a learned matrix $E\in\mathbb R^{V\times d}$."),
            ("Scaled dot-product attention", "scaled-dot-product-attention", r"$\text{softmax}(QK^\top/\sqrt{d_k}+M)V$."),
            ("LayerNorm", "layer-normalisation-layernorm-and-rmsnorm", r"$\gamma(x-\mu)/\sqrt{\sigma^2+\varepsilon}+\beta$."),
            ("Key–value memory", "keyvalue-memory-mlp-view", r"$\text{MLP}(x)=\sum_i\phi(x\cdot k_i+b_i)v_i$."),
            ("Superposition", "superposition", "more features than dimensions, via nearly orthogonal directions."),
            ("KV cache", "kv-cache", "stored keys and values of past tokens, every layer."),
            ("Backpropagation", "backpropagation", "the chain rule applied backwards through the network to get every gradient."),
            ("Temperature / top-k / top-p", "temperature", r"$\text{softmax}(z/T)$; keep the $k$ best / the smallest set with mass $\ge p$."),
            ("Induction head", "induction-head", r"attention circuit implementing $[A][B]\dots[A]\to[B]$."),
        ]),
        code(r'''
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import torch
import torch.nn.functional as F

np.set_printoptions(precision=4, suppress=True)
plt.rcParams["figure.dpi"] = 100


def softmax(z, axis=-1):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
'''),

        # ------------------------------------------------------------ Ex 1
        md(r"""
## Example 1: a language model built by counting

Hand results: $P(\text{cat}\mid\text{the}) = 2/3$, $P(\text{the cat sat .}) = 1/3$, cross-entropy $0.275$ nats, perplexity $3^{1/4} = 1.316$, and $P(\text{the dog ran .}) = 0$.
"""),
        code(r'''
corpus = ["the cat sat .", "the cat ran .", "the dog sat ."]
pairs = Counter()
for sentence in corpus:
    toks = ["<s>"] + sentence.split()
    pairs.update(zip(toks, toks[1:]))

totals = Counter()
for (a, b), c in pairs.items():
    totals[a] += c

def P(b, a):
    return pairs[(a, b)] / totals[a]

for (a, b), c in sorted(pairs.items()):
    print(f"P({b!r:6} | {a!r:6}) = {c}/{totals[a]} = {P(b, a):.4f}")
'''),
        code(r'''
def sentence_prob(s):
    toks = ["<s>"] + s.split()
    probs = [P(b, a) for a, b in zip(toks, toks[1:])]
    return np.prod(probs), probs

for s in ["the cat sat .", "the cat ran .", "the dog sat .", "the dog ran ."]:
    p, probs = sentence_prob(s)
    print(f"P({s!r}) = {p:.4f}    step probabilities {np.round(probs, 4)}")

p, probs = sentence_prob("the cat sat .")
ce = -np.mean(np.log(probs))
print(f"\ncross-entropy = {ce:.4f} nats,  perplexity = {np.exp(ce):.4f}  (3**0.25 = {3**0.25:.4f})")
'''),
        md("**Sampling:** generate a few sentences exactly the way the lesson does with a die."),
        code(r'''
rng = np.random.default_rng(0)
def generate():
    tok, out = "<s>", []
    while tok != ".":
        options = [b for (a, b) in pairs if a == tok]
        probs = [P(b, tok) for b in options]
        tok = rng.choice(options, p=probs)
        out.append(tok)
    return " ".join(out)

for _ in range(6):
    print(generate())
'''),
        md(r"""
**Add-one smoothing.** There are 6 possible next tokens (the, cat, dog, sat, ran, .). Hand result: $P(\text{ran}\mid\text{dog}) = (0+1)/(1+6) = 1/7$, the same as the absurd $P(\text{the}\mid\text{dog})$.
"""),
        code(r'''
V_next = ["the", "cat", "dog", "sat", "ran", "."]
def P_add1(b, a):
    return (pairs[(a, b)] + 1) / (totals[a] + len(V_next))
print({b: round(P_add1(b, "dog"), 4) for b in V_next})
'''),

        # ------------------------------------------------------------ Ex 2
        md(r"""
## Example 2: tokens and embeddings

### Byte-pair encoding by hand

Hand result: merges `es`, `est`, `est_`, `lo`, `low`, `ne`; the unseen word "lowest" becomes `[low] [est_]`.
"""),
        code(r'''
def bpe_train(word_counts, n_merges):
    vocab = {tuple(w) + ("_",): c for w, c in word_counts.items()}
    merges = []
    for step in range(n_merges):
        pc = Counter()
        for sym, c in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pc[(a, b)] += c
        (a, b), count = max(pc.items(), key=lambda kv: kv[1])   # first of the tied maxima
        merges.append((a, b))
        print(f"merge {step + 1}: {a!r} + {b!r} -> {a + b!r}  (count {count})")
        vocab = {tuple(bpe_apply_one(list(sym), a, b)): c for sym, c in vocab.items()}
    return merges

def bpe_apply_one(sym, a, b):
    out, i = [], 0
    while i < len(sym):
        if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
            out.append(a + b); i += 2
        else:
            out.append(sym[i]); i += 1
    return out

def bpe_encode(word, merges):
    sym = list(word) + ["_"]
    for a, b in merges:
        sym = bpe_apply_one(sym, a, b)
    return sym

merges = bpe_train({"low": 5, "lower": 2, "newest": 6, "widest": 3}, 6)
print("\nlowest ->", bpe_encode("lowest", merges))
'''),
        md("### The real GPT-2 tokenizer"),
        code(r'''
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
for text in ["The cat sat", "tokenization", " unbelievable strawberry", "23 × 47 = 1081", "Ünïcödé 🙂"]:
    ids = tok(text).input_ids
    print(f"{text!r:28} -> {[tok.decode([i]) for i in ids]}  ids {ids}")
print("vocabulary size:", tok.vocab_size)
'''),
        md(r"""
### Embeddings, logits and softmax

Hand results: after "cat" the probabilities of (sat, ran, .) are (0.422, 0.422, 0.155); after "dog" they are (0.574, 0.348, 0.078); $\cos(\text{cat},\text{dog}) = 0.894$.
"""),
        code(r'''
E = {"cat": np.array([1., 0.]), "dog": np.array([1., 0.5]), ".": np.array([-1., 0.])}
U = np.array([[1., 1., 0.],     # columns: u[sat], u[ran], u[.]
              [1., 0., -1.]])
for w in ["cat", "dog"]:
    z = E[w] @ U
    print(f"{w}: logits {z}  probabilities {softmax(z)}")

cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print(f"\ncos(cat, dog) = {cos(E['cat'], E['dog']):.4f},  cos(cat, .) = {cos(E['cat'], E['.']):.4f}")
king, queen, man, woman = map(np.array, ([1, 1], [1, -1], [0, 1], [0, -1]))
print("king - man + woman =", king - man + woman, " queen =", queen)
'''),
        md("An embedding lookup is just a one-hot vector times the embedding matrix:"),
        code(r'''
Emat = np.stack([E["cat"], E["dog"], E["."]])     # V x d
onehot_dog = np.array([0, 1, 0])
print(onehot_dog @ Emat, "==", Emat[1])
'''),

        # ------------------------------------------------------------ Ex 3
        md(r"""
## Example 3: self-attention

Hand results for the query "sat": scores (0, 2, 1), scaled (0, 1.414, 0.707), weights **(0.140, 0.576, 0.284)**, output **(0.424, 1.436)**. Row "cat" gets (0.5, 0.5) and output (0.5, 1).
"""),
        code(r'''
tokens = ["the", "cat", "sat"]
X = np.array([[1., 0.], [0., 2.], [1., 1.]])
W_Q = np.array([[0., 1.], [0., 0.]])
W_K = np.eye(2)
W_V = np.eye(2)

Q, K, Vv = X @ W_Q, X @ W_K, X @ W_V
S = Q @ K.T
d_k = Q.shape[1]
mask = np.triu(np.ones((3, 3), dtype=bool), k=1)     # True above the diagonal = future
S_scaled = np.where(mask, -np.inf, S / np.sqrt(d_k))
A = softmax(S_scaled, axis=1)
out = A @ Vv

print("Q =\n", Q, "\nraw scores =\n", S, "\nscaled + masked =\n", S_scaled)
print("attention weights =\n", A.round(4))
print("outputs =\n", out.round(4))
'''),
        md("**Check against PyTorch's built-in attention** (it also scales by $1/\\sqrt{d_k}$):"),
        code(r'''
Qt, Kt, Vt = (torch.tensor(a, dtype=torch.float64)[None] for a in (Q, K, Vv))
out_torch = F.scaled_dot_product_attention(Qt, Kt, Vt, is_causal=True)[0].numpy()
print(out_torch.round(4))
print("max difference:", np.abs(out_torch - out).max())
'''),
        md(r"""
**The order problem.** Swap "the" and "cat". The output for "sat" doesn't change at all, because attention without positions treats earlier tokens as an unordered set:
"""),
        code(r'''
def attend_last(X):
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    a = softmax(Q[-1] @ K.T / np.sqrt(2))
    return a @ V

print("the cat sat ->", attend_last(X).round(4))
print("cat the sat ->", attend_last(X[[1, 0, 2]]).round(4))
'''),

        # ------------------------------------------------------------ Ex 4
        md(r"""
## Example 4: the transformer block

### Positions, the AND neuron and LayerNorm

Hand results: $p_1 = (0.841, 0.540, 0.010, 1.000)$; the neuron $\text{ReLU}(a+b-1)$ is an AND gate; $\text{LN}(-3, 3, 3, 5) = (-\tfrac53, \tfrac13, \tfrac13, 1)$.
"""),
        code(r'''
def sinusoidal(n_pos, d):
    pos = np.arange(n_pos)[:, None]
    i = np.arange(d // 2)[None, :]
    ang = pos / 10000 ** (2 * i / d)
    P = np.zeros((n_pos, d)); P[:, 0::2] = np.sin(ang); P[:, 1::2] = np.cos(ang)
    return P

print("sinusoidal positions, d = 4:\n", sinusoidal(3, 4).round(4))

relu = lambda u: np.maximum(0, u)
for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)]:
    print(f"AND neuron: a={a}, b={b} -> {relu(a + b - 1)}")

x = np.array([-3., 3., 3., 5.])
ln_hand = (x - x.mean()) / x.std()
ln_torch = torch.nn.LayerNorm(4, eps=0.0, elementwise_affine=False)(torch.tensor(x)).numpy()
print("\nLayerNorm by hand :", ln_hand.round(4), "\nLayerNorm (torch):", ln_torch.round(4))
'''),
        md(r"""
### Counting GPT-2 small's parameters with the lesson's formulas

Hand result: **124 439 808**.
"""),
        code(r'''
def gpt2_params(V=50257, n_pos=1024, d=768, L=12):
    per_block = (3*d*d + 3*d) + (d*d + d) + (4*d*d + 4*d) + (4*d*d + d) + 4*d
    return V*d + n_pos*d + L*per_block + 2*d, per_block

total, per_block = gpt2_params()
print(f"per block {per_block:,}   total {total:,}")
print(f"GPT-2 medium: {gpt2_params(d=1024, L=24)[0]:,}")
'''),
        md(r"""
### A complete GPT forward pass in NumPy

Everything from the lessons, in one function: embeddings + positions → $L$ pre-LN blocks (causal multi-head attention, GELU MLP, residuals) → final LayerNorm → tied unembedding. To prove it's right, we build a **tiny randomly initialised GPT-2** with Hugging Face, copy its weights into NumPy, and compare the logits.

> 📘 **Definition: GELU (tanh approximation, as in GPT-2).** $\text{GELU}(u)\approx\tfrac12u\big(1+\tanh\big(\sqrt{2/\pi}\,(u+0.044715u^3)\big)\big)$.
"""),
        code(r'''
def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def gelu(u):
    return 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u**3)))

def attention(x, W_qkv, b_qkv, W_o, b_o, n_head):
    n, d = x.shape
    q, k, v = np.split(x @ W_qkv + b_qkv, 3, axis=-1)                 # each n x d
    split = lambda t: t.reshape(n, n_head, d // n_head).transpose(1, 0, 2)   # heads x n x d_k
    q, k, v = split(q), split(k), split(v)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(d // n_head)
    scores = np.where(np.triu(np.ones((n, n), dtype=bool), 1), -np.inf, scores)
    out = softmax(scores, axis=-1) @ v                                   # heads x n x d_k
    return out.transpose(1, 0, 2).reshape(n, d) @ W_o + b_o

def gpt_forward(ids, w, n_head):
    x = w["wte"][ids] + w["wpe"][np.arange(len(ids))]
    for blk in w["blocks"]:
        x = x + attention(layer_norm(x, *blk["ln1"]), *blk["attn"], n_head)
        h = layer_norm(x, *blk["ln2"])
        x = x + gelu(h @ blk["W1"] + blk["b1"]) @ blk["W2"] + blk["b2"]
    return layer_norm(x, *w["lnf"]) @ w["wte"].T                       # logits, n x V
'''),
        code(r'''
from transformers import GPT2Config, GPT2LMHeadModel
torch.manual_seed(0)
cfg = GPT2Config(vocab_size=100, n_positions=32, n_embd=48, n_layer=3, n_head=4,
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, bos_token_id=0, eos_token_id=0)
hf = GPT2LMHeadModel(cfg).eval()
t = lambda p: p.detach().double().numpy()
w = {"wte": t(hf.transformer.wte.weight), "wpe": t(hf.transformer.wpe.weight),
     "lnf": (t(hf.transformer.ln_f.weight), t(hf.transformer.ln_f.bias)), "blocks": []}
for b in hf.transformer.h:
    w["blocks"].append({
        "ln1": (t(b.ln_1.weight), t(b.ln_1.bias)), "ln2": (t(b.ln_2.weight), t(b.ln_2.bias)),
        "attn": (t(b.attn.c_attn.weight), t(b.attn.c_attn.bias), t(b.attn.c_proj.weight), t(b.attn.c_proj.bias)),
        "W1": t(b.mlp.c_fc.weight), "b1": t(b.mlp.c_fc.bias), "W2": t(b.mlp.c_proj.weight), "b2": t(b.mlp.c_proj.bias)})

ids = np.array([5, 17, 42, 42, 8, 99, 0, 63])
ours = gpt_forward(ids, w, n_head=4)
with torch.no_grad():
    theirs = hf(torch.tensor(ids)[None]).logits[0].double().numpy()
print("logits shape:", ours.shape)
print("max |difference| between our NumPy GPT and Hugging Face:", np.abs(ours - theirs).max())
'''),

        # ------------------------------------------------------------ Ex 5
        md(r"""
## Example 5: where memory lives

### A fact stored as a key → value lookup

Hand results: for "Paris" the neurons give (1, 0), the logits (France, Japan) are (2, 0), and $P(\text{France}) = 0.881$. Editing value 1 rewrites the fact.
"""),
        code(r'''
keys = np.array([[1., 0., 1.],     # neuron 1: Paris AND country-question
                 [0., 1., 1.]])    # neuron 2: Tokyo AND country-question
bias = np.array([-1., -1.])
labels = ["France", "Japan", "Italy"]
W_out = np.array([[2., 0., 0.],    # value 1 -> +2 on the France logit (columns: France, Japan, Italy)
                  [0., 2., 0.]])   # value 2 -> +2 on the Japan logit

def recall(x, W_out):
    h = np.maximum(0, keys @ x + bias)          # which memories fire?
    return h, h @ W_out                         # what they write: logits for (France, Japan, Italy)

for subject, x in [("Paris", np.array([1., 0., 1.])), ("Tokyo", np.array([0., 1., 1.]))]:
    h, z = recall(x, W_out)
    print(f"{subject}: neurons {h}  logits {dict(zip(labels, z.tolist()))}  P(France), P(Japan) = {softmax(z[:2]).round(4)}")

W_edit = W_out.copy(); W_edit[0] = [0., 0., 2.]       # rewrite value 1: +2 on Italy
print("\nafter editing value 1:")
for subject, x in [("Paris", np.array([1., 0., 1.])), ("Tokyo", np.array([0., 1., 1.]))]:
    h, z = recall(x, W_edit)
    print(f"{subject}: logits {dict(zip(labels, z.tolist()))}  -> predicts {labels[int(z.argmax())]}")
'''),
        md(r"""
### Superposition: 3 features in 2 dimensions

Hand results: A alone reads out (1, 0, 0) after the ReLU; A + B reads out (0.5, 0.5, 0).
"""),
        code(r'''
ang = np.deg2rad([0, 120, 240])
Feat = np.c_[np.cos(ang), np.sin(ang)]              # rows = feature directions f_A, f_B, f_C
print("overlaps f_i . f_j =\n", (Feat @ Feat.T).round(4))
for name, x in [("A only", Feat[0]), ("A + B", Feat[0] + Feat[1])]:
    print(f"{name:7}: x = {x.round(4)}  read-out {(Feat @ x).round(4)}  after ReLU {np.maximum(0, Feat @ x).round(4)}")
'''),
        md("In high dimensions random directions are **nearly orthogonal**, which is what makes superposition so effective. Here are the cosines between 1 000 random directions in 768 dimensions:"),
        code(r'''
rng = np.random.default_rng(0)
R = rng.standard_normal((1000, 768)); R /= np.linalg.norm(R, axis=1, keepdims=True)
C = R @ R.T; off = C[~np.eye(1000, dtype=bool)]
print(f"mean |cos| = {np.abs(off).mean():.3f},  max |cos| = {np.abs(off).max():.3f}")
plt.hist(off, bins=80, color="#2E86AB"); plt.xlabel("cosine between two random directions (d = 768)")
plt.title("1000 directions in 768-D: all nearly perpendicular"); plt.show()
'''),
        md("### KV-cache size"),
        code(r'''
def kv_bytes_per_token(L, n_kv, d_head, bytes_per=2):
    return 2 * L * n_kv * d_head * bytes_per

print("GPT-2 small :", kv_bytes_per_token(12, 12, 64), "bytes/token;",
      kv_bytes_per_token(12, 12, 64) * 1024 / 2**20, "MiB for 1024 tokens")
print("Llama-2-70B :", kv_bytes_per_token(80, 8, 128), "bytes/token (grouped-query attention)")
'''),

        # ------------------------------------------------------------ Ex 6
        md(r"""
## Example 6: training

### One gradient step, checked with PyTorch autograd

Hand results: $p = (0.665, 0.245, 0.090)$, loss $0.408$, $\partial\mathcal L/\partial z = (-0.335, 0.245, 0.090)$, loss after one step $0.258$, and $\partial\mathcal L/\partial h = (-0.090, -0.335)$.
"""),
        code(r'''
h = torch.tensor([1., 1.], dtype=torch.float64, requires_grad=True)
Uw = torch.tensor([[1., 1., 0.],          # columns: u[cat], u[dog], u[sat]
                   [1., 0., 0.]], dtype=torch.float64, requires_grad=True)
z = h @ Uw
z.retain_grad()
loss = F.cross_entropy(z[None], torch.tensor([0]))      # target = cat
loss.backward()
print("p           =", torch.softmax(z, -1).detach().numpy().round(4))
print("loss        =", round(loss.item(), 4))
print("dL/dz       =", z.grad.numpy().round(4), "  (= p - y)")
print("dL/dh       =", h.grad.numpy().round(4))
print("dL/dU (cols)=\n", Uw.grad.numpy().round(4))

z2 = z.detach() - 1.0 * z.grad
print("\nafter one step: logits", z2.numpy().round(4), " p", torch.softmax(z2, -1).numpy().round(4),
      " loss", round(F.cross_entropy(z2[None], torch.tensor([0])).item(), 4))
'''),
        md("### Many steps: the loss keeps falling"),
        code(r'''
z = np.array([2., 1., 0.]); y = np.array([1., 0., 0.]); losses = []
for step in range(16):
    p = softmax(z); losses.append(-np.log(p[0])); z = z - (p - y)
plt.plot(losses, "o-", color="#E4572E"); plt.xlabel("gradient step"); plt.ylabel("cross-entropy")
plt.title("gradient descent on one prediction"); plt.show()
'''),
        md(r"""
### Preferences and group-relative advantages

Hand results: $\sigma(2) = 0.881$ with loss $0.127$; GRPO advantages for rewards (1, 0, 0, 1) are (+1, −1, −1, +1).
"""),
        code(r'''
sigma = lambda u: 1 / (1 + np.exp(-u))
print(f"P(A preferred) = sigma(2 - 0) = {sigma(2):.4f},  reward-model loss = {-np.log(sigma(2)):.4f}")
r = np.array([1., 0., 0., 1.])
print("GRPO advantages:", (r - r.mean()) / r.std())
'''),

        # ------------------------------------------------------------ Ex 7
        md(r"""
## Example 7: decoding, an induction head, and a majority vote

Hand results: $T = 0.5$ gives (0.867, 0.117, 0.016); $T = 2$ gives (0.506, 0.307, 0.186); top-k ($k = 2$) gives (0.667, 0.333); top-p (0.8) gives (0.556, 0.278, 0.167).
"""),
        code(r'''
z = np.array([2., 1., 0.])
for T in [1, 0.5, 2]:
    print(f"T = {T}: {softmax(z / T).round(4)}")

def top_k(p, k):
    keep = np.argsort(p)[::-1][:k]; q = np.zeros_like(p); q[keep] = p[keep]; return q / q.sum()

def top_p(p, thresh):
    order = np.argsort(p)[::-1]; cum = np.cumsum(p[order])
    n_keep = np.searchsorted(cum, thresh) + 1          # smallest set with total >= thresh
    q = np.zeros_like(p); q[order[:n_keep]] = p[order[:n_keep]]; return q / q.sum()

p = np.array([0.5, 0.25, 0.15, 0.10])
print("top-k (k=2)  :", top_k(p, 2).round(4))
print("top-p (p=0.8):", top_p(p, 0.8).round(4))
'''),
        md(r"""
**Interactive:** drag the temperature and watch the distribution of the next token after *"The cat sat on the"* (GPT-2's top 8 logits).
"""),
        code(r'''
from ipywidgets import interact, FloatLogSlider
words = ["floor", "bed", "couch", "ground", "edge", "bench", "table", "sofa"]
logits = np.array([-80.654, -80.811, -80.999, -81.037, -81.122, -81.536, -81.539, -81.629])

@interact(T=FloatLogSlider(value=1, base=10, min=-1.3, max=0.7, step=0.05, description="temperature"))
def show(T):
    plt.bar(words, softmax(logits / T), color="#E4572E"); plt.ylim(0, 1)
    plt.title(f"T = {T:.2f}"); plt.show()
''', tags=["interactive"]),
        md(r"""
### An induction head on "A B C A"

Hand result: weight **0.980** on position 2, so the model predicts **B**.
"""),
        code(r'''
seq = ["A", "B", "C", "A"]
onehot = {"A": np.array([1., 0, 0]), "B": np.array([0., 1, 0]), "C": np.array([0., 0, 1])}
prev_key = np.array([np.zeros(3)] + [onehot[t] for t in seq[:-1]])   # key = previous token (from the previous-token head)
values = np.array([onehot[t] for t in seq])                          # value = own token
q = 5 * onehot[seq[-1]]                                              # query = current token, sharpness 5
w = softmax(prev_key @ q)
print("scores :", prev_key @ q, "\nweights:", w.round(4))
pred = w @ values
print("output :", pred.round(4), "-> predicts", "ABC"[pred.argmax()])
'''),
        md("### Majority vote (self-consistency) and the cost of thinking"),
        code(r'''
answers = [1081, 1081, 1071, 1081, 981]
print("votes:", Counter(answers), "-> answer", Counter(answers).most_common(1)[0][0])
print(f"FLOPs per token, GPT-2 small = 2N = {2 * 124_439_808:.3g}")
'''),

        # ------------------------------------------------------------ bonus
        md(r"""
## Bonus: the online softmax behind FlashAttention

Hand result: processing scores (0, 2) then (1) in two tiles, keeping a running max and a rescaled running sum, gives $\ell = 1.503$, the same as computing all at once.
"""),
        code(r'''
def online_softmax_sum(tiles):
    m, l = -np.inf, 0.0
    for tile in tiles:
        m_new = max(m, max(tile))
        l = l * np.exp(m - m_new) + sum(np.exp(s - m_new) for s in tile)
        m = m_new
        print(f"after tile {tile}: running max {m}, running sum {l:.4f}")
    return m, l

m, l = online_softmax_sum([[0, 2], [1]])
s = np.array([0, 2, 1.])
print("all at once:", np.exp(s - s.max()).sum().round(4))
'''),
        md("""
---
**Your turn:** change the attention example so that "cat" also looks for a noun (give it a non-zero query). How do its weights and output change? Then add a fourth token and check the induction head on "A B C D A B".

[⬅ Back to the LLM lessons](../README.md)
"""),
    ]
    return name, cells


# ============================================================ notebook 02 ===
def nb_easy():
    name = "02_llm_easy_dataset.ipynb"
    cells = [
        md(f"""
# Train a tiny GPT on Shakespeare 🎭

{badge(name)}

In this notebook we **pre-train a real transformer language model from scratch**: the same architecture as GPT-2, just tiny, working on characters instead of sub-word tokens. In a few minutes it goes from random gibberish to passable fake Shakespeare. Along the way we compare it with the counting model of [Example 1](../03-example-1-counting-language-model.md), and look inside it: attention maps, embeddings and the effect of temperature.

> **Running in Colab:** *Runtime → Change runtime type → T4 GPU* makes training several times faster, but the CPU works too (a few minutes).
"""),
        defs([
            ("Token", "token", "here: a single character."),
            ("Cross-entropy", "cross-entropy-loss", r"$-\frac1N\sum_k\ln P_\theta(t_k\mid t_{<k})$, the training loss."),
            ("Perplexity", "perplexity", r"$e^{\text{cross-entropy}}$."),
            ("Embedding", "embedding-and-embedding-matrix", r"learned vector $e_i$ for token $i$."),
            ("Causal self-attention", "scaled-dot-product-attention", r"$\text{softmax}(QK^\top/\sqrt{d_k}+M)V$ with future positions masked."),
            ("Transformer block", "transformer-block", r"$X\leftarrow X+\text{Attn}(\text{LN}X)$; $X\leftarrow X+\text{MLP}(\text{LN}X)$."),
            ("Teacher forcing", "teacher-forcing", "train every position on the true prefix; one pass gives all predictions."),
            ("AdamW", "adam-adamw", "gradient descent with per-parameter adaptive step sizes (+ weight decay)."),
            ("Overfitting", "overfitting-and-generalisation", "training loss keeps falling while validation loss rises."),
            ("Temperature", "temperature", r"sample from $\text{softmax}(z/T)$."),
        ]),
        code(r'''
import math, time, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
plt.rcParams["figure.dpi"] = 100
'''),
        md("## 1 · The data: 1 MB of Shakespeare"),
        code(r'''
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
try:
    text = urllib.request.urlopen(URL, timeout=30).read().decode("utf-8")
except Exception as e:                      # offline fallback: a short public-domain passage
    print("download failed, using a short built-in text:", e)
    text = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\n"
            "First Citizen:\nYou are all resolved rather to die than to famish?\n\nAll:\nResolved. resolved.\n\n") * 200
print(f"{len(text):,} characters\n")
print(text[:500])
'''),
        md(r"""
## 2 · Tokenise: one token per character

Our "tokenizer" is the simplest possible: every distinct character is a token. GPT-2 uses BPE ([Example 2](../04-example-2-tokens-and-embeddings.md)), but characters keep this notebook small and fast.
"""),
        code(r'''
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
print("vocabulary size:", V)
print("vocabulary:", repr("".join(chars)))
print(encode("Hello"), "->", decode(encode("Hello")))

data = torch.tensor(encode(text), dtype=torch.long)
n_train = int(0.9 * len(data))
train_data, val_data = data[:n_train], data[n_train:]
print(f"train tokens {len(train_data):,}   validation tokens {len(val_data):,}")
'''),
        md(r"""
## 3 · Baseline: the counting (bigram) model from Example 1

Count character pairs on the training text, add-one smooth, and measure the cross-entropy on the validation text. This is the number the transformer has to beat.
"""),
        code(r'''
counts = torch.ones(V, V)                                  # add-one smoothing
counts.index_put_((train_data[:-1], train_data[1:]), torch.ones(len(train_data) - 1), accumulate=True)
P_bigram = counts / counts.sum(1, keepdim=True)
bigram_val = -torch.log(P_bigram[val_data[:-1], val_data[1:]]).mean().item()
print(f"bigram validation cross-entropy: {bigram_val:.3f} nats  (perplexity {math.exp(bigram_val):.2f})")
print(f"uniform guessing would be ln(V) = {math.log(V):.3f} nats  (perplexity {V})")

g = torch.Generator().manual_seed(0)
ids = [stoi["\n"]]
for _ in range(200):
    ids.append(torch.multinomial(P_bigram[ids[-1]], 1, generator=g).item())
print("\nbigram sample:\n" + decode(ids))
'''),
        md(r"""
## 4 · The model: a GPT in ~50 lines of PyTorch

Exactly the architecture of [Example 4](../06-example-4-the-transformer-block.md): token embedding + learned positions → $L$ pre-LN blocks (causal multi-head attention, GELU MLP, residual connections) → final LayerNorm → unembedding (tied to the embedding, as in GPT-2).
"""),
        code(r'''
class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, block_size, dropout):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d)          # W_Q, W_K, W_V for all heads at once
        self.proj = nn.Linear(d, d)             # W_O
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).bool())
        self.last_att = None                    # saved for plotting

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q, k, v = (t.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))          # scores / sqrt(d_k)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf"))           # causal mask
        att = F.softmax(att, dim=-1)
        self.last_att = att.detach()
        y = self.drop(att) @ v
        return self.proj(y.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, n_head, block_size, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head, block_size, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))          # residual stream += attention
        x = x + self.mlp(self.ln2(x))           # residual stream += MLP
        return x


class TinyGPT(nn.Module):
    def __init__(self, V, d=128, n_layer=4, n_head=4, block_size=128, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList([Block(d, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight      # tied unembedding, U = E^T
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0, top_k=None):
        for _ in range(n_new):
            logits, _ = self(idx[:, -self.block_size:])
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        return idx


model = TinyGPT(V).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"{n_params:,} parameters")
for name, p in model.named_parameters():
    if "blocks.0" in name or "blocks" not in name:
        print(f"  {name:28} {str(tuple(p.shape)):14} {p.numel():>8,}")
print("  (blocks 1-3 identical to block 0)")
'''),
        md(r"""
## 5 · Before training: pure noise

With random weights every character is roughly equally likely, so the loss should be close to $\ln V$.
"""),
        code(r'''
block_size, batch_size = model.block_size, 32

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])    # targets = inputs shifted by one
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(n=20):
    model.eval(); out = {}
    for split in ("train", "val"):
        out[split] = torch.stack([model(*get_batch(split))[1] for _ in range(n)]).mean().item()
    model.train(); return out

start = torch.tensor([[stoi["\n"]]], device=device)
print(f"initial loss {estimate_loss()['val']:.3f}  vs ln(V) = {math.log(V):.3f}\n")
print(decode(model.generate(start, 200)[0].tolist()))
'''),
        md(r"""
## 6 · Pre-training

Teacher forcing: each batch is 32 random windows of 128 characters, and the target is the same window shifted by one. One forward pass gives $32\times128 = 4096$ next-character predictions, and the loss averages over all of them. We train with AdamW and print a sample now and then.
"""),
        code(r'''
max_steps = 2500 if device == "cuda" else 1500
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=max_steps, pct_start=0.05)
history, samples = [], {}
t0 = time.time()
for step in range(max_steps + 1):
    if step % 250 == 0:
        l = estimate_loss(); history.append((step, l["train"], l["val"]))
        print(f"step {step:5d}  train {l['train']:.3f}  val {l['val']:.3f}   ({time.time() - t0:.0f}s)")
        if step in (0, 250, 500, max_steps):
            model.eval(); torch.manual_seed(0)
            samples[step] = decode(model.generate(start, 160)[0].tolist()); model.train()
    if step == max_steps:
        break
    x, y = get_batch("train")
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(); sched.step()
'''),
        code(r'''
for step, s in samples.items():
    print(f"========== after {step} steps ==========\n{s}\n")
'''),
        code(r'''
h = np.array(history)
plt.figure(figsize=(7, 4))
plt.plot(h[:, 0], h[:, 1], "o-", label="train", color="#2E86AB")
plt.plot(h[:, 0], h[:, 2], "s-", label="validation", color="#E4572E")
plt.axhline(bigram_val, ls="--", color="gray", label=f"bigram counting model ({bigram_val:.2f})")
plt.axhline(math.log(V), ls=":", color="k", label=f"uniform guess ln V ({math.log(V):.2f})")
plt.xlabel("training step"); plt.ylabel("cross-entropy (nats per character)")
plt.legend(); plt.title("Pre-training a tiny GPT"); plt.show()
print(f"final validation perplexity: {math.exp(h[-1, 2]):.2f} (bigram: {math.exp(bigram_val):.2f})")
'''),
        md(r"""
The transformer beats the bigram model because it can use **128 characters of context** instead of 1: it knows it's inside a word, a name or a line of dialogue. If the validation loss started rising while the training loss kept falling, that would be **overfitting**. Dropout and weight decay hold it off here.
"""),
        md(r"""
## 7 · Look inside: attention maps

Each head in each layer has learned its own pattern. Many early heads look at the **previous few characters** (to spell words); later heads reach further back.
"""),
        code(r'''
model.eval()
prompt = "ROMEO:\nWhat light through yonder window"
ids = torch.tensor([encode(prompt)], device=device)
with torch.no_grad():
    model(ids)
labels = [c if c != "\n" else "⏎" for c in prompt]
n_layer = len(model.blocks); n_head = model.blocks[0].attn.n_head
fig, axes = plt.subplots(2, n_head, figsize=(3.2 * n_head, 6.6))
for row, layer in enumerate([0, n_layer - 1]):
    att = model.blocks[layer].attn.last_att[0].cpu()
    for hd in range(n_head):
        ax = axes[row, hd]
        ax.imshow(att[hd], cmap="Oranges", vmin=0, vmax=1)
        ax.set_title(f"layer {layer + 1}, head {hd + 1}", fontsize=9)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=5)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=5)
plt.suptitle("rows = query character, columns = attended character (future masked)"); plt.tight_layout(); plt.show()
'''),
        md(r"""
## 8 · Look inside: what did the embeddings learn?

Project the 128-D character embeddings to 2-D with PCA. Nobody told the model what a vowel or a capital letter is, but characters that behave alike end up close together.
"""),
        code(r'''
Emb = model.tok.weight.detach().cpu().numpy()
Ec = Emb - Emb.mean(0)
_, _, Vt = np.linalg.svd(Ec, full_matrices=False)
xy = Ec @ Vt[:2].T
plt.figure(figsize=(8, 7))
for i, c in itos.items():
    color = "#E4572E" if c in "aeiouAEIOU" else ("#2E86AB" if c.isupper() else ("#3BB273" if c.isalpha() else "gray"))
    plt.text(xy[i, 0], xy[i, 1], {" ": "␣", "\n": "⏎"}.get(c, c), color=color, fontsize=11, ha="center", va="center")
plt.xlim(xy[:, 0].min() - 0.2, xy[:, 0].max() + 0.2); plt.ylim(xy[:, 1].min() - 0.2, xy[:, 1].max() + 0.2)
plt.title("character embeddings (PCA)   red: vowels · blue: capitals · green: lower-case consonants · grey: other")
plt.show()
'''),
        md(r"""
## 9 · Temperature

Same model, same starting text, different temperatures ([Example 7](../09-example-7-from-predictor-to-chatgpt.md)). Low $T$ is repetitive and safe; high $T$ is creative, then chaotic.
"""),
        code(r'''
for T in [0.5, 1.0, 1.6]:
    torch.manual_seed(42)
    out = model.generate(torch.tensor([encode("JULIET:\n")], device=device), 200, temperature=T)
    print(f"========== temperature {T} ==========\n{decode(out[0].tolist())}\n")
'''),
        md("**Interactive:** pick a temperature and a prompt, and generate."),
        code(r'''
from ipywidgets import interact, FloatSlider, Text

@interact(T=FloatSlider(value=0.8, min=0.1, max=2.0, step=0.1, description="temperature"),
          prompt=Text(value="KING:\n", description="prompt"))
def sample(T, prompt):
    prompt = "".join(c for c in prompt if c in stoi) or "\n"
    out = model.generate(torch.tensor([encode(prompt)], device=device), 300, temperature=T)
    print(decode(out[0].tolist()))
''', tags=["interactive"]),
        md("""
---
**Your turn:**

1. Set `n_layer=1` and `n_head=1` and retrain. How much worse does the validation loss get?
2. Set `block_size=8`. What happens to the loss and to the samples? (Hint: think about what a context window is for.)
3. Remove the residual connections (`x = self.attn(...)` instead of `x = x + ...`) with `n_layer=8`. Does it still train?

[⬅ Back to the LLM lessons](../README.md) · [Next: inside GPT-2 ➡](03_llm_real_world_gpt2.ipynb)
"""),
    ]
    return name, cells


# ============================================================ notebook 03 ===
def nb_real_world():
    name = "03_llm_real_world_gpt2.ipynb"
    cells = [
        md(f"""
# Real world: inside GPT-2 🔬

{badge(name)}

Time to open up a **real** pretrained LLM. GPT-2 small (OpenAI, 2019) is the direct ancestor of ChatGPT: same decoder-only transformer design, just smaller (124 million parameters, 12 layers). Everything we do here works the same way on today's open models, only bigger.

| # | Question | Lesson |
|:-:|---|---|
| 1 | What does its tokenizer do? | [Example 2](../04-example-2-tokens-and-embeddings.md) |
| 2 | Where are its 124 439 808 parameters? | [Example 4](../06-example-4-the-transformer-block.md) |
| 3 | How good is it? (perplexity) | [Example 1](../03-example-1-counting-language-model.md) |
| 4 | Does meaning live in directions of its embeddings? | [Example 2](../04-example-2-tokens-and-embeddings.md) |
| 5 | How does the answer form, layer by layer? (logit lens) | [Example 4](../06-example-4-the-transformer-block.md) |
| 6 | Where is a fact stored? (ablating layers) | [Example 5](../07-example-5-where-memory-lives.md) |
| 7 | Can we find its induction heads? | [Example 7](../09-example-7-from-predictor-to-chatgpt.md) |
| 8 | How big is its KV cache, and how much time does it save? | [Example 5](../07-example-5-where-memory-lives.md) |
| 9 | How do decoding strategies change the text? Base model vs assistant | [Example 6](../08-example-6-training.md), [Example 7](../09-example-7-from-predictor-to-chatgpt.md) |

> **Running in Colab:** *Runtime → Run all*. The model (~500 MB) downloads automatically from the Hugging Face Hub. A CPU is enough.
"""),
        defs([
            ("Token / token ID", "token-id", "integer index of a sub-word in the 50 257-entry vocabulary."),
            ("Perplexity", "perplexity", r"$\exp\big(-\frac1N\sum_k\ln P(t_k\mid t_{<k})\big)$."),
            ("Residual stream", "residual-stream", "per-token vector that every layer reads and adds to."),
            ("Unembedding", "unembedding-output-matrix", r"$z = hU$; in GPT-2 $U = E^\top$ (tied)."),
            ("Key–value memory", "keyvalue-memory-mlp-view", r"$\text{MLP}(x)=\sum_i\phi(x\cdot k_i+b_i)v_i$."),
            ("Induction head", "induction-head", r"attention head implementing $[A][B]\dots[A]\to[B]$."),
            ("KV cache", "kv-cache", r"stored keys/values: $2\cdot L\cdot n_{kv}\cdot d_{\text{head}}$ numbers per token."),
            ("Greedy / temperature / top-p", "temperature", "ways of choosing the next token from the model's distribution."),
            ("Base model", "pre-training-and-base-model", "a pre-trained model that continues text; not yet an assistant."),
        ]),
        md(box("Logit lens", r"Applying the model's final LayerNorm and unembedding to the residual stream **after an intermediate layer** $\ell$, to read off what the model would predict if it stopped there: $\text{softmax}\big(\text{LN}_f(x^{(\ell)})\,U\big)$.")
           + "\n>\n" + box("Ablation", r"Switching off a component (here: replacing an MLP's or attention layer's output with zeros) and measuring how the output changes. A big change means the component matters for that input.")),
        code(r'''
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

torch.manual_seed(0)
plt.rcParams["figure.dpi"] = 100
NAME = "openai-community/gpt2"
tok = AutoTokenizer.from_pretrained(NAME)
model = GPT2LMHeadModel.from_pretrained(NAME, attn_implementation="eager").eval()
cfg = model.config
print(f"layers {cfg.n_layer}, width d = {cfg.n_embd}, heads {cfg.n_head}, vocabulary {cfg.vocab_size}, context {cfg.n_positions}")
'''),
        md("## 1 · The tokenizer"),
        code(r'''
for text in ["The cat sat on the mat.", " strawberry", "Strawberry", "tokenization", "1081 + 23 = 1104",
             "Paris, Île-de-France", "def add(a, b): return a + b", "東京は日本の首都です"]:
    ids = tok(text).input_ids
    print(f"{len(ids):2d} tokens  {text!r:32} {[tok.decode([i]) for i in ids]}")
'''),
        md(r"""
Common English words are one token (with their leading space), numbers are chopped into arbitrary pieces, and non-English text takes many more tokens per character, because BPE was trained on mostly English text.

## 2 · Where are the 124 439 808 parameters?
"""),
        code(r'''
total = sum(p.numel() for p in model.parameters())
print(f"total parameters: {total:,}   (hand count in Example 4: 124,439,808)")

groups = {"token embedding (tied with unembedding)": 0, "position embedding": 0,
          "attention (all layers)": 0, "MLP (all layers)": 0, "LayerNorms": 0}
for name, p in model.named_parameters():
    if "wte" in name: groups["token embedding (tied with unembedding)"] += p.numel()
    elif "wpe" in name: groups["position embedding"] += p.numel()
    elif ".attn." in name: groups["attention (all layers)"] += p.numel()
    elif ".mlp." in name: groups["MLP (all layers)"] += p.numel()
    elif "ln" in name: groups["LayerNorms"] += p.numel()
for k, v in groups.items():
    print(f"  {k:42} {v:>12,}  {v / total:6.1%}")

plt.figure(figsize=(7, 3))
plt.barh(list(groups), list(groups.values()), color=["#F3C969", "#F3E9C6", "#F4A28C", "#9ED0E6", "#ccc"], edgecolor="k")
plt.xlabel("parameters"); plt.title("Where GPT-2's parameters live"); plt.gca().invert_yaxis(); plt.show()
'''),
        md(r"""
## 3 · Next-token predictions and perplexity

The model's whole output: a probability for each of the 50 257 tokens.
"""),
        code(r'''
def next_token_table(prompt, k=8):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        p = model(ids).logits[0, -1].softmax(-1)
    top = p.topk(k)
    print(f"{prompt!r}")
    for v, i in zip(top.values, top.indices):
        print(f"   {tok.decode([int(i)])!r:14} {v.item():.4f}")

for prompt in ["The cat sat on the", "The capital of France is", "The Eiffel Tower is located in the city of",
               "1, 2, 3, 4,", "def add(a, b):\n    return"]:
    next_token_table(prompt, 5)
'''),
        md(r"""
**Perplexity** ([Example 1](../03-example-1-counting-language-model.md)) on a paragraph of ordinary English, and on the same words shuffled. Passing `labels=ids` makes the library compute the average cross-entropy for us, with teacher forcing.
"""),
        code(r'''
paragraph = ("The history of the city goes back more than two thousand years. It began as a small fishing "
             "village on the river, grew into a busy trading port during the Middle Ages, and became the "
             "capital of the region in the eighteenth century. Today it is known for its museums, its old "
             "university and its many bridges.")

def perplexity(text):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss.item()
    return loss, np.exp(loss), ids.shape[1]

rng = np.random.default_rng(0)
words = paragraph.split(); shuffled = " ".join(rng.permutation(words))
for label, t in [("normal English", paragraph), ("same words, shuffled", shuffled)]:
    loss, ppl, n = perplexity(t)
    print(f"{label:22} {n} tokens   cross-entropy {loss:.3f}   perplexity {ppl:7.1f}")
'''),
        md(r"""
Shuffling keeps exactly the same words but destroys the order, and the perplexity explodes. The model's knowledge is about **sequences**, not bags of words.

## 4 · Meaning as directions in GPT-2's embeddings

Nearest neighbours by cosine similarity in the token-embedding matrix $E$ (50 257 × 768), and the famous analogy test. Small models are noisy, so we report honestly whatever comes out.
"""),
        code(r'''
E = model.transformer.wte.weight.detach()
En = E / E.norm(dim=1, keepdim=True)

def tid(word):
    ids = tok(word).input_ids
    assert len(ids) == 1, f"{word!r} is {len(ids)} tokens"
    return ids[0]

def neighbours(vec, k=8, exclude=()):
    sims = En @ (vec / vec.norm())
    for i in exclude: sims[i] = -1
    top = sims.topk(k)
    return [(tok.decode([int(i)]), round(v.item(), 3)) for v, i in zip(top.values, top.indices)]

for w in [" dog", " Paris", " Monday", " happy"]:
    print(f"{w!r:10} ->", neighbours(E[tid(w)], 6, exclude=[tid(w)]))

v = E[tid(" king")] - E[tid(" man")] + E[tid(" woman")]
print("\n king - man + woman ->", neighbours(v, 6, exclude=[tid(" king"), tid(" man"), tid(" woman")]))
'''),
        md(r"""
## 5 · Watching the answer form: the logit lens

We read the residual stream after every layer through the final LayerNorm and the unembedding, and track the probability and rank of " Paris" for *"The Eiffel Tower is located in the city of"*.

(In Hugging Face's GPT-2, `hidden_states[i]` is the stream *entering* block $i$, and the last entry already has the final LayerNorm applied.)
"""),
        code(r'''
prompt = "The Eiffel Tower is located in the city of"
ids = tok(prompt, return_tensors="pt").input_ids
target = tid(" Paris")
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
hs = out.hidden_states
probs, ranks, tops = [], [], []
for layer in range(1, cfg.n_layer + 1):
    h = hs[layer][0, -1]
    if layer < cfg.n_layer:
        h = model.transformer.ln_f(h)
    p = (h @ E.T).softmax(-1)
    probs.append(p[target].item()); ranks.append(int((p > p[target]).sum()) + 1)
    tops.append(tok.decode([int(p.argmax())]))
for layer, (pr, rk, tp) in enumerate(zip(probs, ranks, tops), start=1):
    print(f"after layer {layer:2d}: P(' Paris') = {pr:.4f}  rank {rk:5d}   top guess {tp!r}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(range(1, 13), probs, "o-", color="#E4572E"); ax[0].set_title("P(' Paris') after each layer")
ax[1].semilogy(range(1, 13), ranks, "o-", color="#2E86AB"); ax[1].invert_yaxis(); ax[1].set_title("rank of ' Paris' (1 = top)")
for a in ax: a.set_xlabel("layer")
plt.show()
'''),
        md(r"""
Early layers have no idea. The answer appears in the **middle-to-late** layers and sharpens towards the end, the gradual build-up on the residual stream described in [Example 4](../06-example-4-the-transformer-block.md).

## 6 · Where is the fact stored? Ablating one layer at a time

We switch off (zero) the output of one MLP, or one attention layer, and measure how much $P(\text{' Paris'})$ drops. This is a simple version of the experiments behind [Example 5](../07-example-5-where-memory-lives.md).
"""),
        code(r'''
def p_target(prompt, target):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        return model(ids).logits[0, -1].softmax(-1)[target].item()

def ablated(module, prompt, target):
    hook = module.register_forward_hook(
        lambda m, inp, out: (torch.zeros_like(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else torch.zeros_like(out))
    try:
        return p_target(prompt, target)
    finally:
        hook.remove()

base = p_target(prompt, target)
mlp_eff = [ablated(model.transformer.h[l].mlp, prompt, target) for l in range(cfg.n_layer)]
att_eff = [ablated(model.transformer.h[l].attn, prompt, target) for l in range(cfg.n_layer)]
print(f"baseline P(' Paris') = {base:.4f}")
x = np.arange(1, cfg.n_layer + 1)
plt.figure(figsize=(9, 3.6))
plt.bar(x - 0.2, mlp_eff, 0.4, label="MLP of this layer removed", color="#9ED0E6", edgecolor="k")
plt.bar(x + 0.2, att_eff, 0.4, label="attention of this layer removed", color="#F4A28C", edgecolor="k")
plt.axhline(base, color="k", ls="--", label="nothing removed")
plt.xlabel("layer"); plt.ylabel("P(' Paris')"); plt.xticks(x); plt.legend(fontsize=8)
plt.title(prompt + " ___"); plt.show()
'''),
        md(r"""
How to read it: removing layer 1's MLP usually wrecks *everything*, because GPT-2 uses that MLP as a kind of extended embedding for every token, so it says nothing about this fact in particular. Beyond that, the layers whose removal costs the most are the ones doing the work for *this* fact: MLPs that add attributes of "Eiffel Tower", and late attention layers that move the answer to the last position. Real factual recall is **distributed** over several layers. That's why "the fact is in one neuron" is too simple, while "facts are mostly in MLP weights, retrieved by attention" holds up.

## 7 · Finding induction heads

We feed a sequence of 50 random tokens, **repeated twice**. In the second copy, an induction head at position $i$ should attend to the token right after the previous occurrence of the current token, i.e. position $i - 50 + 1$. We score every head by its average attention to that position.
"""),
        code(r'''
torch.manual_seed(0)
T = 50
rand = torch.randint(1000, 10000, (1, T))
ids = torch.cat([torch.tensor([[tok.bos_token_id]]), rand, rand], dim=1)    # [BOS] x x
with torch.no_grad():
    out = model(ids, labels=ids, output_attentions=True)
scores = np.zeros((cfg.n_layer, cfg.n_head))
q_pos = torch.arange(T + 1, 2 * T + 1)          # second copy
k_pos = q_pos - T + 1                            # token after the previous occurrence
for l, att in enumerate(out.attentions):
    scores[l] = att[0][:, q_pos, k_pos].mean(-1).numpy()

plt.figure(figsize=(6, 5))
plt.imshow(scores, cmap="Oranges", vmin=0, vmax=1); plt.colorbar(label="induction score")
plt.xlabel("head"); plt.ylabel("layer"); plt.xticks(range(12), range(1, 13)); plt.yticks(range(12), range(1, 13))
plt.title("Induction score of all 144 heads"); plt.show()
best = np.dstack(np.unravel_index(np.argsort(-scores.ravel())[:5], scores.shape))[0]
for l, h in best:
    print(f"layer {l + 1:2d}, head {h + 1:2d}: induction score {scores[l, h]:.3f}")
'''),
        code(r'''
logits = out.logits[0, :-1]
per_tok = F.cross_entropy(logits, ids[0, 1:], reduction="none").numpy()
plt.figure(figsize=(9, 3))
plt.plot(per_tok, color="#2E86AB"); plt.axvline(T, color="k", ls="--")
plt.text(T / 2, per_tok.max() * 0.9, "first copy:\nrandom, unpredictable", ha="center")
plt.text(1.5 * T, per_tok.max() * 0.9, "second copy:\ninduction heads copy it", ha="center")
plt.xlabel("position"); plt.ylabel("loss on next token"); plt.title("In-context learning on repeated random tokens"); plt.show()
print(f"mean loss, first copy {per_tok[:T].mean():.2f}   second copy {per_tok[T:].mean():.2f}")
'''),
        code(r'''
l, h = best[0]
att = out.attentions[l][0, h].numpy()
plt.figure(figsize=(5, 5)); plt.imshow(att, cmap="Oranges", vmin=0, vmax=1)
plt.title(f"layer {l + 1}, head {h + 1}: note the off-diagonal stripe"); plt.xlabel("key position"); plt.ylabel("query position"); plt.show()
'''),
        md(r"""
## 8 · The KV cache: size and speed
"""),
        code(r'''
def cache_tensors(pkv):
    if hasattr(pkv, "layers"):                     # transformers >= 4.5x
        return [(layer.keys, layer.values) for layer in pkv.layers]
    if hasattr(pkv, "key_cache"):
        return list(zip(pkv.key_cache, pkv.value_cache))
    return [tuple(x) for x in pkv]

ids = tok("The quick brown fox jumps over the lazy dog. " * 10, return_tensors="pt").input_ids
with torch.no_grad():
    pkv = model(ids, use_cache=True).past_key_values
kv = cache_tensors(pkv)
n_numbers = sum(k.numel() + v.numel() for k, v in kv)
print(f"{len(kv)} layers, key shape per layer {tuple(kv[0][0].shape)}  (batch, heads, tokens, d_head)")
print(f"numbers per token: {n_numbers // ids.shape[1]:,}  (hand: 2 x 12 x 768 = 18,432)")
print(f"bytes per token in float32 (this model): {n_numbers * 4 // ids.shape[1]:,};  in 16-bit: {n_numbers * 2 // ids.shape[1]:,}  (hand: 36,864)")
'''),
        code(r'''
ids = tok("Once upon a time", return_tensors="pt").input_ids
times = {}
for use_cache in (True, False):
    t0 = time.time()
    with torch.no_grad():
        model.generate(ids, max_new_tokens=150, do_sample=False, use_cache=use_cache, pad_token_id=tok.eos_token_id)
    times[use_cache] = time.time() - t0
print(f"150 tokens with KV cache: {times[True]:.2f}s   without: {times[False]:.2f}s   speed-up x{times[False] / times[True]:.1f}")
'''),
        md(r"""
## 9 · Decoding strategies, and a base model is not an assistant

The same model, the same prompt, four ways of choosing tokens ([Example 7](../09-example-7-from-predictor-to-chatgpt.md)):
"""),
        code(r'''
prompt = "In a shocking finding, scientists discovered a herd of unicorns living in"
ids = tok(prompt, return_tensors="pt").input_ids
settings = {"greedy": dict(do_sample=False),
            "T = 0.7, top-p = 0.9": dict(do_sample=True, temperature=0.7, top_p=0.9),
            "T = 1.0, top-k = 50": dict(do_sample=True, temperature=1.0, top_k=50),
            "T = 2.0 (no truncation)": dict(do_sample=True, temperature=2.0, top_k=0)}
for label, kw in settings.items():
    torch.manual_seed(1)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=60, pad_token_id=tok.eos_token_id, **kw)
    print(f"===== {label} =====\n{tok.decode(out[0][ids.shape[1]:])}\n")
'''),
        md(r"""
Greedy decoding tends to fall into **repetition loops**; very high temperature produces word salad. Moderate temperature with top-p is the usual compromise.

Now ask the base model a question the way you'd ask ChatGPT. It hasn't had supervised fine-tuning or RLHF ([Example 6](../08-example-6-training.md)), so it doesn't know it's supposed to *answer*. It just continues the text the way similar text on the internet continues:
"""),
        code(r'''
for prompt in ["What is the capital of France?",
               "User: What is the capital of France?\nAssistant:"]:
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
    print(f"===== prompt: {prompt!r} =====\n{tok.decode(out[0][ids.shape[1]:])}\n")
'''),
        md(r"""
A chat-style prompt helps a bit, because the internet contains some dialogues. But turning a base model into a reliable assistant takes the SFT and preference-training stages of [Example 6](../08-example-6-training.md), plus a model large enough to have stored the knowledge in the first place.

---
**Your turn:**

1. Try the logit lens and the ablation on another fact, e.g. *"The Great Wall is located in the country of"* (target `" China"`). Do the same layers matter?
2. Change `T` in section 7 to 20 and to 200. Do the same heads win?
3. Load `"openai-community/gpt2-medium"` and count its parameters. Does it match your answer to [Exercise 6](../12-exercises.md)?

[⬅ Back to the LLM lessons](../README.md)
"""),
    ]
    return name, cells


BUILDERS = [nb_from_scratch, nb_easy, nb_real_world]


def main():
    NB_DIR.mkdir(exist_ok=True)
    execute = "--execute" in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for build in BUILDERS:
        name, cells = build()
        if only and not any(o in name for o in only):
            continue
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata = {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "colab": {"provenance": [], "toc_visible": True},
        }
        path = NB_DIR / name
        if execute:
            from nbconvert.preprocessors import ExecutePreprocessor
            ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(
                nb, {"metadata": {"path": str(NB_DIR)}})
            for c in nb.cells:   # widget output can't render on GitHub, so drop it
                if "interactive" in c.metadata.get("tags", []):
                    c.outputs, c.execution_count = [], None
        nbf.write(nb, path)
        print("wrote", path.name, "(executed)" if execute else "")


if __name__ == "__main__":
    main()
