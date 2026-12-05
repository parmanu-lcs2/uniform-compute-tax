"""Layer-wise linear probes (Fig. 2 A and B of the paper).

Two experiments:

``linear``  Ridge probes on the last prompt token of linear-equation prompts
            ("Solve for x: Ax + B = C. Answer: "), predicting the intermediate value
            C - B and the answer x; scored by held-out R^2.
``domain``  Logistic probes on mean-pooled activations separating Penn Treebank
            sentences from Alpaca instructions; scored by held-out accuracy.

Layer 0 is the embedding output. By default the split reproduces the paper (random
80/20 split, ``random_state=42``). Because the equation grid has only 684 distinct
prompts, many prompts recur; ``--dedup`` keeps identical prompts on the same side of
the split, which gives a stricter test.

Example::

    python -m uct.probes linear --model Qwen/Qwen3-8B --out results/probe_linear_qwen3-8b.csv
    python -m uct.probes domain --model Qwen/Qwen3-4B --out results/probe_domain_qwen3-4b.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import get_device, set_seed, write_csv

TEST_SIZE = 0.2
SPLIT_SEED = 42


# --------------------------------------------------------------------------- data
def linear_equation_prompts(n: int = 500, rng: np.random.Generator | None = None):
    """Draw n prompts with x in 1..9, A in 2..5, B in 1..19 and C = A*x + B.

    Returns (prompts, C - B, x).
    """
    rng = rng or np.random.default_rng()
    x = rng.integers(1, 10, size=n)
    a = rng.integers(2, 6, size=n)
    b = rng.integers(1, 20, size=n)
    c = a * x + b
    prompts = [f"Solve for x: {ai}x + {bi} = {ci}. Answer: " for ai, bi, ci in zip(a, b, c)]
    return prompts, (c - b).astype(float), x.astype(float)


def domain_texts(samples_per_class: int = 500):
    """First Penn Treebank training sentences longer than 20 characters (label 0) and first
    Alpaca instruction + input strings (label 1)."""
    from datasets import load_dataset

    ptb = load_dataset("ptb_text_only", "penn_treebank", split="train", trust_remote_code=True)
    ptb_texts = [r["sentence"] for r in ptb if len(r["sentence"]) > 20][:samples_per_class]
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    alpaca_texts = [f"{r['instruction']} {r['input']}" for r in alpaca][:samples_per_class]
    texts = ptb_texts + alpaca_texts
    labels = np.array([0] * len(ptb_texts) + [1] * len(alpaca_texts))
    return texts, labels


# ------------------------------------------------------------------ activations
def load_model(model_id: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def layer_activations(model, tokenizer, texts: list[str], device: torch.device,
                      pooling: str, batch_size: int = 16, max_length: int | None = None):
    """Return a list (one per layer, embeddings first) of arrays of shape (n, hidden).

    ``pooling='last'`` takes the last non-padding token; ``'mean'`` averages non-padding tokens.
    """
    n_layers = model.config.num_hidden_layers + 1
    per_layer: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length).to(device)
        hidden = model(**enc, output_hidden_states=True).hidden_states
        mask = enc.attention_mask
        last = mask.sum(dim=1) - 1
        for layer, h in enumerate(hidden):
            if pooling == "last":
                vecs = h[torch.arange(h.shape[0], device=h.device), last]
            elif pooling == "mean":
                m = mask.unsqueeze(-1).to(h.dtype)
                vecs = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            else:
                raise ValueError(f"Unknown pooling: {pooling}")
            per_layer[layer].append(vecs.float().cpu().numpy())
    return [np.concatenate(v) for v in per_layer]


# ------------------------------------------------------------------------ split
def split_indices(n: int, groups: list[str] | None = None, dedup: bool = False):
    """Train/test indices: the paper's random split, or a group split keeping duplicates together."""
    idx = np.arange(n)
    if dedup:
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SPLIT_SEED)
        train, test = next(gss.split(idx, groups=groups))
        return train, test
    train, test = train_test_split(idx, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    return train, test


# ----------------------------------------------------------------------- probes
def run_linear(model_id: str, n: int, seed: int | None, dedup: bool, device: torch.device) -> list[dict]:
    rng = np.random.default_rng(seed)
    prompts, y_sub, y_x = linear_equation_prompts(n, rng)
    model, tokenizer = load_model(model_id, device)
    layers = layer_activations(model, tokenizer, prompts, device, pooling="last")
    train, test = split_indices(len(prompts), groups=prompts, dedup=dedup)
    rows = []
    for layer, X in enumerate(layers):
        for target, y in (("C_minus_B", y_sub), ("x", y_x)):
            probe = Ridge(alpha=1.0).fit(X[train], y[train])
            r2 = probe.score(X[test], y[test])
            rows.append({"probe": "linear_equation", "model": model_id, "target_or_task": target,
                         "metric": "R2_heldout", "layer": layer, "value": round(float(r2), 4)})
        print(f"layer {layer:02d}  R2(C-B)={rows[-2]['value']:.2f}  R2(x)={rows[-1]['value']:.2f}")
    return rows


def run_domain(model_id: str, samples_per_class: int, device: torch.device) -> list[dict]:
    texts, labels = domain_texts(samples_per_class)
    model, tokenizer = load_model(model_id, device)
    layers = layer_activations(model, tokenizer, texts, device, pooling="mean", max_length=64)
    train, test = split_indices(len(texts))
    rows = []
    for layer, X in enumerate(layers):
        clf = LogisticRegression(max_iter=1000).fit(X[train], labels[train])
        acc = clf.score(X[test], labels[test])
        rows.append({"probe": "domain", "model": model_id, "target_or_task": "PTB_vs_Alpaca",
                     "metric": "accuracy_heldout", "layer": layer, "value": round(float(acc), 4)})
        print(f"layer {layer:02d}  accuracy={acc:.2f}")
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="experiment", required=True)

    lin = sub.add_parser("linear", help="Linear-equation probes (Fig. 2A).")
    lin.add_argument("--model", required=True, help="e.g. Qwen/Qwen3-8B or Qwen/Qwen2.5-7B-Instruct")
    lin.add_argument("--n", type=int, default=500)
    lin.add_argument("--seed", type=int, default=None, help="Seed for drawing equations (paper: unseeded).")
    lin.add_argument("--dedup", action="store_true", help="Keep identical prompts on one side of the split.")

    dom = sub.add_parser("domain", help="PTB vs. Alpaca probes (Fig. 2B).")
    dom.add_argument("--model", required=True, help="e.g. Qwen/Qwen3-8B or Qwen/Qwen3-4B")
    dom.add_argument("--samples-per-class", type=int, default=500)

    for p in (lin, dom):
        p.add_argument("--device", default=None)
        p.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    device = get_device(args.device)
    if args.experiment == "linear":
        set_seed(args.seed)
        rows = run_linear(args.model, args.n, args.seed, args.dedup, device)
    else:
        rows = run_domain(args.model, args.samples_per_class, device)
    write_csv(rows, args.out)


if __name__ == "__main__":
    main()
