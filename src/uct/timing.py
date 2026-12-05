"""Forward-pass timing of shallow experts against a 12-layer model (Fig. 2C of the paper).

Each model is an embedding, a stack of post-layer-norm transformer blocks (width 256,
4 heads, feed-forward width 1,024) and an output head over the GPT-2 vocabulary. The
time of a forward pass does not depend on the weights, so randomly initialised models
are timed. Each model runs ``warmup`` untimed and ``runs`` timed forward passes on a
batch of random token IDs; the GPU is synchronised before each clock reading.

Paper setting (NVIDIA A100): batch 32, 256 tokens, 10 warm-up and 100 timed runs.

Example::

    python -m uct.timing --out results/timing.csv
    python -m uct.timing --batch-size 1 --warmup 5 --runs 50 --out results/timing_b1.csv
"""

from __future__ import annotations

import argparse
import statistics

import torch
from torch import nn

from .utils import Timer, get_device, set_seed, write_csv

GPT2_VOCAB = 50257
D_MODEL = 256
N_HEADS = 4


class TransformerBlock(nn.Module):
    """Post-layer-norm block: self-attention and a 4x feed-forward layer, each with a residual."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = None
        if self.causal:
            n = x.shape[1]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), diagonal=1)
        x = self.ln1(x + self.attn(x, x, x, attn_mask=mask, need_weights=False)[0])
        return self.ln2(x + self.ffn(x))


class StackModel(nn.Module):
    """Embedding, ``depth`` transformer blocks and an output head."""

    def __init__(self, depth: int, vocab_size: int = GPT2_VOCAB, d_model: int = D_MODEL,
                 n_heads: int = N_HEADS, causal: bool = False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, causal) for _ in range(depth)])
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


@torch.no_grad()
def time_forward(model: nn.Module, tokens: torch.Tensor, warmup: int, runs: int,
                 device: torch.device) -> list[float]:
    """Return per-run forward-pass times in milliseconds."""
    model.eval()
    for _ in range(warmup):
        model(tokens)
    times = []
    for _ in range(runs):
        with Timer(device) as t:
            model(tokens)
        times.append(t.seconds * 1000)
    return times


def run(depths: list[int], baseline_depth: int, batch_size: int, seq_len: int, warmup: int,
        runs: int, causal: bool, device: torch.device, seed: int) -> list[dict]:
    set_seed(seed)
    tokens = torch.randint(0, GPT2_VOCAB, (batch_size, seq_len), device=device)
    results = {}
    for depth in sorted(set(depths + [baseline_depth])):
        model = StackModel(depth, causal=causal).to(device)
        ms = time_forward(model, tokens, warmup, runs, device)
        results[depth] = (statistics.mean(ms), statistics.stdev(ms) if len(ms) > 1 else 0.0)
        print(f"{depth:>2} layers: {results[depth][0]:.3f} +/- {results[depth][1]:.3f} ms")
        del model

    base_ms = results[baseline_depth][0]
    setting = (f"{device.type}, batch {batch_size}, seq {seq_len}, "
               f"{warmup} warm-up + {runs} timed runs, causal={causal}")
    rows = []
    for depth in depths:
        mean, sd = results[depth]
        speedup = base_ms / mean
        predicted = baseline_depth / depth
        rows.append({
            "setting": setting, "expert_layers": depth,
            "expert_ms_mean": round(mean, 4), "expert_ms_sd": round(sd, 4),
            "dense12_ms_mean": round(base_ms, 4), "measured_speedup": round(speedup, 3),
            "layer_count_prediction": round(predicted, 3),
            "share_of_prediction": round(speedup / predicted, 3),
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--depths", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--baseline-depth", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--causal", action="store_true",
                        help="Apply a causal attention mask (the paper's timings used unmasked attention).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="results/timing.csv")
    args = parser.parse_args(argv)

    rows = run(args.depths, args.baseline_depth, args.batch_size, args.seq_len, args.warmup,
               args.runs, args.causal, get_device(args.device), args.seed)
    write_csv(rows, args.out)


if __name__ == "__main__":
    main()
