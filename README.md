# Reasoning language models pay a uniform compute tax on easy questions

Code and data for the PNAS Brief Report *Reasoning language models pay a uniform compute
tax on easy questions* (Sengupta, Ghosh, Ananthanarayanan and Chakraborty). The repository
contains exactly the experiments shown in the paper:

| Paper | What it shows | Code | Output |
|---|---|---|---|
| Fig. 1 | Tokens and time for four prompts, reasoning off and on | `src/uct/pilot.py` | `results/pilot.csv` |
| Fig. 2A | Linear-equation probes ($C-B$ and $x$), held-out $R^2$ per layer | `src/uct/probes.py linear` | `results/probe_linear_*.csv` |
| Fig. 2B | Penn Treebank vs. Alpaca probes, held-out accuracy per layer | `src/uct/probes.py domain` | `results/probe_domain_*.csv` |
| Fig. 2C | Forward-pass speed-up of 3-, 4- and 5-layer models over 12 layers | `src/uct/timing.py` | `results/timing.csv` |
| Figs. 1–2 | Drawing the figures | `notebooks/pnas_figures.ipynb` (same code: `pnas_figures.py`) | `figures/fig1_pilot.*`, `figures/fig2_signals_hardware.*` |

`data/paper/` holds the values plotted in the paper, the supporting datasets of the SI Appendix
under the same file names, so the figures can be redrawn without a GPU:

| SI dataset | File | Used in |
|---|---|---|
| Dataset S1 | `data/paper/dataset_S1_pilot.csv` | Fig. 1 |
| Dataset S2 | `data/paper/dataset_S2_probes.csv` | Fig. 2 A and B |
| Dataset S3 | `data/paper/dataset_S3_timing.csv` | Fig. 2C |

Column definitions are in `data/README.md`.

## Install

```bash
git clone <repository-url> uniform-compute-tax
cd uniform-compute-tax
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest            # fast CPU checks; no downloads
```

Python 3.10 or later. `datasets` is pinned below 4.0 because the Penn Treebank loader is a
dataset script. Gated or rate-limited downloads may need a Hugging Face token, read from the
`HF_TOKEN` environment variable; never write tokens or API keys into the code or notebooks.

## Reproduce the paper

```bash
# Fig. 1: pilot (needs a GPU with enough memory for Qwen3-30B-A3B)
python -m uct.pilot --out results/pilot.csv

# Fig. 2A: linear-equation probes
python -m uct.probes linear --model Qwen/Qwen3-8B             --out results/probe_linear_qwen3-8b.csv
python -m uct.probes linear --model Qwen/Qwen2.5-7B-Instruct  --out results/probe_linear_qwen2.5-7b.csv
python -m uct.probes linear --model Qwen/Qwen2.5-3B-Instruct  --out results/probe_linear_qwen2.5-3b.csv  # SI only

# Fig. 2B: Penn Treebank vs. Alpaca probes
python -m uct.probes domain --model Qwen/Qwen3-8B --out results/probe_domain_qwen3-8b.csv
python -m uct.probes domain --model Qwen/Qwen3-4B --out results/probe_domain_qwen3-4b.csv

# Fig. 2C: forward-pass timing (paper: NVIDIA A100, batch 32, 256 tokens, 10 + 100 runs)
python -m uct.timing --out results/timing.csv
```

To plot new results, combine the probe files into `results/probes.csv`, which matches the
format of Dataset S2
(`python -c "import pandas as pd, glob; pd.concat(map(pd.read_csv, sorted(glob.glob('results/probe_*.csv')))).to_csv('results/probes.csv', index=False)"`),
set `DATA_DIR = Path("../results")` in the first cell of `notebooks/pnas_figures.ipynb`, and run it
from the `notebooks/` folder.

## What each experiment does

**Pilot (`uct.pilot`).** Sends four prompts, verbatim from the paper, to Qwen3-8B (dense) and
Qwen3-30B-A3B (mixture of experts) as single user turns through the chat template, with
reasoning switched by `enable_thinking` and no system prompt. Decoding uses the settings
shipped in the checkpoints' `generation_config.json`: sampling with temperature 0.6, top-p
0.95, top-k 20, and a 1,024-token cap. It records new tokens (including reasoning tokens),
wall-clock time of the `generate` call with the GPU synchronised, and whether the run ended
on an end-of-sequence token or at the cap. Full responses are saved alongside the CSV for
grading.

**Probes (`uct.probes`).** `linear` draws 500 prompts `Solve for x: {A}x + {B} = {C}. Answer: `
with x in 1–9, A in 2–5 and B in 1–19, takes the hidden state of the last prompt token at
every layer (layer 0 is the embedding output), and fits ridge regressions (alpha = 1) to
$C-B$ and to $x$. `domain` takes the first 500 Penn Treebank training sentences longer than
20 characters and the first 500 Alpaca instruction + input strings, mean-pools hidden states
over at most 64 tokens, and fits a logistic regression per layer. Both use a random 80/20
split with `random_state=42`.

**Timing (`uct.timing`).** Times forward passes of an embedding, *n* post-layer-norm
transformer blocks (width 256, 4 heads, feed-forward width 1,024) and an output head over
the GPT-2 vocabulary, for n = 3, 4, 5 and 12. Weights are random because the time of a
forward pass does not depend on them. Reported speed-up is the ratio of mean times; the
layer-count prediction is 12/n.

## Differences from the original runs

The code reproduces the paper's protocol, with four changes that make runs repeatable:

- The original runs were unseeded. `--seed` is optional, so the default still matches the paper.
- Sampling settings are passed explicitly. They equal the checkpoint defaults used in the paper.
- Timers synchronise the GPU before and after each measurement.
- `uct.probes linear --dedup` keeps identical prompts on one side of the split. The grid allows
  only 684 distinct equations, so the paper's random split (the default here) puts some
  prompts in both training and test sets, and its $R^2$ values are optimistic.

Timing uses unmasked attention, as in the paper's measurements; add `--causal` to apply a
causal mask.

## Limitations

These are small pilots. Fig. 1 rests on one sampled run per prompt with a short cap, and only
the arithmetic answers were graded. The probes identify tasks, not the difficulty of
individual requests, and the Penn Treebank and Alpaca texts are separable from their
embeddings alone. The timings are isolated forward passes of small models, not end-to-end
generation or production serving. See the SI Appendix for details.

## Citation

If you use this code or data, please cite the paper:

```bibtex
@article{sengupta2026uniform,
  title   = {Reasoning language models pay a uniform compute tax on easy questions},
  author  = {Sengupta, Ayan and Ghosh, Sudipto and Ananthanarayanan, Samhruth and Chakraborty, Tanmoy},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2026},
  note    = {Brief Report, under review}
}
```

To cite the code itself:

```bibtex
@software{sengupta2026uniform_code,
  title   = {uniform-compute-tax: Code and data for ``Reasoning language models pay a uniform compute tax on easy questions''},
  author  = {Sengupta, Ayan and Ghosh, Sudipto and Ananthanarayanan, Samhruth and Chakraborty, Tanmoy},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/<owner>/uniform-compute-tax}
}
```

When the paper is published, add its `volume`, `number`, `pages` (article number) and `doi`
to the first entry, remove the `note`, and replace `<owner>` in the second entry with the
GitHub account that hosts this repository. `CITATION.cff` holds the same information for
GitHub's "Cite this repository" button.

## License

MIT; see `LICENSE`. Model weights and datasets are downloaded from the Hugging Face Hub and
remain under their own licenses.
