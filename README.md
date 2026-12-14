# The uniform compute tax: reasoning models overspend even on easy questions

Code and data for the PNAS Brief Report *The uniform compute tax: reasoning models overspend even on
easy questions* (Ayan Sengupta, Sudipto Ghosh, Samhruth Ananthanarayanan and Tanmoy Chakraborty).

Language models spend roughly the same computation on every token, and reasoning modes write long
traces even for trivial questions. The paper names this overhead the *uniform compute tax*, measures
it with three quantities (**floor**, **range** and **excess**) on 720 questions of independently
labeled difficulty, and tests two ingredients of a remedy, choosing depth once per request: an early
signal of difficulty in a model's hidden states, and shallow paths that still answer easy questions.

## What is where

| Paper | What it shows | Run with | Raw output | SI dataset |
|---|---|---|---|---|
| Fig. 1 | Cost, accuracy, range against token cap, and excess for Qwen3-4B, 8B and 30B-A3B on S1-Bench and MATH-500 | `notebooks/1_benchmark.ipynb` | `results/runs/` | S1 |
| Fig. 2A | Probes of Qwen3-8B's hidden states that predict whether a cheap configuration suffices | `notebooks/2_difficulty_probes.ipynb` | `results/probes/` | S2 |
| Fig. 2 B–C | Qwen3-8B with layers removed: accuracy and time | `notebooks/3_shallow_paths_and_latency.ipynb` | `results/shallow/` | S3 |
| Fig. 2D | Time of the same answer in Transformers and vLLM, dense and MoE | `notebooks/3_shallow_paths_and_latency.ipynb` | `results/latency/` | S3 |
| Figs. 1–2, Datasets S1–S3 | Built from the raw outputs | `notebooks/paper_figures.ipynb` | `figures/`, `data/` | |

```
src/uct/            experiment code (one module per step, run as python -m uct.<module>)
notebooks/          1–3: experiments (GPU); paper_figures: datasets and figures (CPU)
results/            raw outputs of the paper's runs, including full response texts
data/               Datasets S1–S3 of the SI Appendix (see data/README.md)
figures/            Figs. 1 and 2 as PDF and editable SVG
scripts/reproduce.sh  all experiments and figures, unattended
tests/              fast CPU checks
```

## Redraw the figures (no GPU)

```bash
git clone https://github.com/parmanu-lcs2/uniform-compute-tax
cd uniform-compute-tax
pip install -e .
jupyter notebook notebooks/paper_figures.ipynb     # or: jupyter nbconvert --execute --to notebook --inplace notebooks/paper_figures.ipynb
```

This rebuilds `data/` from `results/` and redraws `figures/`. It also prints the numbers quoted in
the paper.

## Rerun the experiments (GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[experiments,dev]"
pytest                                             # fast CPU checks
nohup bash scripts/reproduce.sh > reproduce.log 2>&1 &
```

or run notebooks 1 to 3 in order, then `paper_figures.ipynb`. The paper's runs used one NVIDIA A100
(80 GB) with a 55 GB memory budget (`UCT_GPU_GB`), vLLM 0.19.1, Transformers 5.5.4, PyTorch 2.10.0
and scikit-learn 1.9.1; each run records its versions in a `versions*.json` file next to its outputs.
Qwen3-30B-A3B runs from Qwen's FP8 checkpoint because its 16-bit weights do not fit 55 GB. Rough
times: benchmark 8–10 h, probes 3–4 h, shallow paths and latency 2–3 h. All runs use fixed seeds and
skip finished outputs, so an interrupted run can be restarted. Outputs go to `results/`; set
`UCT_RESULTS` to write elsewhere and keep the paper's outputs intact.

All models (Qwen3-4B, Qwen3-8B, Qwen3-8B-FP8, Qwen3-30B-A3B-FP8) and datasets (S1-Bench, MATH-500,
the MATH training set, WikiText-2) are public on the Hugging Face Hub; no API keys are needed. A
read-only `HF_TOKEN` in the environment gives faster downloads. Never write tokens into code or
notebooks.

## What each step does

- **`uct.run_bench`**: one model answers the 720 questions with seeds 0–2 in four configurations:
  reasoning off (limit 8,192 tokens), reasoning on (limit 32,768), and thinking budgets of 1,024 and
  4,096 tokens followed by a forced answer. Sampling follows Qwen's recommendations (0.6/0.95/20
  with reasoning, 0.7/0.8/20 without). MATH answers are checked with Math-Verify.
- **`uct.judge_s1`**: Qwen3-30B-A3B (reasoning off, greedy) grades S1-Bench answers against the
  reference answers, which are short sentences that string matching under-counts.
- **`uct.probe_labels`, `uct.probe_hidden`, `uct.probe_analysis`**: labels for 4,000 MATH training
  problems (does reasoning-off Qwen3-8B or Qwen3-4B answer correctly in at least three of four
  samples; how many thinking tokens does Qwen3-8B use), Qwen3-8B hidden states read before
  generation, and cross-validated linear probes with permuted-label controls, text-only baselines,
  within-level scores and leave-one-subject-out tests.
- **`uct.prune_and_time`, `uct.eval_pruned`**: rank Qwen3-8B's layers by block influence, remove the
  4, 8 or 12 least influential without retraining, and measure accuracy and time.
- **`uct.run_latency`, `uct.hf_latency`**: time the answer to "1 + 1" in vLLM and in Transformers.

## Notes on the stored outputs

- `results/` holds every generation of the paper's runs, with full texts, grades and versions. The
  Qwen3-8B hidden states used by the probes (about 1 GB) are not stored; `uct.probe_hidden`
  recreates them in about 15 minutes.
- Decoding timings were measured on a GPU shared with other jobs; repeated measurements of the same
  model differed by up to 14% (see SI Appendix).

## Citation

```bibtex
@article{sengupta2026uniform,
  title   = {The uniform compute tax: reasoning models overspend even on easy questions},
  author  = {Sengupta, Ayan and Ghosh, Sudipto and Ananthanarayanan, Samhruth and Chakraborty, Tanmoy},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2026},
  note    = {Brief Report, under review}
}
```

Code and data:

```bibtex
@software{sengupta2026uniform_code,
  title   = {uniform-compute-tax},
  author  = {Sengupta, Ayan and Ghosh, Sudipto and Ananthanarayanan, Samhruth and Chakraborty, Tanmoy},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/parmanu-lcs2/uniform-compute-tax}
}
```

When the paper is published, add its volume, number, pages and DOI to the first entry and remove the
note. `CITATION.cff` holds the same information for GitHub's "Cite this repository" button.

## License

MIT; see `LICENSE`. The Inter font in `notebooks/fonts/` is under the SIL Open Font License. Model
weights and datasets are downloaded from the Hugging Face Hub and remain under their own licenses.
