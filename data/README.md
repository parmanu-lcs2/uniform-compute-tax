# Datasets S1–S3

The supporting datasets of the SI Appendix, built from `results/` by `notebooks/paper_figures.ipynb`.
All plotted values in the paper come from these files.

## Dataset S1: `dataset_S1_benchmark.csv` (Fig. 1)

One row per generation: 720 questions × 3 models × 4 configurations × 3 seeds = 25,920 rows.

| Column | Meaning |
|---|---|
| `model` | `qwen3-4b`, `qwen3-8b` or `qwen3-30b-a3b` |
| `config` | `off` (reasoning off), `on` (reasoning on), `budget1024`, `budget4096` (thinking budget in tokens) |
| `seed` | 0, 1 or 2 |
| `rid` | question identifier: `s1_<ID>` for S1-Bench, `m500_<index>` for MATH-500 |
| `source` | `s1bench` or `math500` |
| `group` | `S1` (S1-Bench) or `L1`–`L5` (MATH difficulty level) |
| `prompt_tokens`, `gen_tokens`, `think_tokens` | tokens in the prompt, generated in total (reasoning included), and in the reasoning part |
| `completed` | the run ended on its own rather than at the token limit |
| `budget_hit` | the thinking budget was reached (budget configurations only) |
| `correct_rule` | grade by Math-Verify (MATH) or string matching (S1-Bench) |
| `correct_judge` | grade by Qwen3-30B-A3B (S1-Bench only) |
| `correct` | grade used in the paper: the judge's for S1-Bench, Math-Verify's for MATH |
| `weights` | `bf16`, or `fp8` for Qwen3-30B-A3B |

## Dataset S2: `dataset_S2_difficulty_probes.csv`, `dataset_S2_leave_subject_out.csv` (Fig. 2A)

`dataset_S2_difficulty_probes.csv`: one row per target, pooling (`last` prompt token or `mean` over
prompt tokens) and predictor (`layer <k>`, or a baseline: `prompt length`, `MATH level`,
`MATH level + subject`, `TF-IDF of the problem text`). `score` is the 5-fold cross-validated AUROC
(binary targets) or Spearman correlation (`log thinking tokens`), as named in `metric`; `control` is
the same probe trained on permuted labels and `selectivity` = `score` − `control`; `within_L1` to
`within_L5` score the out-of-fold predictions within one MATH level.

`dataset_S2_leave_subject_out.csv`: the best layer's probe trained on six MATH subjects and scored on
the seventh (`held_out_subject`).

## Dataset S3: `dataset_S3_shallow_quality.csv`, `dataset_S3_timing.csv` (Fig. 2 B–D)

`dataset_S3_shallow_quality.csv`: one row per question and Qwen3-8B variant: `config` (`full`, or
`drop4`, `drop8`, `drop12` layers removed), `n_layers`, and the same grade columns as Dataset S1
(reasoning off, greedy, one run).

`dataset_S3_timing.csv`: one row per timing. `experiment` is one of
`forward_32x256_transformers` (forward pass of 32 sequences of 256 tokens; configs `full`, `drop*`
and `router<k>` = the first k layers only), `decode_step_batch1` / `decode_step_batch32` (vLLM,
milliseconds per decoding step), and the vLLM or Transformers latency measurements
`natural_1plus1_batch1_s` (the answer to "1 + 1"), `decode256_batch*_s` / `_ms_per_step` and
`prefill_32x256_s`. `value` and `sd` are the mean and standard deviation in `unit`.
