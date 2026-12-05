# Data

`paper/` holds the values plotted in the paper. They are the supporting datasets of the
SI Appendix, under the same file names.

## Dataset S1: `paper/dataset_S1_pilot.csv` (Fig. 1)

One row per pilot run (16 rows: 2 models x 2 reasoning modes x 4 prompts, one sampled run each).

| Column | Meaning |
|---|---|
| `model` | `Dense` or `MoE` |
| `checkpoint` | Hugging Face model ID (`Qwen/Qwen3-8B`, `Qwen/Qwen3-30B-A3B`) |
| `reasoning_mode` | `off` or `on` (`enable_thinking` in the chat template) |
| `prompt_id` | `math_direct`, `math_verbose`, `gravity` or `derivation` |
| `prompt` | Prompt text, verbatim |
| `new_tokens` | Generated tokens, including reasoning tokens |
| `wall_clock_s` | Wall-clock time of the generation call, seconds |
| `stopped_by` | `end_of_sequence` or `token_cap` (1,024 new tokens) |

## Dataset S2: `paper/dataset_S2_probes.csv` (Fig. 2 A and B)

One row per model, probe target and layer. Layer 0 is the embedding output. Values are held-out
scores on a random 20% split, as printed by the original probing notebook (two decimals).

| Column | Meaning |
|---|---|
| `probe` | `linear_equation` or `domain` |
| `model` | `Qwen3-8B`, `Qwen2.5-7B-Instruct`, `Qwen2.5-3B-Instruct` (linear equations; the 3B run is reported in the SI, not plotted) or `Qwen3-8B`, `Qwen3-4B` (domain) |
| `target_or_task` | `C_minus_B` or `x` (linear equations); `PTB_vs_Alpaca` (domain) |
| `metric` | `R2_heldout` or `accuracy_heldout` |
| `layer` | Layer index |
| `value` | Score |

## Dataset S3: `paper/dataset_S3_timing.csv` (Fig. 2C)

One row per expert depth and timing setting. The first three rows are the measurements plotted
in the paper (A100, batch 32, 256 tokens, 10 warm-up and 100 timed runs); the last three are a
batch-1 check from the training notebook, whose times were printed to 0.1 ms.

| Column | Meaning |
|---|---|
| `setting` | Hardware and timing protocol |
| `expert_layers` | Number of transformer blocks in the expert (3, 4 or 5) |
| `expert_ms_mean`, `expert_ms_sd` | Mean and standard deviation of forward-pass time, ms |
| `dense12_ms_mean` | Mean forward-pass time of the 12-layer model, ms |
| `measured_speedup` | `dense12_ms_mean / expert_ms_mean` |
| `layer_count_prediction` | `12 / expert_layers` |
| `share_of_prediction` | `measured_speedup / layer_count_prediction` |

The experiment scripts in `src/uct/` write files with the same columns to `results/`
(`uct.pilot` writes `checkpoint` and `run` columns instead of `model`; the figure notebook
accepts both).
