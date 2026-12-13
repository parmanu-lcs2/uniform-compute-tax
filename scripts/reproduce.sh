#!/bin/bash
# Run every GPU experiment of the paper, then rebuild the datasets and figures.
# Usage, from the repository root:   nohup bash scripts/reproduce.sh > reproduce.log 2>&1 &
# Settings: CUDA_VISIBLE_DEVICES (default 0), UCT_GPU_GB (GPU memory budget in GB, default 55),
#           UCT_RESULTS (output folder, default results/), UCT_SCRATCH (shallower models, default pruned/).
# Finished outputs are skipped, so the script can be rerun after an interruption.
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export UCT_GPU_GB=${UCT_GPU_GB:-55}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
R=${UCT_RESULTS:-$PWD/results}
P=$R/probes
PRUNED=${UCT_SCRATCH:-$PWD/pruned}
mkdir -p "$R" "$P"

python - <<PY
import os, pandas as pd
from uct.common import build_benchmark_requests, build_math_train
r, p = "$R", "$P"
if not os.path.exists(f"{r}/requests.csv"):
    build_benchmark_requests().to_csv(f"{r}/requests.csv", index=False)
if not os.path.exists(f"{p}/probe_items.csv"):
    build_math_train(n=4000, seed=0).to_csv(f"{p}/probe_items.csv", index=False)
PY

# 1. Benchmark (Fig. 1, Dataset S1)
for m in qwen3-4b qwen3-8b qwen3-30b-a3b; do python -m uct.run_bench --model $m --out "$R"; done
python -m uct.judge_s1 --out "$R"

# 2. Difficulty probes (Fig. 2A, Dataset S2)
python -m uct.probe_labels --model qwen3-8b --out "$P"
python -m uct.probe_labels --model qwen3-4b --out "$P" --on_subset 0
python -m uct.probe_hidden --model qwen3-8b --out "$P"
python -m uct.probe_analysis --probes "$P"

# 3. Shallow paths and serving latency (Fig. 2 B-D, Dataset S3)
python -m uct.prune_and_time --model qwen3-8b --out "$R" --drops 4 8 12 --save_dir "$PRUNED"
python -m uct.eval_pruned --name full --out "$R"
for k in 4 8 12; do python -m uct.eval_pruned --name drop$k --path "$PRUNED/qwen3-8b-drop$k" --out "$R"; done
python -m uct.judge_s1 --out "$R" --files "shallow/*/quality_*.jsonl.gz"
for m in qwen3-8b qwen3-8b-fp8 qwen3-30b-a3b; do python -m uct.run_latency --model $m --out "$R"; done
python -m uct.hf_latency --model qwen3-8b --out "$R"

# 4. Datasets S1-S3 and Figs. 1-2 (CPU)
jupyter nbconvert --to notebook --execute --inplace notebooks/paper_figures.ipynb
