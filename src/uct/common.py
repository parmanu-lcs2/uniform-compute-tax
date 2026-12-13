"""Shared settings and helpers: models, sampling, prompts, grading, data loading and file I/O."""
import gzip, json, os, platform, re, subprocess, sys

import numpy as np
import pandas as pd

# Qwen3-30B-A3B in bf16 needs ~61 GB for weights alone, so on a 55 GB budget it runs from Qwen's
# official FP8 checkpoint (~31 GB; on an A100, vLLM runs FP8 weights with 16-bit activations).
# Set UCT_MOE_CHECKPOINT=Qwen/Qwen3-30B-A3B-GPTQ-Int4 if your vLLM build cannot run FP8 MoE on Ampere.
MODELS = {
    "qwen3-4b": {"hf": "Qwen/Qwen3-4B", "active_params": 4.0e9, "layers": 36, "weights": "bf16"},
    "qwen3-8b": {"hf": "Qwen/Qwen3-8B", "active_params": 8.2e9, "layers": 36, "weights": "bf16"},
    "qwen3-30b-a3b": {"hf": os.environ.get("UCT_MOE_CHECKPOINT", "Qwen/Qwen3-30B-A3B-FP8"),
                      "active_params": 3.3e9, "layers": 48, "weights": "fp8"},
    # used only for the latency comparison at equal weight precision
    "qwen3-8b-fp8": {"hf": "Qwen/Qwen3-8B-FP8", "active_params": 8.2e9, "layers": 36, "weights": "fp8"},
}
BENCH_MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b-a3b"]


def gpu_fraction(budget_gb=None, margin_gb=1.5):
    """vLLM's gpu_memory_utilization is a fraction of the card's TOTAL memory. Convert a budget in GB
    (default: env UCT_GPU_GB, else 55) to that fraction, never asking for more than is free now.
    Uses nvidia-smi so that this process does not initialise CUDA."""
    budget_gb = float(budget_gb or os.environ.get("UCT_GPU_GB", 55))
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    out = subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=memory.total,memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    total_mib, free_mib = [float(x) for x in out.strip().split(",")]
    use_gb = min(budget_gb, free_mib / 1024 - margin_gb)
    frac = round(use_gb * 1024 / total_mib, 3)
    print(f"[gpu] total {total_mib/1024:.1f} GiB, free {free_mib/1024:.1f} GiB -> using {use_gb:.1f} GiB "
          f"(gpu_memory_utilization={frac})", flush=True)
    if use_gb < 20:
        raise SystemExit("Less than 20 GiB of GPU memory free; stop other jobs on this GPU first.")
    return frac

# Sampling settings recommended on the Qwen3 model cards.
SAMPLING = {
    "on": dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0),
    "off": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0),
}

MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
# Text Qwen suggests appending when a thinking budget runs out.
EARLY_STOP_TEXT = ("\n\nConsidering the limited time by the user, I have to give the solution "
                   "based on the thinking directly now.\n</think>\n\n")

# Prompt used for the latency measurements (a 15-token answer with reasoning off).
ARITHMETIC_PROMPT = "What is 1 + 1 in decimal arithmetic?"


# ----------------------------------------------------------------- prompts
def chat_prompt(tok, question, thinking):
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)


def split_on_think_end(token_ids, think_end_id):
    """Return (n_thinking_tokens, answer_token_ids). If no </think>, all tokens are thinking."""
    ids = list(token_ids)
    if think_end_id in ids:
        k = len(ids) - 1 - ids[::-1].index(think_end_id)
        return k + 1, ids[k + 1:]
    return len(ids), []


# ----------------------------------------------------------------- grading
def last_boxed(s):
    if not s:
        return None
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def norm_str(s):
    s = str(s).lower()
    s = re.sub(r"[*`\"'“”‘’$]", " ", s)
    s = s.replace("\\text{", " ").replace("\\(", " ").replace("\\)", " ")
    return " ".join(s.split()).strip(" .,!?:;")


def _mv_equal(gold, pred):
    from math_verify import parse, verify
    try:
        return bool(verify(parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return False


def grade_math(answer_text, gold):
    pred = last_boxed(answer_text)
    if pred is None:
        return False
    if norm_str(pred) == norm_str(gold):
        return True
    return _mv_equal(str(gold), pred)


_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def grade_s1(answer_text, gold):
    """Approximate grader for S1-Bench short answers: gold string or number present in the answer."""
    a, g = norm_str(answer_text), norm_str(gold)
    if not a or not g:
        return False
    boxed = last_boxed(answer_text)
    if boxed is not None and (norm_str(boxed) == g or _mv_equal(str(gold), boxed)):
        return True
    pattern = r"(?<![\w.])" + re.escape(g) + r"(?![\w]|\.\d)"
    if re.search(pattern, a):
        return True
    if _NUM.match(g):  # numeric gold: compare with every number in the answer's last 300 characters
        for tok in re.findall(r"-?\d+(?:\.\d+)?", a[-300:]):
            try:
                if abs(float(tok) - float(g)) < 1e-9:
                    return True
            except ValueError:
                pass
    return False


def grade(source, answer_text, gold):
    if source == "s1bench":
        return grade_s1(answer_text, gold)
    return grade_math(answer_text, gold)


# ----------------------------------------------------------------- io
def write_jsonl_gz(path, rows):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def record_versions(path, extra=None):
    info = {"python": platform.python_version()}
    for mod in ["torch", "transformers", "vllm", "sklearn", "datasets", "math_verify", "numpy"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            info[mod] = None
    try:
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip()
    except Exception:
        info["gpu"] = None
    if extra:
        info.update(extra)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    return info


# ----------------------------------------------------------------- data
def build_benchmark_requests():
    """S1-Bench (English) as the easy set and MATH-500 (levels 1-5) as the graded set."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    s1 = pd.read_csv(hf_hub_download("WYRipple/S1-Bench", "S1-Bench.csv", repo_type="dataset"))
    s1 = s1[s1.language == "en"]
    rows = [dict(rid=f"s1_{r.ID}", source="s1bench", group="S1", level=0, subject=r.sub_category,
                 question=r.question, gold=str(r.answer), prompt=r.question) for r in s1.itertuples()]
    m5 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for i, r in enumerate(m5):
        rows.append(dict(rid=f"m500_{i:03d}", source="math500", group=f"L{int(r['level'])}",
                         level=int(r["level"]), subject=r["subject"], question=r["problem"],
                         gold=r["answer"], prompt=r["problem"] + MATH_SUFFIX))
    return pd.DataFrame(rows)


def build_math_train(n=None, seed=0):
    """MATH training split (all 7 subjects), deduplicated, gold answers taken from the solutions."""
    from datasets import load_dataset
    subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]
    rows = []
    for s in subjects:
        for r in load_dataset("EleutherAI/hendrycks_math", s, split="train"):
            gold = last_boxed(r["solution"])
            lvl = re.findall(r"\d", str(r["level"]))
            if gold is None or not lvl:
                continue
            rows.append(dict(source="math_train", subject=s, level=int(lvl[0]), question=r["problem"], gold=gold))
    df = pd.DataFrame(rows)
    df["key"] = df.question.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates("key").drop(columns="key").reset_index(drop=True)
    if n is not None and n < len(df):
        df = (df.groupby("level", group_keys=False)
                .apply(lambda g: g.sample(frac=n / len(df), random_state=seed)))
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["rid"] = [f"mt_{i:05d}" for i in range(len(df))]
    df["prompt"] = df.question + MATH_SUFFIX
    return df
