"""Generation time of the dense model in Hugging Face Transformers, a general-purpose library, to
compare with the same measurement in vLLM (run_latency.py). Qwen3-30B-A3B in bf16 (~61 GB) does not
fit a 55 GB budget, and Transformers' FP8 kernels need a newer GPU than the A100, so the MoE model is
timed only in vLLM."""
import argparse, os, sys, time
from uct.common import *
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-8b", choices=["qwen3-8b", "qwen3-4b"])
ap.add_argument("--out", required=True)
args = ap.parse_args()
outdir = os.path.join(args.out, "latency", args.model)
os.makedirs(outdir, exist_ok=True)
hf = MODELS[args.model]["hf"]
tok = AutoTokenizer.from_pretrained(hf)
model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.bfloat16, device_map="cuda").eval()
enc = tok(chat_prompt(tok, ARITHMETIC_PROMPT, False), return_tensors="pt").to("cuda")


def timed(kw, reps, warm=2):
    for _ in range(warm):
        model.generate(**enc, **kw)
    ts, n = [], []
    for _ in range(reps):
        torch.cuda.synchronize(); s = time.perf_counter()
        out = model.generate(**enc, **kw)
        torch.cuda.synchronize(); ts.append(time.perf_counter() - s)
        n.append(out.shape[1] - enc.input_ids.shape[1])
    return dict(mean_s=float(np.mean(ts)), sd_s=float(np.std(ts)), mean_out_tokens=float(np.mean(n)))


lat = {"model": args.model}
with torch.inference_mode():
    lat["natural_1plus1_batch1"] = timed(dict(do_sample=False, max_new_tokens=256), reps=10)
    r = timed(dict(do_sample=False, max_new_tokens=256, min_new_tokens=256), reps=5)
    r["ms_per_step"] = 1000 * r["mean_s"] / 256
    lat["decode256_batch1"] = r
record_versions(os.path.join(outdir, "versions_hf.json"))
with open(os.path.join(outdir, "latency_hf.json"), "w") as f:
    json.dump(lat, f, indent=2)
print(json.dumps(lat, indent=2))
