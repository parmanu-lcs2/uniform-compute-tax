"""Time generation in vLLM, an optimized serving engine: the natural answer to "1 + 1" (batch 1),
256 forced decoding steps (batch 1 and 32), and a prefill of 32 x 256 tokens. Used for the
dense-versus-MoE comparison at equal weight precision."""
import argparse, os, sys, time
from uct.common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu_gb", type=float, default=None, help="GPU memory budget in GB (default: env UCT_GPU_GB or 55)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    m = MODELS[args.model]
    llm = LLM(model=m["hf"], dtype="bfloat16", max_model_len=40960, gpu_memory_utilization=gpu_fraction(args.gpu_gb), seed=0,
              enable_prefix_caching=False)  # caching would hide prefill cost in the timings
    tok = llm.get_tokenizer()
    outdir = os.path.join(args.out, "latency", args.model)
    os.makedirs(outdir, exist_ok=True)
    record_versions(os.path.join(outdir, "versions.json"), {"model": m["hf"]})

    def timed(prompts, sp, reps, warm=3):
        for _ in range(warm):
            llm.generate(prompts, sp, use_tqdm=False)
        ts, toks = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            ts.append(time.perf_counter() - t0)
            toks.append(sum(len(o.outputs[0].token_ids) for o in outs))
        return dict(mean_s=float(np.mean(ts)), sd_s=float(np.std(ts)), mean_out_tokens=float(np.mean(toks)))

    lat = {"model": args.model}
    q = chat_prompt(tok, ARITHMETIC_PROMPT, False)
    lat["natural_1plus1_batch1"] = timed([q], SamplingParams(temperature=0.0, max_tokens=256), reps=20)
    for bs in [1, 32]:
        r = timed([q] * bs, SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True), reps=10)
        r["ms_per_step"] = 1000 * r["mean_s"] / 256
        lat[f"decode256_batch{bs}"] = r
    ids = np.random.default_rng(0).integers(1000, 30000, size=(32, 256)).tolist()
    from vllm.inputs import TokensPrompt
    pre = [TokensPrompt(prompt_token_ids=x) for x in ids]
    lat["prefill_32x256"] = timed(pre, SamplingParams(temperature=0.0, max_tokens=1), reps=20)
    with open(os.path.join(outdir, "latency_vllm.json"), "w") as f:
        json.dump(lat, f, indent=2)
    print(json.dumps(lat, indent=2))


# vLLM may start worker processes with 'spawn', which re-imports this file:
# the guard keeps the workers from running the script again.
if __name__ == "__main__":
    main()
