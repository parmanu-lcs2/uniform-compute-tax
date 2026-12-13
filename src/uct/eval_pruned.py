"""Answer quality and decoding speed of the full and shallower Qwen3-8B models in vLLM.
Reasoning off, greedy decoding, on S1-Bench (English) and MATH-500."""
import argparse, os, sys, time
from uct.common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="full, drop4, drop8, ...")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--path", default=None, help="local path of a shallower model; default: the full model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--gpu_gb", type=float, default=None, help="GPU memory budget in GB (default: env UCT_GPU_GB or 55)")
    args = ap.parse_args()

    outdir = os.path.join(args.out, "shallow", args.model)
    dst = os.path.join(outdir, f"quality_{args.name}.jsonl.gz")
    if os.path.exists(dst):
        print("exists", dst); sys.exit(0)
    reqs = pd.read_csv(os.path.join(args.out, "requests.csv"), keep_default_na=False)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.path or MODELS[args.model]["hf"], dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=gpu_fraction(args.gpu_gb), seed=0, enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    prompts = [chat_prompt(tok, p, False) for p in reqs.prompt]
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))
    rows = []
    for r, o in zip(reqs.itertuples(), outs):
        c = o.outputs[0]
        rows.append(dict(rid=r.rid, source=r.source, group=r.group, model=args.model, config=args.name, seed=0, gen_tokens=len(c.token_ids),
                         completed=c.finish_reason == "stop", correct_rule=grade(r.source, c.text, r.gold),
                         answer=c.text))
    write_jsonl_gz(dst, rows)
    d = pd.DataFrame(rows)
    print(f"{args.name}: {time.time()-t0:.0f}s")
    print(d.groupby("group").agg(acc=("correct_rule", "mean"), tokens=("gen_tokens", "mean"), done=("completed", "mean")))

    q = chat_prompt(tok, ARITHMETIC_PROMPT, False)
    lat = {}
    for bs in [1, 32]:
        sp = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
        for _ in range(3):
            llm.generate([q] * bs, sp, use_tqdm=False)
        ts = []
        for _ in range(10):
            s = time.perf_counter(); llm.generate([q] * bs, sp, use_tqdm=False); ts.append(time.perf_counter() - s)
        lat[f"batch{bs}_ms_per_step"] = 1000 * float(np.mean(ts)) / 256
    with open(os.path.join(outdir, f"latency_vllm_{args.name}.json"), "w") as f:
        json.dump(lat, f, indent=2)
    print(lat)


# vLLM may start worker processes with 'spawn', which re-imports this file:
# the guard keeps the workers from running the script again.
if __name__ == "__main__":
    main()
