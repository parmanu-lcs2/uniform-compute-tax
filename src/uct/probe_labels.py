"""Difficulty labels for MATH training problems, used as targets for the difficulty probes.

For each problem: pass rate of the model with reasoning off (n samples), which says whether the
cheap configuration suffices; and, for a subset, the number of thinking tokens with reasoning on."""
import argparse, os, sys, time
from uct.common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_off", type=int, default=4)
    ap.add_argument("--cap_off", type=int, default=4096)
    ap.add_argument("--on_subset", type=int, default=1500, help="0 to skip reasoning-on runs")
    ap.add_argument("--cap_on", type=int, default=16384)
    ap.add_argument("--gpu_gb", type=float, default=None, help="GPU memory budget in GB (default: env UCT_GPU_GB or 55)")
    args = ap.parse_args()

    items = pd.read_csv(os.path.join(args.out, "probe_items.csv"), keep_default_na=False)
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODELS[args.model]["hf"], dtype="bfloat16", max_model_len=20480,
              gpu_memory_utilization=gpu_fraction(args.gpu_gb), seed=0, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    THINK_END = tok.convert_tokens_to_ids("</think>")
    record_versions(os.path.join(args.out, f"versions_labels_{args.model}.json"))

    path_off = os.path.join(args.out, f"labels_off_{args.model}.csv")
    if not os.path.exists(path_off):
        t0 = time.time()
        prompts = [chat_prompt(tok, p, False) for p in items.prompt]
        sp = SamplingParams(**SAMPLING["off"], n=args.n_off, max_tokens=args.cap_off, seed=0)
        rows = []
        for r, o in zip(items.itertuples(), llm.generate(prompts, sp)):
            corr = [grade_math(c.text, r.gold) for c in o.outputs]
            rows.append(dict(rid=r.rid, pass_off=float(np.mean(corr)),
                             tokens_off=float(np.mean([len(c.token_ids) for c in o.outputs])),
                             trunc_off=float(np.mean([c.finish_reason == "length" for c in o.outputs]))))
        pd.DataFrame(rows).to_csv(path_off, index=False)
        print(f"off: {time.time()-t0:.0f}s, mean pass={np.mean([r['pass_off'] for r in rows]):.3f}", flush=True)

    path_on = os.path.join(args.out, f"labels_on_{args.model}.csv")
    if args.on_subset and not os.path.exists(path_on):
        t0 = time.time()
        sub = items.head(args.on_subset)
        prompts = [chat_prompt(tok, p, True) for p in sub.prompt]
        sp = SamplingParams(**SAMPLING["on"], max_tokens=args.cap_on, seed=0)
        rows = []
        for r, o in zip(sub.itertuples(), llm.generate(prompts, sp)):
            c = o.outputs[0]
            n_think, ans = split_on_think_end(c.token_ids, THINK_END)
            rows.append(dict(rid=r.rid, think_tokens=n_think, gen_tokens_on=len(c.token_ids),
                             completed_on=c.finish_reason == "stop",
                             correct_on=grade_math(tok.decode(ans, skip_special_tokens=True), r.gold)))
        pd.DataFrame(rows).to_csv(path_on, index=False)
        print(f"on: {time.time()-t0:.0f}s, mean think tokens={np.mean([r['think_tokens'] for r in rows]):.0f}", flush=True)


# vLLM may start worker processes with 'spawn', which re-imports this file:
# the guard keeps the workers from running the script again.
if __name__ == "__main__":
    main()
