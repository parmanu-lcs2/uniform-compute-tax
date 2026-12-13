"""Run one model over the benchmark (S1-Bench English + MATH-500) in several cost configurations.

Configurations: reasoning off; reasoning on (cap 32,768 tokens); reasoning on with a thinking
budget of B tokens followed by a forced answer. One file per (configuration, seed); finished
files are skipped, so the script can be rerun after a disconnect.
"""
import argparse, os, sys, time
from uct.common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=BENCH_MODELS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=["off", "budget1024", "budget4096", "on"])
    ap.add_argument("--cap_on", type=int, default=32768)
    ap.add_argument("--cap_off", type=int, default=8192)
    ap.add_argument("--answer_cap", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=40960)
    ap.add_argument("--gpu_gb", type=float, default=None, help="GPU memory budget in GB (default: env UCT_GPU_GB or 55)")
    ap.add_argument("--limit", type=int, default=0, help="items per group, for a smoke test")
    args = ap.parse_args()

    reqs = pd.read_csv(os.path.join(args.out, "requests.csv"), keep_default_na=False)
    if args.limit:
        reqs = reqs.groupby("group", group_keys=False).head(args.limit).reset_index(drop=True)

    from vllm import LLM, SamplingParams

    m = MODELS[args.model]
    llm = LLM(model=m["hf"], dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=gpu_fraction(args.gpu_gb), seed=0, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    THINK_END = tok.convert_tokens_to_ids("</think>")
    N_EARLY = len(tok(EARLY_STOP_TEXT, add_special_tokens=False).input_ids)
    outdir = os.path.join(args.out, "runs", args.model)
    os.makedirs(outdir, exist_ok=True)
    record_versions(os.path.join(outdir, "versions.json"), {"model": m["hf"], "args": vars(args)})

    items = reqs.to_dict("records")
    p_on = [chat_prompt(tok, r["prompt"], True) for r in items]
    p_off = [chat_prompt(tok, r["prompt"], False) for r in items]


    def base_row(r, config, seed, o):
        return dict(rid=r["rid"], source=r["source"], group=r["group"], level=r["level"], model=args.model,
                    config=config, seed=seed, prompt_tokens=len(o.prompt_token_ids))


    def run_off(seed):
        sp = SamplingParams(**SAMPLING["off"], max_tokens=args.cap_off, seed=seed)
        rows = []
        for r, o in zip(items, llm.generate(p_off, sp)):
            c = o.outputs[0]
            row = base_row(r, "off", seed, o)
            row.update(gen_tokens=len(c.token_ids), think_tokens=0, completed=c.finish_reason == "stop",
                       budget_hit=False, answer=c.text, text=c.text)
            rows.append(row)
        return rows


    def run_on(seed):
        sp = SamplingParams(**SAMPLING["on"], max_tokens=args.cap_on, seed=seed)
        rows = []
        for r, o in zip(items, llm.generate(p_on, sp)):
            c = o.outputs[0]
            n_think, ans_ids = split_on_think_end(c.token_ids, THINK_END)
            row = base_row(r, "on", seed, o)
            row.update(gen_tokens=len(c.token_ids), think_tokens=n_think, completed=c.finish_reason == "stop",
                       budget_hit=False, answer=tok.decode(ans_ids, skip_special_tokens=True), text=c.text)
            rows.append(row)
        return rows


    def run_budget(seed, budget):
        sp1 = SamplingParams(**SAMPLING["on"], max_tokens=budget, seed=seed, stop_token_ids=[THINK_END])
        outs1 = llm.generate(p_on, sp1)
        cont, extra = [], []
        for o in outs1:
            c = o.outputs[0]
            text = c.text
            if c.finish_reason == "length":            # budget exhausted: force the answer
                text, forced, hit = text + EARLY_STOP_TEXT, N_EARLY, True
            else:                                      # thinking ended within the budget
                forced = 0 if text.rstrip().endswith("</think>") else 1
                text = (text if forced == 0 else text + "</think>") + "\n\n"
                hit = False
            cont.append(text)
            extra.append((len(c.token_ids) + forced, hit))
        sp2 = SamplingParams(**SAMPLING["on"], max_tokens=args.answer_cap, seed=seed)
        outs2 = llm.generate([p + c for p, c in zip(p_on, cont)], sp2)
        rows = []
        for r, o1, c1, (n_think, hit), o2 in zip(items, outs1, cont, extra, outs2):
            c2 = o2.outputs[0]
            row = base_row(r, f"budget{budget}", seed, o1)
            row.update(gen_tokens=n_think + len(c2.token_ids), think_tokens=n_think,
                       completed=c2.finish_reason == "stop", budget_hit=hit, answer=c2.text, text=c1 + c2.text)
            rows.append(row)
        return rows


    for seed in args.seeds:
        for config in args.configs:
            path = os.path.join(outdir, f"{config}_s{seed}.jsonl.gz")
            if os.path.exists(path):
                print(f"[skip] {path}")
                continue
            t0 = time.time()
            if config == "off":
                rows = run_off(seed)
            elif config == "on":
                rows = run_on(seed)
            elif config.startswith("budget"):
                rows = run_budget(seed, int(config[len("budget"):]))
            else:
                raise ValueError(config)
            for row, r in zip(rows, items):
                row["correct_rule"] = bool(grade(r["source"], row["answer"], r["gold"]))
                row["wall_s_batch"] = round(time.time() - t0, 1)
            write_jsonl_gz(path, rows)
            d = pd.DataFrame(rows)
            print(f"[{args.model} {config} seed={seed}] {time.time()-t0:.0f}s  "
                  + "  ".join(f"{g}: tok={x.gen_tokens.mean():.0f} acc={x.correct_rule.mean():.2f} "
                              f"trunc={1-x.completed.mean():.2f}" for g, x in d.groupby("group")), flush=True)


# vLLM may start worker processes with 'spawn', which re-imports this file:
# the guard keeps the workers from running the script again.
if __name__ == "__main__":
    main()
