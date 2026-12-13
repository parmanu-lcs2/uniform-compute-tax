"""Grade S1-Bench answers with an open LLM judge (S1-Bench references are free-text sentences,
so string matching under-counts correct answers). Writes one CSV per run file; reruns skip done files."""
import argparse, glob, os, sys
from uct.common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", default="qwen3-30b-a3b", choices=list(MODELS))
    ap.add_argument("--gpu_gb", type=float, default=None, help="GPU memory budget in GB (default: env UCT_GPU_GB or 55)")
    ap.add_argument("--files", default="runs/*/*.jsonl.gz", help="glob, relative to --out")
    args = ap.parse_args()

    reqs = pd.read_csv(os.path.join(args.out, "requests.csv"), keep_default_na=False).set_index("rid")
    todo = []
    for f in sorted(glob.glob(os.path.join(args.out, args.files))):
        dst = f[: -len(".jsonl.gz")] + ".judged.csv"
        if not os.path.exists(dst):
            todo.append((f, dst))
    print(f"{len(todo)} run files to judge")
    if not todo:
        sys.exit(0)

    from vllm import LLM, SamplingParams
    llm = LLM(model=MODELS[args.judge]["hf"], dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=gpu_fraction(args.gpu_gb), seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    TEMPLATE = ("You are grading an answer to a simple question.\n\nQuestion: {q}\n\nReference answer: {ref}\n\n"
                "Response: {resp}\n\nDoes the response give an answer that agrees with the reference answer? "
                "Ignore formatting, extra explanation and language style. If the response gives no answer, "
                "or a different answer, it is incorrect. Reply with exactly one word: CORRECT or INCORRECT.")

    for src, dst in todo:
        rows = [r for r in read_jsonl_gz(src) if r["source"] == "s1bench"]
        prompts = []
        for r in rows:
            q = reqs.loc[r["rid"]]
            resp = (r["answer"] or "").strip()[-1500:] or "(no answer)"
            prompts.append(chat_prompt(tok, TEMPLATE.format(q=q.question, ref=q.gold, resp=resp), False))
        outs = llm.generate(prompts, sp)
        verdict = [o.outputs[0].text.strip().upper().startswith("CORRECT") for o in outs]
        pd.DataFrame({"rid": [r["rid"] for r in rows], "seed": [r.get("seed", 0) for r in rows],
                      "correct_judge": verdict, "correct_rule": [r["correct_rule"] for r in rows]}).to_csv(dst, index=False)
        agree = np.mean([v == r["correct_rule"] for v, r in zip(verdict, rows)])
        print(f"{os.path.relpath(src, args.out)}: judge acc={np.mean(verdict):.2f}, "
              f"rule acc={np.mean([r['correct_rule'] for r in rows]):.2f}, agreement={agree:.2f}", flush=True)


# vLLM may start worker processes with 'spawn', which re-imports this file:
# the guard keeps the workers from running the script again.
if __name__ == "__main__":
    main()
