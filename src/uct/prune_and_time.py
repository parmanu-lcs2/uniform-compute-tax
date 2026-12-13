"""Shallow paths inside Qwen3-8B.

1. Rank layers by block influence (1 - cosine similarity between a layer's input and output),
   measured on calibration text that is disjoint from the evaluation sets.
2. For each k, remove the k least influential layers (never the first or last) and save the
   shallower model, so that vLLM can evaluate its answers (eval_pruned.py).
3. Time forward passes of the full and shallower models with the protocol of the original timing
   test (batch 32 x 256 tokens, 10 warm-up and 100 timed runs), and the cost of reading a request
   with only the first few layers, which is what an early router would add."""
import argparse, os, sys
from uct.common import *
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-8b", choices=["qwen3-8b", "qwen3-4b"])
ap.add_argument("--out", required=True)
ap.add_argument("--save_dir", default=os.environ.get("UCT_SCRATCH", os.path.abspath("pruned")), help="local disk, ~16 GB per shallower model")
ap.add_argument("--drops", type=int, nargs="+", default=[4, 8, 12])
ap.add_argument("--router_layers", type=int, nargs="+", default=[2, 4, 8])
ap.add_argument("--n_calib", type=int, default=256)
args = ap.parse_args()

hf = MODELS[args.model]["hf"]
outdir = os.path.join(args.out, "shallow", args.model)
os.makedirs(outdir, exist_ok=True)
tok = AutoTokenizer.from_pretrained(hf)
model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
layers = model.model.layers
L = len(layers)
record_versions(os.path.join(outdir, "versions_hf.json"), {"model": hf})

# ---------------- 1. block influence
bi_path = os.path.join(outdir, "block_influence.csv")
if not os.path.exists(bi_path):
    from datasets import load_dataset
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if len(t) > 400]
    mt = build_math_train(n=None)
    calib = wiki[: args.n_calib // 2] + mt.prompt.tolist()[-args.n_calib // 2:]
    sums, counts = np.zeros(L), np.zeros(L)

    def make_hook(i):
        def hook(mod, a, kw, out):
            x = a[0] if a else kw["hidden_states"]
            y = out[0] if isinstance(out, tuple) else out
            cos = torch.nn.functional.cosine_similarity(x.float(), y.float(), dim=-1)
            sums[i] += (1 - cos).sum().item(); counts[i] += cos.numel()
        return hook

    hooks = [layers[i].register_forward_hook(make_hook(i), with_kwargs=True) for i in range(L)]
    with torch.no_grad():
        for t in calib:
            enc = tok(t, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            model(**enc, use_cache=False)
    for h in hooks:
        h.remove()
    pd.DataFrame({"layer": range(L), "block_influence": sums / counts}).to_csv(bi_path, index=False)
bi = pd.read_csv(bi_path)
order = [int(i) for i in bi.sort_values("block_influence").layer if 0 < i < L - 1]
print("least influential layers:", order[:max(args.drops)])


def set_layers(keep):
    model.model.layers = torch.nn.ModuleList([layers[i] for i in keep])
    for new_i, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_i
    model.config.num_hidden_layers = len(keep)


def restore():
    model.model.layers = layers
    for i, layer in enumerate(layers):
        layer.self_attn.layer_idx = i
    model.config.num_hidden_layers = L


# ---------------- 2. save shallower models
configs = {f"drop{k}": sorted(set(range(L)) - set(order[:k])) for k in args.drops}
with open(os.path.join(outdir, "configs.json"), "w") as f:
    json.dump(configs, f)
for name, keep in configs.items():
    path = os.path.join(args.save_dir, f"{args.model}-{name}")
    if os.path.exists(os.path.join(path, "config.json")):
        continue
    set_layers(keep)
    lt = getattr(model.config, "layer_types", None)
    if lt is not None and len(lt) == L:
        model.config.layer_types = [lt[i] for i in keep]
    if getattr(model.config, "max_window_layers", None) is not None:
        model.config.max_window_layers = len(keep)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    if lt is not None:
        model.config.layer_types = lt
    if getattr(model.config, "max_window_layers", None) is not None:
        model.config.max_window_layers = L
    restore()
    print("saved", path, len(keep), "layers")

# ---------------- 3. timing
def time_forward(fn, warm=10, reps=100):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.mean(ts)), float(np.std(ts))


ids = torch.randint(1000, 30000, (32, 256), device="cuda")
rows = []
with torch.inference_mode():
    for name, keep in [("full", list(range(L)))] + list(configs.items()):
        set_layers(keep)
        mu, sd = time_forward(lambda: model(input_ids=ids, use_cache=False))
        rows.append(dict(config=name, kind="full_forward", n_layers=len(keep), mean_ms=mu, sd_ms=sd))
        restore()
    for k in args.router_layers:   # reading the request with the first k layers only (no output head)
        set_layers(list(range(k)))
        mu, sd = time_forward(lambda: model.model(input_ids=ids, use_cache=False))
        rows.append(dict(config=f"router{k}", kind="router_prefix", n_layers=k, mean_ms=mu, sd_ms=sd))
        restore()
t = pd.DataFrame(rows)
full = t.loc[t.config == "full", "mean_ms"].item()
t["speedup"] = full / t.mean_ms
t["layer_count_prediction"] = L / t.n_layers
t["share_of_prediction"] = t.speedup / t.layer_count_prediction
t.to_csv(os.path.join(outdir, "timing_hf_forward.csv"), index=False)
print(t.to_string(index=False))
