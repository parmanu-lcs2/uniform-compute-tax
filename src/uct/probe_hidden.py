"""Hidden states of Qwen3 for each probe item, read from the request alone (before generation):
the last prompt token and the mean over prompt tokens, at selected layers."""
import argparse, os, sys
from uct.common import *
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-8b", choices=list(MODELS))
ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36])
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max_len", type=int, default=768)
args = ap.parse_args()

dst = os.path.join(args.out, f"hidden_{args.model}.npz")
if os.path.exists(dst):
    print("exists:", dst); sys.exit(0)
items = pd.read_csv(os.path.join(args.out, "probe_items.csv"), keep_default_na=False)
hf = MODELS[args.model]["hf"]
tok = AutoTokenizer.from_pretrained(hf)
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.bfloat16, device_map="cuda").eval()
texts = [chat_prompt(tok, p, True) for p in items.prompt]
L = args.layers
last = np.zeros((len(texts), len(L), model.config.hidden_size), dtype=np.float16)
mean = np.zeros_like(last)
ntok = np.zeros(len(texts), dtype=np.int32)
with torch.no_grad():
    for i in range(0, len(texts), args.batch):
        enc = tok(texts[i:i + args.batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len, add_special_tokens=False).to("cuda")
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        mask = enc.attention_mask
        lens = mask.sum(1)
        idx = lens - 1
        for j, l in enumerate(L):
            h = hs[l].float()
            last[i:i + len(idx), j] = h[torch.arange(len(idx)), idx].cpu().numpy()
            mean[i:i + len(idx), j] = ((h * mask[..., None]).sum(1) / lens[:, None]).cpu().numpy()
        ntok[i:i + len(idx)] = lens.cpu().numpy()
        if i % (args.batch * 50) == 0:
            print(f"{i}/{len(texts)}", flush=True)
np.savez(dst, last=last, mean=mean, layers=np.array(L), n_prompt_tokens=ntok, rid=items.rid.values)
record_versions(os.path.join(args.out, f"versions_hidden_{args.model}.json"))
print("saved", dst, last.shape)
