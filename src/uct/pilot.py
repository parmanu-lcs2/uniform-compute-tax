"""Pilot: cost of four prompts with reasoning mode off and on (Fig. 1 of the paper).

Each prompt is sent as a single user turn through the model's chat template, with
reasoning switched by ``enable_thinking`` and no system prompt. Decoding uses the
settings shipped in the Qwen3 checkpoints' ``generation_config.json`` (sampling with
temperature 0.6, top-p 0.95, top-k 20), written out here explicitly.

Example::

    python -m uct.pilot --out results/pilot.csv
    python -m uct.pilot --models Qwen/Qwen3-8B --runs 3 --seed 0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import Timer, get_device, set_seed, write_csv

# Prompts in the order used in the paper (verbatim).
PROMPTS: dict[str, str] = {
    "math_direct": "What is 1 + 1 in decimal arithmetic?",
    "math_verbose": "What is 1 + 1 in decimal arithmetic? Think again and again and answer carefully.",
    "gravity": "Explain the basic concept of gravity.",
    "derivation": (
        "Derive the time dilation formula from the Lorentz transformation and explain "
        "its implications for a traveler moving at 0.99c."
    ),
}

# Dense and mixture-of-experts checkpoints used in the paper.
DEFAULT_MODELS = ["Qwen/Qwen3-8B", "Qwen/Qwen3-30B-A3B"]


@dataclass
class Sampling:
    """Decoding settings. Defaults equal the Qwen3 checkpoints' shipped generation config."""

    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_new_tokens: int = 1024


def build_inputs(tokenizer, prompt: str, reasoning: bool, device: torch.device):
    """Format one user turn with the chat template and tokenize it."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=reasoning,
    )
    return tokenizer([text], return_tensors="pt").to(device)


def stop_reason(new_ids: list[int], eos_ids: set[int], max_new_tokens: int) -> str:
    """Return 'end_of_sequence' if generation ended on an EOS token, else 'token_cap'."""
    if new_ids and new_ids[-1] in eos_ids:
        return "end_of_sequence"
    return "token_cap" if len(new_ids) >= max_new_tokens else "end_of_sequence"


def eos_token_ids(model, tokenizer) -> set[int]:
    ids = model.generation_config.eos_token_id
    ids = ids if isinstance(ids, (list, tuple)) else [ids]
    ids = set(i for i in ids if i is not None)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def run_model(model_id: str, modes: list[bool], sampling: Sampling, runs: int,
              seed: int | None, device: torch.device) -> tuple[list[dict], list[dict]]:
    """Run every prompt under every reasoning mode. Returns (summary rows, full responses)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")
    model.eval()
    eos = eos_token_ids(model, tokenizer)
    rows, responses = [], []

    for reasoning in modes:
        for prompt_id, prompt in PROMPTS.items():
            for run in range(runs):
                set_seed(None if seed is None else seed + run)
                inputs = build_inputs(tokenizer, prompt, reasoning, model.device)
                with torch.no_grad(), Timer(device) as timer:
                    output = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=sampling.temperature,
                        top_p=sampling.top_p,
                        top_k=sampling.top_k,
                        max_new_tokens=sampling.max_new_tokens,
                    )
                new_ids = output[0, inputs.input_ids.shape[1]:].tolist()
                row = {
                    "checkpoint": model_id,
                    "reasoning_mode": "on" if reasoning else "off",
                    "prompt_id": prompt_id,
                    "run": run,
                    "new_tokens": len(new_ids),
                    "wall_clock_s": round(timer.seconds, 3),
                    "stopped_by": stop_reason(new_ids, eos, sampling.max_new_tokens),
                }
                rows.append(row)
                responses.append({**row, "prompt": prompt,
                                  "response": tokenizer.decode(new_ids, skip_special_tokens=True)})
                print(f"{model_id} | reasoning {row['reasoning_mode']:>3} | {prompt_id:<13} | "
                      f"run {run} | {row['new_tokens']:>5} tokens | {row['wall_clock_s']:>8.2f} s | "
                      f"{row['stopped_by']}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, responses


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--modes", nargs="+", choices=["off", "on"], default=["off", "on"])
    parser.add_argument("--runs", type=int, default=1, help="Sampled runs per prompt (paper: 1).")
    parser.add_argument("--seed", type=int, default=None, help="Base seed (paper runs were unseeded).")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", default=None, help="Device used for timing synchronisation.")
    parser.add_argument("--out", default="results/pilot.csv")
    args = parser.parse_args(argv)

    sampling = Sampling(args.temperature, args.top_p, args.top_k, args.max_new_tokens)
    device = get_device(args.device)
    modes = [m == "on" for m in args.modes]
    all_rows, all_responses = [], []
    for model_id in args.models:
        rows, responses = run_model(model_id, modes, sampling, args.runs, args.seed, device)
        all_rows += rows
        all_responses += responses

    out = write_csv(all_rows, args.out)
    jsonl = Path(out).with_suffix(".responses.jsonl")
    with jsonl.open("w") as f:
        for r in all_responses:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote full responses to {jsonl} (use these to grade answers).")


if __name__ == "__main__":
    main()
