"""Fast checks that run on CPU without downloading any model or dataset."""

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from uct.pilot import PROMPTS, stop_reason
from uct.probes import layer_activations, linear_equation_prompts, split_indices
from uct.timing import StackModel, run, time_forward


def test_prompts_match_paper():
    assert list(PROMPTS) == ["math_direct", "math_verbose", "gravity", "derivation"]
    assert PROMPTS["math_direct"] == "What is 1 + 1 in decimal arithmetic?"


def test_stop_reason():
    assert stop_reason([5, 7, 2], eos_ids={2}, max_new_tokens=3) == "end_of_sequence"
    assert stop_reason([5, 7, 9], eos_ids={2}, max_new_tokens=3) == "token_cap"


def test_linear_equation_prompts_are_consistent():
    prompts, c_minus_b, x = linear_equation_prompts(200, np.random.default_rng(0))
    assert len(prompts) == 200
    for p, cb, xi in zip(prompts, c_minus_b, x):
        a, rest = p.removeprefix("Solve for x: ").split("x + ")
        b, c = rest.removesuffix(". Answer: ").split(" = ")
        assert int(c) - int(b) == cb and int(a) * xi == cb
        assert 1 <= xi <= 9 and 2 <= int(a) <= 5 and 1 <= int(b) <= 19


def test_dedup_split_has_no_shared_prompts():
    prompts, _, _ = linear_equation_prompts(500, np.random.default_rng(1))
    train, test = split_indices(len(prompts), groups=prompts, dedup=True)
    assert not {prompts[i] for i in train} & {prompts[i] for i in test}
    train, test = split_indices(len(prompts))
    assert len(test) == 100 and len(train) == 400


class _Tok:
    """Minimal tokenizer stand-in with right padding."""

    def __call__(self, texts, return_tensors, padding, truncation, max_length=None):
        ids = [[3 + (ord(ch) % 50) for ch in t][: max_length or 999] for t in texts]
        n = max(len(i) for i in ids)
        input_ids = torch.tensor([i + [0] * (n - len(i)) for i in ids])
        mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids])

        class Enc(dict):
            def to(self, device):
                return self

            def __getattr__(self, k):
                return self[k]

        return Enc(input_ids=input_ids, attention_mask=mask)


def test_layer_activations_shapes():
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4)
    model = LlamaForCausalLM(cfg).eval()
    texts = ["short", "a longer text here", "mid size"]
    for pooling in ("last", "mean"):
        layers = layer_activations(model, _Tok(), texts, torch.device("cpu"), pooling=pooling, batch_size=2)
        assert len(layers) == 4 and layers[0].shape == (3, 32)


def test_timing_model_and_rows():
    model = StackModel(depth=2, vocab_size=100)
    tokens = torch.randint(0, 100, (2, 16))
    assert model(tokens).shape == (2, 16, 100)
    assert len(time_forward(model, tokens, warmup=1, runs=3, device=torch.device("cpu"))) == 3
    rows = run([1, 2], baseline_depth=4, batch_size=1, seq_len=8, warmup=1, runs=2,
               causal=True, device=torch.device("cpu"), seed=0)
    assert [r["expert_layers"] for r in rows] == [1, 2]
    assert rows[0]["layer_count_prediction"] == 4.0
