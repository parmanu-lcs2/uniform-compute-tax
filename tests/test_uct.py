"""Fast CPU checks of grading, token bookkeeping and the probe pipeline (no downloads, no GPU)."""
import numpy as np
import pandas as pd
import pytest

from uct.common import grade_math, grade_s1, last_boxed, split_on_think_end


def test_last_boxed_nested():
    assert last_boxed(r"so \boxed{\frac{1}{2}} and finally \boxed{3}") == "3"
    assert last_boxed(r"\boxed{\left( 3, \frac{\pi}{2} \right)}") == r"\left( 3, \frac{\pi}{2} \right)"
    assert last_boxed("no box") is None


def test_grade_math_equivalence():
    assert grade_math(r"The answer is \boxed{\frac{1}{2}}.", "0.5")
    assert grade_math(r"\boxed{(3,\pi/2)}", r"\left( 3, \frac{\pi}{2} \right)")
    assert not grade_math(r"\boxed{3}", "2")
    assert not grade_math("2", "2")          # an answer must be boxed


@pytest.mark.parametrize("answer,gold,ok", [
    ("1 + 1 = **2**.", "2", True),
    ("The answer is 2.5", "2", False),
    ("It is 60 minutes.", "60", True),
    ("Spanish", "spanish", True),
    ("12", "2", False),
])
def test_grade_s1_rule(answer, gold, ok):
    assert grade_s1(answer, gold) == ok


def test_split_on_think_end():
    assert split_on_think_end([1, 2, 9, 3, 4], 9) == (3, [3, 4])
    assert split_on_think_end([1, 2, 3], 9) == (3, [])          # no end of thinking: all reasoning


def test_probe_pipeline_finds_signal():
    from uct.probe_analysis import probe_target
    rng = np.random.default_rng(0)
    n, d = 400, 40
    level = rng.integers(1, 6, n)
    y = (level >= 4).astype(int)
    H = rng.normal(size=(n, 1, d)).astype(np.float32)
    H[:, 0, 0] += 3 * y                                           # a planted, linearly readable signal
    meta = pd.DataFrame(dict(level=level, subject=rng.choice(["a", "b"], n), n_prompt_tokens=rng.integers(50, 300, n)))
    text = [f"problem {i}" for i in range(n)]
    r = probe_target(H, y, "clf", [4], meta, text)
    probe = r[r.predictor == "layer 4"].iloc[0]
    assert probe.score > 0.9 and abs(probe.control - 0.5) < 0.15
