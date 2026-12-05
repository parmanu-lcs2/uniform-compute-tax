# %% [markdown]
# # Figures 1 and 2 of the paper
#
# Draws both figures from three CSV files. By default it reads the values reported in the
# paper (`data/paper/`, Datasets S1 to S3 of the SI Appendix). To plot your own runs, set `DATA_DIR = "../results"` after running
# `uct.pilot`, `uct.probes` and `uct.timing` with the output names given in the README.
#
# Each figure is saved as `figures/<name>.svg` (editable text) and `figures/<name>.pdf`.
# Run from the `notebooks/` folder. Requires matplotlib, numpy and pandas.

# %%
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

DATA_DIR = Path("../data/paper")
OUT = Path("../figures")
OUT.mkdir(exist_ok=True)

def load(name):
    """Read the CSV ending in ``<name>.csv`` (e.g. dataset_S1_pilot.csv or pilot.csv)."""
    matches = sorted(DATA_DIR.glob(f"*{name}.csv"))
    if not matches:
        raise FileNotFoundError(f"No *{name}.csv in {DATA_DIR}")
    return pd.read_csv(matches[0])


pilot = load("pilot")     # Dataset S1
probes = load("probes")   # Dataset S2
timing = load("timing")   # Dataset S3

# Accept both the paper file (column "model": Dense/MoE) and uct.pilot output (column "checkpoint").
if "model" not in pilot.columns:
    pilot["model"] = pilot["checkpoint"].map(lambda c: "MoE" if "A3B" in c else "Dense")
# Average repeated runs; a run counts as capped if any repetition hit the cap.
pilot = (pilot.groupby(["model", "reasoning_mode", "prompt_id"], as_index=False)
         .agg(new_tokens=("new_tokens", "mean"), wall_clock_s=("wall_clock_s", "mean"),
              stopped_by=("stopped_by", lambda s: "token_cap" if (s == "token_cap").any() else "end_of_sequence")))
probes["model"] = probes["model"].str.split("/").str[-1]
# Keep the first timing setting (the paper's batch-32 measurement).
timing = timing[timing["setting"] == timing["setting"].iloc[0]]

for f in sorted(Path("fonts").glob("Inter-*.ttf")):
    fm.fontManager.addfont(str(f))
# Use the bundled TTF files, not any OTF copy of Inter installed on the system.
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist
                          if not (f.name == "Inter" and f.fname.endswith(".otf"))]

# %% [markdown]
# ## House style
# 7 pt text at final size. Blue, orange and aqua pass an all-pairs colour-vision check;
# every series is labelled, so colour never carries identity alone.

# %%
FULL_WIDTH = 7.0
INK, INK_2, INK_3 = "#1f1f1e", "#55544f", "#8a8983"
RULE, GRID = "#d9d8d3", "#ecebe7"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"

mpl.rcParams.update({
    "font.family": "Inter", "font.size": 7,
    "axes.titlesize": 7.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.titlepad": 6, "axes.labelsize": 7, "axes.labelcolor": INK_2,
    "axes.edgecolor": RULE, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.fontsize": 6.5, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.dpi": 600,
})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    print("saved", name)


# %% [markdown]
# ## Figure 1: cost of four prompts with reasoning mode off and on
# One sampled run per prompt (Dataset S1). Hollow markers: the run stopped at the
# 1,024-token cap.

# %%
order = ["math_direct", "math_verbose", "gravity", "derivation"]
labels = {"math_direct": "1 + 1", "math_verbose": "1 + 1, verbose prompt",
          "gravity": "Gravity, concept", "derivation": "Time dilation, derivation"}
groups = [("Dense", "Dense model (Qwen3-8B)"), ("MoE", "MoE model (Qwen3-30B-A3B)")]


def row(model, mode, pid):
    sel = pilot[(pilot.model == model) & (pilot.reasoning_mode == mode) & (pilot.prompt_id == pid)]
    return sel.iloc[0]


ypos, ylabels, group_y, y = [], [], [], 0.0
for g, _ in groups:
    group_y.append(y)
    y += 0.9
    for pid in order:
        ypos.append((g, pid, y))
        ylabels.append(labels[pid])
        y += 1.0
    y += 0.5

fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, key, title in [(axes[0], "new_tokens", "A  Tokens generated"),
                       (axes[1], "wall_clock_s", "B  Wall-clock time (s, log scale)")]:
    for g, pid, yy in ypos:
        off, on = row(g, "off", pid), row(g, "on", pid)
        v0, v1 = float(off[key]), float(on[key])
        ax.plot([v0, v1], [yy, yy], color=RULE, lw=2, solid_capstyle="round", zorder=1)
        for r, v, col in [(off, v0, BLUE), (on, v1, ORANGE)]:
            capped = r["stopped_by"] == "token_cap"
            ax.scatter([v], [yy], s=26, zorder=3, linewidth=1.1,
                       facecolor="white" if capped else col, edgecolor=col)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    if key == "new_tokens":
        ax.set_xlim(0, 1150)
        ax.axvline(1024, color=INK_3, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.text(1016, group_y[1] - 0.2, "1,024-token cap", ha="right", va="center", fontsize=6.2, color=INK_3)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_xticklabels(["0", "250", "500", "750", "1,000"])
    else:
        ax.set_xscale("log")
        ax.set_xlim(0.5, 500)
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.minorticks_off()
axes[0].set_yticks([p[2] for p in ypos])
axes[0].set_yticklabels(ylabels)
axes[0].invert_yaxis()
for gy, (_, name) in zip(group_y, groups):
    axes[0].text(-0.02, gy + 0.15, name, transform=axes[0].get_yaxis_transform(),
                 ha="right", va="center", fontsize=7, weight="semibold", color=INK)
handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, markersize=5, label="Reasoning off"),
           plt.Line2D([], [], marker="o", ls="", color=ORANGE, markersize=5, label="Reasoning on"),
           plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK_3,
                      markersize=5, label="Stopped at cap")]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.56, 1.06))
save(fig, "fig1_pilot")

# %% [markdown]
# ## Figure 2: early signals and hardware savings
# (A) Ridge probes on linear-equation prompts, held-out R^2 for C-B (solid) and x (dashed).
# (B) Logistic probes separating PTB sentences from Alpaca instructions.
# (C) Forward-pass speed-up of single experts over a 12-layer dense model.

# %%
def curve(probe, model, target):
    sel = probes[(probe == probes.probe) & (probes.model == model) & (probes.target_or_task == target)]
    return sel.sort_values("layer")["value"].to_numpy()


fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(FULL_WIDTH, 4.3),
                                       gridspec_kw={"wspace": 0.38, "width_ratios": [1.15, 1, 0.9]})
for name, col in [("Qwen3-8B", BLUE), ("Qwen2.5-7B-Instruct", ORANGE)]:
    sub, fin = curve("linear_equation", name, "C_minus_B"), curve("linear_equation", name, "x")
    L = np.arange(len(sub))
    ax_a.plot(L, sub, color=col, lw=1.6, label=f"{name}, $C-B$")
    ax_a.plot(L, fin, color=col, lw=1.3, ls=(0, (3, 2)), label=f"{name}, $x$")
ax_a.set_ylim(-0.05, 1.05)
ax_a.set_xticks([0, 4, 8, 12, 20, 28, 36])
ax_a.set_xlabel("Layer")
ax_a.set_ylabel("Held-out $R^2$")
ax_a.set_title("A  Linear equations")
ax_a.legend(loc="lower right", fontsize=5.6, handlelength=1.8)

for name, col in [("Qwen3-8B", BLUE), ("Qwen3-4B", AQUA)]:
    v = curve("domain", name, "PTB_vs_Alpaca")
    ax_b.plot(np.arange(len(v)), v, color=col, lw=1.6, label=name)
ax_b.axhline(0.5, color=INK_3, lw=0.8, ls=(0, (3, 2)))
ax_b.text(36, 0.52, "chance", ha="right", va="bottom", fontsize=6, color=INK_3)
ax_b.set_ylim(0.4, 1.05)
ax_b.set_xticks([0, 4, 8, 12, 20, 28, 36])
ax_b.set_xlabel("Layer")
ax_b.set_ylabel("Held-out accuracy")
ax_b.set_title("B  PTB vs. Alpaca")
ax_b.legend(loc="center right", fontsize=6)

xb = np.arange(len(timing))
meas = (timing.dense12_ms_mean / timing.expert_ms_mean).to_list()
ideal = timing.layer_count_prediction.to_list()
ax_c.bar(xb, ideal, width=0.58, color="white", edgecolor=INK_3, linewidth=0.8,
         linestyle=(0, (3, 2)), label="Layer-count prediction", zorder=2)
ax_c.bar(xb, meas, width=0.58, color=BLUE, label="Measured", zorder=3)
for xx, m, i_ in zip(xb, meas, ideal):
    ax_c.text(xx, m / 2, f"{m:.2f}x", ha="center", va="center", fontsize=6.2, color="white")
    ax_c.text(xx, i_ + 0.07, f"{100 * m / i_:.0f}%", ha="center", va="bottom", fontsize=6.2, color=INK_2)
ax_c.set_xticks(xb)
ax_c.set_xticklabels([f"{d} layers" for d in timing.expert_layers])
ax_c.set_ylim(0, 6.0)
ax_c.set_yticks([0, 1, 2, 3, 4])
ax_c.grid(axis="x", visible=False)
ax_c.set_ylabel("Speed-up")
ax_c.set_title("C  Forward pass vs. 12 layers")
ax_c.legend(loc="upper right", fontsize=5.8, handlelength=1.0, borderaxespad=0.1)
save(fig, "fig2_signals_hardware")
