"""Draw the figures listed in the proposal from the saved runs.

    python plots.py                                    # all figures -> <results>/figures/*.png
    python plots.py fig1 fig2                          # only some
    python plots.py --results /content/drive/MyDrive/grokking_results

fig1  train / test accuracy of the baseline (weight decay 0) and weight decay 1   (experiment A)
fig2  weight decay vs memorized and generalized step                             (experiment A)
fig3  training data fraction vs memorized and generalized step                   (experiment B)
fig4  test accuracy and weight norm during training, for several weight decays   (experiment A)

Figures whose runs are not there yet are skipped with a message. Titles only
say what is plotted; what the figure shows is for you to write.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import BASE_FRAC, BASE_WD, DEFAULT_RESULTS, load_runs, select

BUDGET = 60_000  # step limit of the runs (MAX_STEPS in run_experiments.py)

# Colours: two categorical slots, one blue ramp for ordered values, neutral inks.
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8.5,
})


def hist(run, key):
    return np.array(run["history"][key], dtype=float)


def logx(ax):
    ax.set_xscale("log")
    ax.set_xlim(10, BUDGET)
    ax.set_xlabel("training step (log scale)")


def acc_axis(ax):
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


# --------------------------------------------------------------------------- fig1
def fig1(runs):
    """Baseline (weight decay 0) next to weight decay 1, seed 0: train and test accuracy."""
    base, wd1 = select(runs, 0.0, BASE_FRAC), select(runs, BASE_WD, BASE_FRAC)
    if not base or not wd1:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, run, title in ((axes[0], base[0], "Baseline: weight decay 0"),
                           (axes[1], wd1[0], f"Weight decay {BASE_WD:g}")):
        step = hist(run, "step")
        ax.plot(step, hist(run, "train_acc"), color=ORANGE, label="train accuracy")
        ax.plot(step, hist(run, "test_acc"), color=BLUE, label="test accuracy")
        logx(ax)
        acc_axis(ax)
        ax.set_title(f"{title} (seed {run['config']['seed']}, {BASE_FRAC:.0%} data)")
        # memorized label to the left of its line, generalized label to the right, so they never overlap
        for t, label, side in ((run["t_train"], "memorized", "right"), (run["t_test"], "generalized", "left")):
            if t:
                ax.axvline(t, color=MUTED, lw=0.8, ls=(0, (4, 3)))
                ax.text(t / 1.08 if side == "right" else t * 1.08, 0.04, f"{label}\nstep {t:,}",
                        fontsize=7.5, color=INK2, va="bottom", ha=side)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(loc="center left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- fig2, fig3
def sweep_panel(ax, values, getter, xlabel, fmt):
    """One dot per seed and a median line, for the memorized and the generalized step."""
    for key, color, label in (("t_train", ORANGE, "memorized (train acc ≥ 99%)"),
                              ("t_test", BLUE, "generalized (test acc ≥ 99%)")):
        med_x, med_y = [], []
        for i, v in enumerate(values):
            rs = getter(v)
            vals = [r[key] for r in rs if r[key] is not None]
            ax.scatter([i] * len(vals), vals, s=22, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
            missing = len(rs) - len(vals)
            if missing:
                ax.scatter([i], [BUDGET * 1.6], s=40, facecolor=SURFACE, edgecolor=color, linewidth=1.5,
                           marker="^", zorder=3)
                ax.text(i, BUDGET * 2.1, f"{missing}/{len(rs)}", ha="center", fontsize=7.5, color=INK2)
            if vals and not missing:
                med_x.append(i)
                med_y.append(statistics.median(vals))
        ax.plot(med_x, med_y, color=color, label=label, zorder=2)
    ax.axhline(BUDGET, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(-0.4, BUDGET * 0.8, "step limit 60,000", fontsize=7.5, color=MUTED, va="top")
    ax.set_yscale("log")
    ax.set_ylim(50, BUDGET * 4)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([fmt(v) for v in values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("training step (log scale)")
    ax.grid(axis="x", visible=False)
    ax.scatter([], [], s=40, facecolor=SURFACE, edgecolor=INK2, linewidth=1.5, marker="^",
               label="not reached (count = seeds)")
    ax.legend(loc="best")


def fig2(runs):
    """Experiment A: weight decay vs memorized and generalized step."""
    values = sorted({r["config"]["weight_decay"] for r in select(runs, frac=BASE_FRAC)})
    if len(values) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    sweep_panel(ax, values, lambda v: select(runs, v, BASE_FRAC), "weight decay (0 = baseline)", lambda v: f"{v:g}")
    ax.set_title(f"Experiment A: weight decay ({BASE_FRAC:.0%} of pairs for training)")
    fig.tight_layout()
    return fig


def fig3(runs):
    """Experiment B: training fraction vs memorized and generalized step."""
    values = sorted({r["config"]["train_frac"] for r in select(runs, wd=BASE_WD)})
    if len(values) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    sweep_panel(ax, values, lambda v: select(runs, BASE_WD, v), "fraction of pairs used for training",
                lambda v: f"{v:.0%}")
    ax.set_title(f"Experiment B: amount of training data (weight decay {BASE_WD:g})")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- fig4
def fig4(runs):
    """Test accuracy and weight norm over training for several weight decays (seed 0)."""
    wds = [wd for wd in sorted({r["config"]["weight_decay"] for r in select(runs, frac=BASE_FRAC)}) if wd > 0]
    base = select(runs, 0.0, BASE_FRAC)
    if not wds:
        return None
    if len(wds) > len(RAMP):                       # keep the plot readable: at most five weight decays
        idx = np.linspace(0, len(wds) - 1, len(RAMP)).round().astype(int)
        wds = [wds[i] for i in idx]
    colors = RAMP[-len(wds):] if len(wds) < len(RAMP) else RAMP
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    lines = [(r, MUTED, (0, (4, 3)), "0 (baseline)") for r in base[:1]]
    lines += [(select(runs, wd, BASE_FRAC)[0], c, "-", f"{wd:g}") for wd, c in zip(wds, colors)]
    for run, color, ls, label in lines:
        step = hist(run, "step")
        top.plot(step, hist(run, "test_acc"), color=color, ls=ls, lw=1.6, label=label)
        bottom.plot(step, hist(run, "weight_norm"), color=color, ls=ls, lw=1.6)
        if run["t_test"]:
            i = list(step).index(run["t_test"])
            for ax, key in ((top, "test_acc"), (bottom, "weight_norm")):
                ax.scatter([step[i]], [hist(run, key)[i]], s=22, facecolor=SURFACE, edgecolor=color, linewidth=1.3, zorder=4)
    acc_axis(top)
    top.set_ylabel("test accuracy")
    top.set_title(f"Test accuracy and weight norm during training (seed 0, {BASE_FRAC:.0%} data)")
    top.legend(title="weight decay", title_fontsize=8.5, loc="upper left")
    bottom.set_yscale("log")
    bottom.set_ylabel("L2 norm of all weights (log scale)")
    logx(bottom)
    bottom.text(0.99, 0.03, "circles: generalized step", transform=bottom.transAxes, ha="right", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return fig


FIGURES = {
    "fig1": (fig1, "fig1_baseline_vs_weight_decay"),
    "fig2": (fig2, "fig2_weight_decay_sweep"),
    "fig3": (fig3, "fig3_train_fraction_sweep"),
    "fig4": (fig4, "fig4_weight_norm"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figures", nargs="*", default=list(FIGURES), help=f"any of {list(FIGURES)} (default: all)")
    ap.add_argument("--results", default=str(DEFAULT_RESULTS), help="folder that holds runs/ (default: ../results)")
    args = ap.parse_args()

    results = Path(args.results)
    runs = load_runs(results)
    out_dir = results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in args.figures:
        draw, name = FIGURES[key]
        fig = draw(runs)
        if fig is None:
            print(f"{key}: skipped, its runs are not there yet")
            continue
        fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out_dir / f"{name}.png")
