"""Draw every figure used in the reports from the saved runs.

    python plots.py            # all figures -> ../figures/*.png
    python plots.py fig1 fig3  # only some

Figures whose runs are not finished yet are skipped with a message.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from analyze import load_runs, select

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# Colours: one hue per model family, a blue ramp for ordered values, neutral inks.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])

MODELS = {            # variant -> (label, colour, line style)
    "rnn": ("RNN", ORANGE, "-"),
    "rnn128": ("RNN (128 units)", ORANGE, (0, (4, 2))),
    "lstm": ("LSTM", BLUE, "-"),
    "gru": ("GRU", AQUA, "-"),
}
BUDGET = 5000
CHANCE = 1 / 8

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8.5,
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def gaps_of(runs, variant, filler="blank"):
    return sorted({r["config"]["gap"] for r in select(runs, variant, filler=filler)})


def heatmap(ax, runs, rows, gaps, filler):
    """Cells show how many of the seeds solved the task."""
    grid = np.full((len(rows), len(gaps)), np.nan)
    for i, (variant, _) in enumerate(rows):
        for j, gap in enumerate(gaps):
            rs = select(runs, variant, gap, filler)
            if rs:
                grid[i, j] = sum(r["solved"] for r in rs) / len(rs)
                dark = grid[i, j] >= 0.6
                ax.text(j, i, f"{sum(r['solved'] for r in rs)}/{len(rs)}", ha="center", va="center",
                        fontsize=9, color="#ffffff" if dark else INK)
    ax.imshow(grid, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(gaps)), [str(g) for g in gaps])
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.set_xticks(np.arange(-0.5, len(gaps)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------- fig1
def fig1(runs):
    """Experiment A and B: how many seeds solve the task, by model and gap."""
    gaps = gaps_of(runs, "rnn")
    if len(gaps) < 3:
        return print("fig1: runs missing")
    have_noise = bool(select(runs, "rnn", filler="noise"))
    fig, axes = plt.subplots(1, 2 if have_noise else 1, figsize=(9 if have_noise else 5, 2.5), squeeze=False)
    heatmap(axes[0, 0], runs, [("rnn", "RNN"), ("rnn128", "RNN (128 units)"), ("lstm", "LSTM"), ("gru", "GRU")], gaps, "blank")
    axes[0, 0].set_title("Blank fillers: seeds that solved the task")
    axes[0, 0].set_xlabel("gap (steps between the symbol and the answer)")
    if have_noise:
        heatmap(axes[0, 1], runs, [("rnn", "RNN"), ("lstm", "LSTM"), ("gru", "GRU")], gaps, "noise")
        axes[0, 1].set_title("Noise fillers: seeds that solved the task")
        axes[0, 1].set_xlabel("gap (steps between the symbol and the answer)")
    fig.tight_layout()
    save(fig, "fig1_success_by_gap")


# --------------------------------------------------------------------------- fig2
def steps_panel(ax, runs, variants, filler):
    gaps = gaps_of(runs, "rnn", filler)
    width = 0.16
    for k, v in enumerate(variants):
        label, color, ls = MODELS[v]
        off = (k - (len(variants) - 1) / 2) * width
        med_x, med_y = [], []
        for j, gap in enumerate(gaps):
            rs = select(runs, v, gap, filler)
            ok = [max(r["solved_step"], 50) for r in rs if r["solved"]]
            fail = len(rs) - len(ok)
            hollow = dict(facecolor=SURFACE) if v == "rnn128" else dict(facecolor=color)
            ax.scatter([j + off] * len(ok), ok, s=20, edgecolor=color, linewidth=1, zorder=3, **hollow)
            if fail:
                ax.scatter([j + off], [BUDGET * 1.5], s=38, marker="x", color=color, linewidth=1.6, zorder=3)
                ax.text(j + off, BUDGET * 2.1, str(fail), ha="center", fontsize=7, color=INK2)
            if rs and len(ok) > len(rs) / 2:
                med_x.append(j + off)
                med_y.append(statistics.median(ok))
        ax.plot(med_x, med_y, color=color, ls=ls, label=label, zorder=2)
    ax.axhline(BUDGET, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_ylim(35, BUDGET * 4)
    ax.set_xticks(range(len(gaps)), [str(g) for g in gaps])
    ax.set_xlabel("gap (steps between the symbol and the answer)")
    ax.grid(axis="x", visible=False)


def fig2(runs):
    """Training steps needed to solve the task; crosses count the seeds that failed."""
    if len(gaps_of(runs, "rnn")) < 3:
        return print("fig2: runs missing")
    have_noise = bool(select(runs, "rnn", filler="noise"))
    fig, axes = plt.subplots(1, 2 if have_noise else 1, figsize=(9.4 if have_noise else 5.6, 3.5), sharey=True, squeeze=False)
    steps_panel(axes[0, 0], runs, ["rnn", "rnn128", "lstm", "gru"], "blank")
    axes[0, 0].set_title("Blank fillers")
    axes[0, 0].set_ylabel("training steps until solved (log scale)")
    axes[0, 0].legend(loc="lower right")
    axes[0, 0].text(-0.4, BUDGET * 0.86, "budget: 5,000 steps", fontsize=7.5, color=MUTED, va="top")
    axes[0, 0].text(-0.4, BUDGET * 1.5, "failed seeds  →", fontsize=7.5, color=INK2, va="center")
    if have_noise:
        steps_panel(axes[0, 1], runs, ["rnn", "lstm", "gru"], "noise")
        axes[0, 1].set_title("Noise fillers")
    fig.tight_layout()
    save(fig, "fig2_steps_to_solve")


# --------------------------------------------------------------------------- fig3
def median_grad(rs, key="grad_init"):
    g = np.array([r[key] for r in rs], dtype=float)
    return np.maximum(np.median(g, axis=0), 1e-30)


def fig3(runs):
    """Size of the gradient that reaches each time step before training."""
    gap = 50
    rows = [(v, select(runs, v, gap)) for v in ("rnn", "lstm", "gru")]
    if any(not rs for _, rs in rows):
        return print("fig3: runs missing")
    fb_gap = 100
    fb_rows = [("lstm", "default (about 0)"), ("lstm_fb1", "1"), ("lstm_fb2", "2"), ("lstm_fb4", "4")]
    have_fb = all(select(runs, v, fb_gap) for v, _ in fb_rows)
    fig, axes = plt.subplots(1, 2 if have_fb else 1, figsize=(9.4 if have_fb else 5.6, 3.4), sharey=True, squeeze=False)
    ax = axes[0, 0]
    for v, rs in rows:
        label, color, ls = MODELS[v]
        ax.plot(range(gap + 1), median_grad(rs), color=color, label=label)
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 3)
    ax.set_xlabel("time step t (0 = the symbol to remember)")
    ax.set_ylabel("gradient reaching the input at step t")
    ax.set_title(f"Before training, gap {gap}: all three vanish")
    ax.legend(loc="lower right")
    if have_fb:
        ax = axes[0, 1]
        for (v, label), color in zip(fb_rows, [RAMP[0], RAMP[2], RAMP[3], RAMP[4]]):
            ax.plot(range(fb_gap + 1), median_grad(select(runs, v, fb_gap)), color=color, label=label)
        ax.set_xlabel("time step t (0 = the symbol to remember)")
        ax.set_title(f"LSTM before training, gap {fb_gap}: forget-gate bias")
        ax.legend(title="initial forget-gate bias", loc="lower right", title_fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig3_gradient_per_step")


# --------------------------------------------------------------------------- fig4
def fig4(runs):
    """Does the gradient at the first step (before training) predict success?"""
    rs_all = [r for r in runs if r["config"]["filler"] == "blank" and not r["tracked"]]
    if len(rs_all) < 30:
        return print("fig4: runs missing")
    panels = [("RNN (64 and 128 units)", ORANGE, lambda c: c["model"] == "rnn"),
              ("GRU", AQUA, lambda c: c["model"] == "gru"),
              ("LSTM, default init", BLUE, lambda c: c["model"] == "lstm" and c["forget_bias"] is None),
              ("LSTM, forget-gate bias 1-4", RAMP[4], lambda c: c["model"] == "lstm" and c["forget_bias"] is not None)]
    floor, fail_y = 1e-22, BUDGET * 2
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.9), sharex=True, sharey=True)
    for ax, (title, color, keep) in zip(axes, panels):
        rs = [r for r in rs_all if keep(r["config"])]
        ok = [r for r in rs if r["solved"]]
        bad = [r for r in rs if not r["solved"]]
        ax.scatter([max(r["g_first"], floor) for r in ok], [max(r["solved_step"], 50) for r in ok],
                   s=20, facecolor=color, edgecolor=SURFACE, linewidth=0.5, zorder=3)
        ax.scatter([max(r["g_first"], floor) for r in bad], [fail_y] * len(bad),
                   s=24, marker="x", color=color, linewidth=1.3, zorder=3)
        ax.axhline(BUDGET, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(floor / 6, 6)
        ax.set_ylim(35, BUDGET * 4)
        ax.set_xticks([1e-20, 1e-15, 1e-10, 1e-5, 1])
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("training steps until solved")
    axes[1].text(floor / 2, 50, "dot: solved\ncross: not solved\nwithin 5,000 steps", fontsize=7.5, color=INK2, va="bottom")
    fig.supxlabel("gradient at the first step before training (values below 1e-22 drawn at 1e-22)",
                  fontsize=9, color=INK2, y=0.04)
    fig.tight_layout()
    save(fig, "fig4_gradient_vs_outcome")


# --------------------------------------------------------------------------- fig5
def fig5(runs):
    """Experiment C: LSTM forget-gate bias."""
    rows = [("lstm", "default (about 0)"), ("lstm_fb1", "1"), ("lstm_fb2", "2"), ("lstm_fb4", "4")]
    gaps = gaps_of(runs, "lstm_fb1")
    if len(gaps) < 3 or any(not select(runs, v) for v, _ in rows):
        return print("fig5: runs missing")
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    heatmap(ax, runs, rows, gaps, "blank")
    ax.set_title("LSTM: seeds that solved the task")
    ax.set_xlabel("gap (steps between the symbol and the answer)")
    ax.set_ylabel("initial forget-gate bias")
    fig.tight_layout()
    save(fig, "fig5_forget_bias")


# --------------------------------------------------------------------------- fig6
def fig6(runs):
    """Learning curves at one gap, one panel per model."""
    gap = 30
    rows = [(v, select(runs, v, gap)) for v in ("rnn", "lstm", "gru")]
    if any(not rs for _, rs in rows):
        return print("fig6: runs missing")
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.8), sharey=True)
    for ax, (v, rs) in zip(axes, rows):
        label, color, _ = MODELS[v]
        for r in rs:
            ax.plot(r["history"]["step"], r["history"]["test_acc"], color=color, lw=1.4)
        ax.axhline(CHANCE, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_xlim(0, BUDGET)
        ax.set_xticks([0, 2000, 4000])
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("training step")
        ax.set_title(f"{label}: {sum(r['solved'] for r in rs)} of {len(rs)} seeds solved")
    axes[0].set_ylabel(f"test accuracy (gap {gap})")
    axes[0].text(BUDGET * 0.98, CHANCE + 0.03, "chance", ha="right", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig6_learning_curves")


# --------------------------------------------------------------------------- fig7
KEEP_LABEL = {"rnn": "largest |eigenvalue| of the step Jacobian",
              "lstm": "mean forget gate", "gru": "mean update gate"}


def fig7(runs):
    """Experiment D: the first-step gradient and the 'keep factor' during training, gap 30."""
    gap = 30
    rows = [(v, select(runs, v, gap, tracked=True)) for v in ("rnn", "lstm", "gru")]
    if any(not rs for _, rs in rows):
        return print("fig7: runs missing")
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 4.6), sharex=True, sharey="row")
    for k, (v, rs) in enumerate(rows):
        label, color, _ = MODELS[v]
        top, bottom = axes[0, k], axes[1, k]
        for r in rs:
            steps = np.array(r["history"]["step"])
            g = np.maximum(np.array(r["history"]["grad_first"], dtype=float), 1e-30)
            keep = np.array(r["history"]["keep"])
            top.plot(steps, g, color=color, lw=1.3)
            bottom.plot(steps, keep, color=color, lw=1.3)
            if r["solved"]:
                i = list(steps).index(r["solved_step"])
                for ax, y in ((top, g[i]), (bottom, keep[i])):
                    ax.scatter([steps[i]], [y], s=26, facecolor=SURFACE, edgecolor=INK, linewidth=1.1, zorder=4)
        top.set_yscale("log")
        top.set_ylim(1e-13, 30)
        top.set_xlim(0, BUDGET)
        top.set_xticks([0, 1000, 2000, 3000, 4000])
        top.set_title(f"{label}: {sum(r['solved'] for r in rs)} of {len(rs)} seeds solved")
        bottom.set_ylim(0, 1)
        bottom.set_title(KEEP_LABEL[v], fontsize=9, fontweight="normal", color=INK2)
        bottom.set_xlabel("training step")
    axes[0, 0].set_ylabel(f"gradient at the first step (gap {gap})")
    axes[1, 0].set_ylabel("share of the state kept per step")
    axes[0, 1].scatter([], [], s=26, facecolor=SURFACE, edgecolor=INK, linewidth=1.1, label="task solved")
    axes[0, 1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig7_gradient_during_training")


ALL = {f.__name__: f for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7)}

if __name__ == "__main__":
    runs = load_runs()
    for name in (sys.argv[1:] or ALL):
        ALL[name](runs)
