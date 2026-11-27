"""Draw every figure used in the reports from the saved runs.

    python plots.py            # all figures -> ../figures/*.png
    python plots.py fig2 fig5  # only some

Figures whose runs are not finished yet are skipped with a message.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from analyze import RESULTS, load_runs, power_law_slope, select

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# Colours: three categorical slots, one blue ramp for ordered values, neutral inks.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUES = LinearSegmentedColormap.from_list("blues", [SURFACE, "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8.5,
})

BUDGET = 60_000  # step limit of the sweep runs


def hist(run, key):
    return np.array(run["history"][key], dtype=float)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def logx(ax, lo=10, hi=None):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("training step (log scale)")


def acc_axis(ax):
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


# --------------------------------------------------------------------------- fig1
def fig1(runs):
    """Baseline (no weight decay) next to weight decay 1: train and test accuracy."""
    base, wd1 = select(runs, wd=0.0, frac=0.5), select(runs, wd=1.0, frac=0.5)
    if not base or not wd1:
        return print("fig1: runs missing")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, run, title in ((axes[0], base[0], "Baseline: weight decay 0"),
                           (axes[1], wd1[0], "Weight decay 1")):
        step = hist(run, "step")
        ax.plot(step, hist(run, "train_acc"), color=ORANGE, label="train accuracy")
        ax.plot(step, hist(run, "test_acc"), color=BLUE, label="test accuracy")
        logx(ax, 10, BUDGET)
        acc_axis(ax)
        ax.set_title(title)
        tt, te = run["t_train"], run["t_test"]
        if tt and te:
            ax.axvspan(tt, te, color=GRID, alpha=0.6, lw=0)
            ax.text(tt * 1.25, 0.86, f"delay: {te - tt:,} steps", ha="left", va="center", color=INK2, fontsize=8.5)
            ax.annotate(f"memorized\nstep {tt:,}", (tt, 0.99), (tt / 9, 0.80), color=INK2, fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
            ax.annotate(f"generalized\nstep {te:,}", (te, 0.99), (te * 1.25, 0.60), color=INK2, fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        else:
            final = run["final_test_acc"]
            ax.text(BUDGET * 0.8, final + 0.07, f"test accuracy still {final:.0%}\nafter {run['final_step']:,} steps",
                    ha="right", color=INK2, fontsize=8.5)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(loc="center left")
    fig.tight_layout()
    save(fig, "fig1_baseline_vs_weight_decay")


# --------------------------------------------------------------------------- fig2
def _sweep_panel(ax, runs, values, getter, xlabel, fmt):
    """Dots per seed and a median line for memorization and generalization steps."""
    xs = range(len(values))
    for key, color, label in (("t_train", ORANGE, "memorized (train acc ≥ 99%)"),
                              ("t_test", BLUE, "generalized (test acc ≥ 99%)")):
        med_x, med_y = [], []
        for i, v in enumerate(values):
            rs = getter(v)
            vals = [r[key] for r in rs if r[key] is not None]
            ax.scatter([i] * len(vals), vals, s=22, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
            missing = len(rs) - len(vals)
            if missing and key == "t_test":
                ax.scatter([i], [BUDGET], s=46, facecolor=SURFACE, edgecolor=color, linewidth=1.6, zorder=3, marker="^")
                ax.text(i, BUDGET * 1.25, f"{missing}/{len(rs)} not\nreached", ha="center", va="bottom", fontsize=7.5, color=INK2)
            if rs and not missing:
                med_x.append(i)
                med_y.append(statistics.median(vals))
        ax.plot(med_x, med_y, color=color, label=label, zorder=2)
    ax.axhline(BUDGET, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text((len(values) - 1) / 2, BUDGET * 1.12, "training budget (60,000 steps)", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_ylim(80, BUDGET * 4)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([fmt(v) for v in values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("training step (log scale)")
    ax.grid(axis="x", visible=False)


def fig2(runs):
    """Weight decay sweep: when does the model memorize, when does it generalize?"""
    values = sorted({r["config"]["weight_decay"] for r in select(runs, frac=0.5)})
    if len(values) < 3:
        return print("fig2: runs missing")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    _sweep_panel(ax, runs, values, lambda v: select(runs, wd=v, frac=0.5),
                 "weight decay (0 = baseline)", lambda v: f"{v:g}")
    ax.set_title("Generalization is fastest at weight decay 2 (50% of pairs for training)")
    ax.legend(loc="lower left")
    fit = power_law_slope(runs)
    if fit:
        ax.text(0.99, 0.02, f"delay ∝ (weight decay)^{fit['slope']:.2f}\nfit over wd {fit['wd_values'][0]:g}–{fit['wd_values'][-1]:g}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig2_weight_decay_sweep")


# --------------------------------------------------------------------------- fig3
def fig3(runs):
    """Test accuracy curves for several weight decay values (seed 0)."""
    wanted = [0.1, 0.5, 1.0, 2.0, 10.0]
    have = [(wd, select(runs, wd=wd, frac=0.5)) for wd in wanted]
    base = select(runs, wd=0.0, frac=0.5)
    if not base or any(not rs for _, rs in have):
        return print("fig3: runs missing")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    b = base[0]
    ax.plot(hist(b, "step"), hist(b, "test_acc"), color=MUTED, ls=(0, (4, 2)), lw=1.6, label="0 (baseline)")
    for (wd, rs), color in zip(have, RAMP):
        r = rs[0]
        ax.plot(hist(r, "step"), hist(r, "test_acc"), color=color, label=f"{wd:g}")
    logx(ax, 100, BUDGET)
    acc_axis(ax)
    ax.set_ylabel("test accuracy")
    ax.set_title("Test accuracy over training, by weight decay")
    ax.legend(title="weight decay", loc="upper left", title_fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig3_test_curves_by_weight_decay")


# --------------------------------------------------------------------------- fig4
def fig4(runs):
    """Training-fraction sweep at weight decay 1."""
    values = sorted({r["config"]["train_frac"] for r in select(runs, wd=1.0)})
    if len(values) < 3:
        return print("fig4: runs missing")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    _sweep_panel(ax, runs, values, lambda v: select(runs, wd=1.0, frac=v),
                 "share of all 9,409 pairs used for training", lambda v: f"{v:.0%}")
    ax.set_title("Less training data, later generalization (weight decay 1)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig4_train_fraction_sweep")


# --------------------------------------------------------------------------- fig5
def fig5(runs):
    """What changes inside the model: accuracy, weight norm, Fourier concentration."""
    rs = select(runs, wd=1.0, frac=0.5)
    base = select(runs, wd=0.0, frac=0.5)
    if not rs or not base:
        return print("fig5: runs missing")
    r, b = rs[0], base[0]
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 6.2), sharex=True)
    step = hist(r, "step")
    axes[0].plot(step, hist(r, "train_acc"), color=ORANGE, label="train accuracy")
    axes[0].plot(step, hist(r, "test_acc"), color=BLUE, label="test accuracy")
    acc_axis(axes[0])
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Weight decay 1: accuracy")
    axes[0].legend(loc="center left")

    for ax, key, ylabel, title in ((axes[1], "weight_norm", "L2 norm", "Weight norm"),
                                   (axes[2], "fourier", "top-frequency share", "Fourier concentration of first-layer weights")):
        ax.plot(hist(b, "step"), hist(b, key), color=MUTED, ls=(0, (4, 2)), lw=1.6, label="weight decay 0 (baseline)")
        ax.plot(step, hist(r, key), color=BLUE, label="weight decay 1")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("L2 norm (log scale)")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        for t in (r["t_train"], r["t_test"]):
            if t:
                ax.axvline(t, color=AXIS, lw=1)
    if r["t_train"] and r["t_test"]:
        axes[0].text(r["t_train"] * 1.08, 0.08, "memorized", fontsize=8, color=INK2)
        axes[0].text(r["t_test"] * 1.08, 0.08, "generalized", fontsize=8, color=INK2)
    logx(axes[2], 10, BUDGET)
    fig.tight_layout()
    save(fig, "fig5_inside_the_model")


# --------------------------------------------------------------------------- fig6
def fig6(runs):
    """Is test accuracy explained by weight norm, or by Fourier concentration?"""
    wanted = [0.1, 0.5, 1.0, 2.0, 10.0]
    have = [(wd, select(runs, wd=wd, frac=0.5)) for wd in wanted]
    if any(not rs for _, rs in have):
        return print("fig6: runs missing")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for (wd, rs), color in zip(have, RAMP):
        for j, r in enumerate(rs):
            keep = hist(r, "train_acc") >= 0.99          # only after memorization
            for ax, key in ((axes[0], "weight_norm"), (axes[1], "fourier")):
                ax.plot(hist(r, key)[keep], hist(r, "test_acc")[keep], color=color, lw=1.5,
                        label=f"{wd:g}" if j == 0 else None)
    acc_axis(axes[0])
    axes[0].set_ylabel("test accuracy (after memorization)")
    axes[0].set_xlabel("L2 norm of all weights")
    axes[0].set_title("Weight norm does not predict test accuracy")
    axes[1].set_xlabel("Fourier concentration of first-layer weights")
    axes[1].set_title("Fourier concentration does (weight decay 10 is the exception)")
    axes[1].legend(title="weight decay", loc="upper left", title_fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig6_norm_vs_fourier")


# --------------------------------------------------------------------------- fig7
def fig7(runs):
    """Fourier spectrum of each hidden neuron's input weights at several moments."""
    snap = select(runs, "snapshot")
    if not snap:
        return print("fig7: runs missing")
    r = snap[0]
    data = np.load(RESULTS / "runs" / f"{r['name']}.npz")
    steps = sorted(int(k.split("_")[1]) for k in data.files)
    spectra = {}
    for s in steps:
        power = np.abs(np.fft.rfft(data[f"step_{s}"], axis=1))[:, 1:] ** 2
        spectra[s] = power / power.sum(axis=1, keepdims=True)
    last = spectra[steps[-1]]
    order = np.lexsort((-last.max(axis=1), last.argmax(axis=1)))   # by dominant frequency
    step_arr, test_arr = hist(r, "step"), hist(r, "test_acc")
    fig, axes = plt.subplots(1, len(steps), figsize=(2.6 * len(steps), 3.6), sharey=True)
    for ax, s in zip(axes, steps):
        im = ax.imshow(spectra[s][order], aspect="auto", cmap=BLUES, vmin=0, vmax=1,
                       extent=(0.5, spectra[s].shape[1] + 0.5, len(order), 0), interpolation="nearest")
        acc = test_arr[np.argmin(np.abs(step_arr - s))]
        ax.set_title(f"step {s:,}\ntest accuracy {acc:.0%}", fontsize=9)
        ax.set_xlabel("frequency k")
        ax.grid(False)
    axes[0].set_ylabel("hidden neuron (sorted by final frequency)")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("share of the neuron's power", color=INK2)
    cbar.outline.set_edgecolor(AXIS)
    save(fig, "fig7_fourier_snapshots")


# --------------------------------------------------------------------------- fig8
def fig8(runs):
    """Switching weight decay off or on after the model has memorized."""
    groups = (("always on", select(runs, wd=1.0, frac=0.5), BLUE),
              ("switched off at step 1,000", select(runs, "wd_off_after"), ORANGE),
              ("switched on at step 1,000", select(runs, "wd_on_after"), AQUA))
    if any(not rs for _, rs, _ in groups):
        return print("fig8: runs missing")
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for label, rs, color in groups:
        for j, r in enumerate(rs):
            ax.plot(hist(r, "step"), hist(r, "test_acc"), color=color, lw=1.6, label=label if j == 0 else None)
    ax.axvline(1000, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(1000 * 0.93, 0.93, "switch", ha="right", fontsize=8, color=MUTED)
    logx(ax, 100, 30_000)
    acc_axis(ax)
    ax.set_ylabel("test accuracy")
    ax.set_title("Weight decay matters after memorization, not before")
    ax.legend(title="weight decay 1 is ... (3 seeds each)", loc="upper left", title_fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig8_switch_weight_decay")


# --------------------------------------------------------------------------- fig9
def fig9(runs):
    """The baseline trained for 200k steps."""
    long = select(runs, "long_baseline")
    if not long:
        return print("fig9: runs missing")
    r = long[0]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(hist(r, "step"), hist(r, "train_acc"), color=ORANGE, label="train accuracy")
    ax.plot(hist(r, "step"), hist(r, "test_acc"), color=BLUE, label="test accuracy")
    logx(ax, 10, r["final_step"])
    acc_axis(ax)
    ax.set_ylabel("accuracy")
    ax.set_title(f"Baseline (weight decay 0) trained for {r['final_step']:,} steps")
    ax.legend(loc="center left")
    fig.tight_layout()
    save(fig, "fig9_long_baseline")


ALL = {f.__name__: f for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9)}

if __name__ == "__main__":
    runs = load_runs()
    for name in (sys.argv[1:] or ALL):
        ALL[name](runs)
