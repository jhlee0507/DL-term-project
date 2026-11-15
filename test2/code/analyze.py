"""Collect the finished runs into tables.

    python analyze.py

Reads  ../results/runs/*.json
Writes ../results/summary_runs.csv        one row per run
       ../results/summary_conditions.csv  one row per condition (seeds combined)
and prints the condition table.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def variant(cfg: dict) -> str:
    """Short name of the model variant, e.g. 'rnn', 'rnn128', 'lstm', 'lstm_fb2', 'gru'."""
    name = cfg["model"]
    if cfg["hidden"] != 64:
        name += str(cfg["hidden"])
    if cfg["forget_bias"] is not None:
        name += f"_fb{cfg['forget_bias']:g}"
    return name


def decay_per_step(grad: list[float]) -> float | None:
    """Factor by which the gradient shrinks per step going back in time.

    Fitted as a straight line to log(gradient) over the filler steps
    (the first and last steps are left out because they behave differently).
    Values below 1 mean the gradient vanishes towards the start.
    """
    import numpy as np

    g = np.array(grad[1:-1], dtype=float)
    t = np.arange(1, len(grad) - 1)
    keep = g > 1e-30
    if keep.sum() < 3:
        return None
    slope = np.polyfit(t[keep], np.log(g[keep]), 1)[0]
    return float(math.exp(-slope))   # going backwards in time


def load_runs() -> list[dict]:
    runs = []
    for path in sorted((RESULTS / "runs").glob("*.json")):
        r = json.loads(path.read_text())
        r["name"] = path.stem
        r["tracked"] = bool(r["config"].get("track_grad"))
        r["variant"] = variant(r["config"])
        r["solved"] = r["solved_step"] is not None
        r["g_first"] = r["grad_init"][0]
        r["decay"] = decay_per_step(r["grad_init"])
        runs.append(r)
    return runs


def select(runs, variant=None, gap=None, filler="blank", tracked=False):
    """Runs of one condition, sorted by seed. The gradient-tracking repeats are kept apart."""
    out = [r for r in runs if r["config"]["filler"] == filler and r["tracked"] == tracked]
    if variant is not None:
        out = [r for r in out if r["variant"] == variant]
    if gap is not None:
        out = [r for r in out if r["config"]["gap"] == gap]
    return sorted(out, key=lambda r: r["config"]["seed"])


def summarize(rs: list[dict]) -> dict:
    solved = [r for r in rs if r["solved"]]
    decays = [r["decay"] for r in rs if r["decay"] is not None]
    return {
        "n_seeds": len(rs),
        "n_solved": len(solved),
        "solved_step_median": statistics.median(r["solved_step"] for r in solved) if solved else None,
        "solved_step_min": min((r["solved_step"] for r in solved), default=None),
        "solved_step_max": max((r["solved_step"] for r in solved), default=None),
        "final_acc_mean": round(statistics.mean(r["final_test_acc"] for r in rs), 4),
        "grad_first_step_init_median": statistics.median(r["g_first"] for r in rs),
        "grad_decay_per_step_median": round(statistics.median(decays), 4) if decays else None,
        "n_parameters": rs[0]["n_parameters"],
    }


def condition_table(runs) -> list[dict]:
    keys = sorted({(r["config"]["filler"], r["variant"], r["config"]["gap"]) for r in runs if not r["tracked"]})
    return [{"filler": f, "variant": v, "gap": g, **summarize(select(runs, v, g, f))} for f, v, g in keys]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    runs = load_runs()
    write_csv(RESULTS / "summary_runs.csv", [{
        "name": r["name"], "variant": r["variant"], "filler": r["config"]["filler"],
        "gap": r["config"]["gap"], "seed": r["config"]["seed"], "n_parameters": r["n_parameters"],
        "solved_step": r["solved_step"], "final_step": r["final_step"],
        "final_test_acc": r["final_test_acc"], "best_test_acc": r["best_test_acc"],
        "grad_first_step_init": r["g_first"], "grad_first_step_final": r["grad_final"][0],
        "grad_decay_per_step_init": None if r["decay"] is None else round(r["decay"], 4),
        "seconds": r["seconds"],
    } for r in runs])
    cond = condition_table(runs)
    write_csv(RESULTS / "summary_conditions.csv", cond)

    print(f"{len(runs)} runs, {sum(r['seconds'] for r in runs) / 3600:.2f} CPU-hours")
    print(f"{'filler':6s} {'variant':9s} {'gap':>4s} {'solved':>7s} {'steps':>6s} {'acc':>6s} {'g_first':>9s} {'decay':>6s}")
    for c in cond:
        steps = "-" if c["solved_step_median"] is None else f"{c['solved_step_median']:.0f}"
        decay = "-" if c["grad_decay_per_step_median"] is None else f"{c['grad_decay_per_step_median']:.3f}"
        print(f"{c['filler']:6s} {c['variant']:9s} {c['gap']:4d} {c['n_solved']}/{c['n_seeds']:<5d} {steps:>6s} "
              f"{c['final_acc_mean']:6.3f} {c['grad_first_step_init_median']:9.1e} {decay:>6s}")
