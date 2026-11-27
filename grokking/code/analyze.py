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


def load_runs() -> list[dict]:
    runs = []
    for path in sorted((RESULTS / "runs").glob("*.json")):
        r = json.loads(path.read_text())
        c = r["config"]
        if c["snapshot_steps"]:
            group = "snapshot"
        elif c["decay_until_step"] >= 0:
            group = "wd_off_after"
        elif c["decay_from_step"] > 0:
            group = "wd_on_after"
        elif c["max_steps"] > 60_000:  # the 150k-step baseline
            group = "long_baseline"
        else:
            group = "sweep"
        r["name"] = path.stem
        r["group"] = group
        runs.append(r)
    return runs


def select(runs, group="sweep", wd=None, frac=None):
    out = [r for r in runs if r["group"] == group]
    if wd is not None:
        out = [r for r in out if math.isclose(r["config"]["weight_decay"], wd)]
    if frac is not None:
        out = [r for r in out if math.isclose(r["config"]["train_frac"], frac)]
    return sorted(out, key=lambda r: r["config"]["seed"])


def summarize(group_runs: list[dict]) -> dict:
    """Combine the seeds of one condition."""
    reached = [r for r in group_runs if r["t_test"] is not None]

    def med(key, rs):
        vals = [r[key] for r in rs if r[key] is not None]
        return statistics.median(vals) if vals else None

    return {
        "n_seeds": len(group_runs),
        "n_generalized": len(reached),
        "t_train_median": med("t_train", group_runs),
        "t_test_median": med("t_test", reached) if len(reached) == len(group_runs) else None,
        "t_test_min": min((r["t_test"] for r in reached), default=None),
        "t_test_max": max((r["t_test"] for r in reached), default=None),
        "delay_median": med("delay", reached) if len(reached) == len(group_runs) else None,
        "final_test_acc_mean": statistics.mean(r["final_test_acc"] for r in group_runs),
        "final_weight_norm_mean": statistics.mean(r["final_weight_norm"] for r in group_runs),
        "max_steps": group_runs[0]["config"]["max_steps"],
    }


def condition_table(runs) -> list[dict]:
    keys = sorted({(r["group"], r["config"]["weight_decay"], r["config"]["train_frac"]) for r in runs})
    rows = []
    for group, wd, frac in keys:
        rs = select(runs, group, wd, frac)
        rows.append({"group": group, "weight_decay": wd, "train_frac": frac, **summarize(rs)})
    return rows


def power_law_slope(runs, frac=0.5):
    """Fit log(delay) = slope * log(wd) + c.

    Only the range where more weight decay still helps is used: from the
    smallest non-zero weight decay up to the one with the shortest median
    delay. Conditions where a seed did not generalize are left out.
    """
    import numpy as np

    per_wd = {}
    for wd in sorted({r["config"]["weight_decay"] for r in select(runs, "sweep", frac=frac)}):
        rs = select(runs, "sweep", wd, frac)
        if wd > 0 and rs and all(r["delay"] is not None for r in rs):
            per_wd[wd] = [r["delay"] for r in rs]
    if len(per_wd) < 2:
        return None
    best = min(per_wd, key=lambda wd: statistics.median(per_wd[wd]))
    used = [wd for wd in per_wd if wd <= best]
    if len(used) < 2:
        return None
    xs = [math.log(wd) for wd in used for _ in per_wd[wd]]
    ys = [math.log(d) for wd in used for d in per_wd[wd]]
    slope, intercept = np.polyfit(xs, ys, 1)
    return {"slope": float(slope), "intercept": float(intercept), "wd_values": used}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    runs = load_runs()
    run_rows = [{
        "name": r["name"], "group": r["group"],
        "weight_decay": r["config"]["weight_decay"], "train_frac": r["config"]["train_frac"],
        "seed": r["config"]["seed"], "n_train": r["n_train"],
        "t_train": r["t_train"], "t_test": r["t_test"], "delay": r["delay"],
        "final_step": r["final_step"], "final_train_acc": round(r["final_train_acc"], 4),
        "final_test_acc": round(r["final_test_acc"], 4),
        "final_weight_norm": round(r["final_weight_norm"], 2), "seconds": r["seconds"],
    } for r in runs]
    write_csv(RESULTS / "summary_runs.csv", run_rows)

    cond = condition_table(runs)
    write_csv(RESULTS / "summary_conditions.csv", cond)

    print(f"{len(runs)} runs")
    print(f"{'group':14s} {'wd':>5s} {'frac':>5s} {'gen/seeds':>9s} {'t_train':>8s} {'t_test':>8s} {'delay':>8s} {'test_acc':>8s} {'norm':>7s}")
    for c in cond:
        f = lambda v: "-" if v is None else f"{v:.0f}"
        print(f"{c['group']:14s} {c['weight_decay']:5g} {c['train_frac']:5g} "
              f"{c['n_generalized']}/{c['n_seeds']:<7d} {f(c['t_train_median']):>8s} {f(c['t_test_median']):>8s} "
              f"{f(c['delay_median']):>8s} {c['final_test_acc_mean']:8.3f} {c['final_weight_norm_mean']:7.1f}")
    fit = power_law_slope(runs)
    if fit:
        print(f"power-law fit of delay vs weight decay over wd={fit['wd_values']}: slope = {fit['slope']:.2f}")
