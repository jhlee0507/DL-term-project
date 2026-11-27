"""Collect the finished runs into tables.

    python analyze.py                                   # reads ../results
    python analyze.py --results /content/drive/MyDrive/grokking_results

Reads  <results>/runs/*.json
Writes <results>/summary_runs.csv        one row per run
       <results>/summary_conditions.csv  one row per condition (the 3 seeds combined)
and prints the condition table.

"Not reached" means test accuracy never got to 99% within the step limit.
Medians and ranges of the generalized step and the delay use only the seeds
that reached it; the table also says how many seeds did not.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "results"
BASE_FRAC, BASE_WD = 0.5, 1.0   # must match run_experiments.py


def load_runs(results: Path) -> list[dict]:
    runs = []
    for path in sorted((Path(results) / "runs").glob("*.json")):
        r = json.loads(path.read_text())
        r["name"] = path.stem
        wd, frac = r["config"]["weight_decay"], r["config"]["train_frac"]
        r["experiments"] = [e for e, ok in (("A", math.isclose(frac, BASE_FRAC)),
                                            ("B", math.isclose(wd, BASE_WD))) if ok]
        runs.append(r)
    return runs


def select(runs, wd=None, frac=None):
    """Runs of one condition (or of all conditions matching the given values), sorted by seed."""
    out = runs
    if wd is not None:
        out = [r for r in out if math.isclose(r["config"]["weight_decay"], wd)]
    if frac is not None:
        out = [r for r in out if math.isclose(r["config"]["train_frac"], frac)]
    return sorted(out, key=lambda r: r["config"]["seed"])


def summarize(rs: list[dict]) -> dict:
    """Combine the seeds of one condition."""
    def stats(key):
        vals = [r[key] for r in rs if r[key] is not None]
        if not vals:
            return None, None, None
        return statistics.median(vals), min(vals), max(vals)

    t_train, t_test, delay = stats("t_train"), stats("t_test"), stats("delay")
    return {
        "n_seeds": len(rs),
        "n_not_reached": sum(r["t_test"] is None for r in rs),
        "memorized_median": t_train[0], "memorized_min": t_train[1], "memorized_max": t_train[2],
        "generalized_median": t_test[0], "generalized_min": t_test[1], "generalized_max": t_test[2],
        "delay_median": delay[0], "delay_min": delay[1], "delay_max": delay[2],
        "final_test_acc_mean": round(statistics.mean(r["final_test_acc"] for r in rs), 4),
        "final_weight_norm_mean": round(statistics.mean(r["final_weight_norm"] for r in rs), 2),
    }


def condition_table(runs) -> list[dict]:
    keys = sorted({(r["config"]["weight_decay"], r["config"]["train_frac"]) for r in runs})
    rows = []
    for wd, frac in keys:
        rs = select(runs, wd, frac)
        rows.append({"experiment": "+".join(rs[0]["experiments"]), "weight_decay": wd, "train_frac": frac,
                     **summarize(rs)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(DEFAULT_RESULTS), help="folder that holds runs/ (default: ../results)")
    results = Path(ap.parse_args().results)

    runs = load_runs(results)
    if not runs:
        raise SystemExit(f"no runs found in {results / 'runs'}")
    write_csv(results / "summary_runs.csv", [{
        "name": r["name"], "experiment": "+".join(r["experiments"]),
        "weight_decay": r["config"]["weight_decay"], "train_frac": r["config"]["train_frac"],
        "seed": r["config"]["seed"], "n_train": r["n_train"],
        "memorized": r["t_train"], "generalized": r["t_test"], "delay": r["delay"],
        "final_step": r["final_step"], "final_train_acc": round(r["final_train_acc"], 4),
        "final_test_acc": round(r["final_test_acc"], 4),
        "final_weight_norm": round(r["final_weight_norm"], 2), "device": r.get("device", "cpu"),
        "seconds": r["seconds"],
    } for r in runs])
    cond = condition_table(runs)
    write_csv(results / "summary_conditions.csv", cond)

    def f(v):
        return "-" if v is None else f"{v:,.0f}"

    print(f"{len(runs)} runs in {results / 'runs'}")
    print(f"{'exp':4s} {'wd':>5s} {'data':>5s} {'memorized':>10s} {'generalized':>12s} {'delay':>8s} "
          f"{'not reached':>12s} {'test acc':>9s} {'norm':>7s}")
    for c in cond:
        print(f"{c['experiment']:4s} {c['weight_decay']:5g} {c['train_frac']:5.0%} {f(c['memorized_median']):>10s} "
              f"{f(c['generalized_median']):>12s} {f(c['delay_median']):>8s} "
              f"{c['n_not_reached']:>8d}/{c['n_seeds']:<3d} {c['final_test_acc_mean']:9.3f} {c['final_weight_norm_mean']:7.1f}")
    print("steps are medians over the seeds that reached them; test acc and norm are means at the end of training")
