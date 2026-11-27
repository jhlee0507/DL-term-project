"""Run the two experiments of the proposal and store one JSON file per run.

    python run_experiments.py                       # experiments A and B (42 runs)
    python run_experiments.py A                     # only experiment A (24 runs)
    python run_experiments.py B --results /content/drive/MyDrive/grokking_results

Experiment A: weight decay 0 (baseline), 0.1, 0.2, 0.5, 1, 2, 5, 10 with 50% training data
Experiment B: training data 20, 30, 40, 50, 60, 70, 80% with weight decay 1
Every condition is repeated with seeds 0, 1, 2; each run trains at most 60,000 steps.

Runs that already have a result file are skipped, so the script can be stopped
and started again (for example after a Colab disconnect) without losing work.
Results go to <results>/runs/<name>.json; <results> defaults to ../results.

On a GPU the runs are done one after another. On a CPU they are spread over
all cores (change with --workers).
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grokking import Config, default_device, save_result, train_run  # noqa: E402

DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "results"

SEEDS = (0, 1, 2)
MAX_STEPS = 60_000
BASE_FRAC = 0.5      # training fraction used when weight decay is varied (experiment A)
BASE_WD = 1.0        # weight decay used when the training fraction is varied (experiment B)
WD_VALUES = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
FRAC_VALUES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def run_name(wd: float, frac: float, seed: int) -> str:
    return f"wd{wd:g}_frac{frac:g}_seed{seed}"


def build_experiments() -> dict[str, list[tuple[str, Config]]]:
    return {
        "A": [(run_name(wd, BASE_FRAC, s), Config(weight_decay=wd, train_frac=BASE_FRAC, seed=s, max_steps=MAX_STEPS))
              for s in SEEDS for wd in WD_VALUES],
        "B": [(run_name(BASE_WD, f, s), Config(weight_decay=BASE_WD, train_frac=f, seed=s, max_steps=MAX_STEPS))
              for s in SEEDS for f in FRAC_VALUES],
    }


def work(job):
    """Train one run unless its file already exists. Returns a one-line message."""
    name, cfg, out_dir, device = job
    import torch

    if device == "cpu":
        torch.set_num_threads(1)
    out = out_dir / f"{name}.json"
    if out.exists():
        return name, "skipped (file exists)"
    res = train_run(cfg, device=device)
    save_result(res, out)
    return name, (f"memorized {res['t_train']}  generalized {res['t_test']}  "
                  f"final test acc {res['final_test_acc']:.3f}  ({res['seconds']} s)")


if __name__ == "__main__":
    experiments = build_experiments()
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="*", default=list(experiments), help="A, B or both (default)")
    ap.add_argument("--results", default=str(DEFAULT_RESULTS), help="folder for the results (default: ../results)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel runs on a CPU")
    args = ap.parse_args()

    device = args.device or default_device()
    out_dir = Path(args.results) / "runs"
    jobs, seen = [], set()
    for e in args.experiments:
        for name, cfg in experiments[e]:
            if name not in seen:          # wd 1 with 50% data is in both A and B; train it once
                seen.add(name)
                jobs.append((name, cfg, out_dir, device))
    print(f"{len(jobs)} runs on {device}, results in {out_dir}", flush=True)

    if device == "cpu" and args.workers > 1:
        with Pool(args.workers) as pool:
            for i, (name, msg) in enumerate(pool.imap_unordered(work, jobs), 1):
                print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            name, msg = work(job)
            print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)
