"""Run every experiment of the project and store one JSON file per run.

    python run_experiments.py                 # everything (about 1.5 h on 4 CPU cores)
    python run_experiments.py wd_sweep        # only one group
    python run_experiments.py --workers 2

Runs that already have a result file are skipped, so the script can be
stopped and restarted. Results go to ../results/runs/<name>.json.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / "runs"

SEEDS = (0, 1, 2)
BASE_FRAC = 0.5      # train fraction used when weight decay is varied
BASE_WD = 1.0        # weight decay used when the train fraction is varied
WD_VALUES = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
FRAC_VALUES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SWITCH_STEP = 1000   # weight decay is switched on/off here (after memorization)


def run_name(wd, frac, seed, tag=""):
    return f"wd{wd:g}_frac{frac:g}_seed{seed}{tag}"


def build_groups() -> dict[str, list[tuple[str, dict]]]:
    """Each entry is (file name, keyword arguments for grokking.Config)."""
    groups = {}

    # Experiment A: vary weight decay, everything else fixed. wd = 0 is the baseline.
    groups["wd_sweep"] = [
        (run_name(wd, BASE_FRAC, s), dict(weight_decay=wd, train_frac=BASE_FRAC, seed=s, max_steps=60_000))
        for s in SEEDS for wd in WD_VALUES
    ]

    # Experiment B: vary the amount of training data, weight decay fixed.
    groups["frac_sweep"] = [
        (run_name(BASE_WD, f, s), dict(weight_decay=BASE_WD, train_frac=f, seed=s, max_steps=60_000))
        for s in SEEDS for f in FRAC_VALUES
    ]

    # Experiment C: switch weight decay on or off after the model has memorized.
    groups["switch"] = []
    for s in SEEDS:
        groups["switch"].append((run_name(BASE_WD, BASE_FRAC, s, f"_offafter{SWITCH_STEP}"),
                                 dict(weight_decay=BASE_WD, train_frac=BASE_FRAC, seed=s, max_steps=30_000,
                                      decay_until_step=SWITCH_STEP)))
        groups["switch"].append((run_name(BASE_WD, BASE_FRAC, s, f"_onafter{SWITCH_STEP}"),
                                 dict(weight_decay=BASE_WD, train_frac=BASE_FRAC, seed=s, max_steps=30_000,
                                      decay_from_step=SWITCH_STEP)))

    # One run that also saves the first-layer weights, for the Fourier pictures.
    groups["snapshot"] = [
        (run_name(BASE_WD, BASE_FRAC, 0, "_snapshot"),
         dict(weight_decay=BASE_WD, train_frac=BASE_FRAC, seed=0, max_steps=60_000,
              extra_frac=1.0, snapshot_steps=(0, 400, 2000)))
    ]

    # The baseline trained much longer: does it ever generalize without weight decay?
    groups["long_baseline"] = [
        (run_name(0.0, BASE_FRAC, 0, "_long"),
         dict(weight_decay=0.0, train_frac=BASE_FRAC, seed=0, max_steps=200_000))
    ]
    return groups


def work(job):
    name, kwargs = job
    import torch
    from grokking import Config, save_result, train_run

    torch.set_num_threads(1)
    out = RESULTS / f"{name}.json"
    if out.exists():
        return name, "skipped"
    res = train_run(Config(**kwargs))
    save_result(res, out)
    return name, f"t_train={res['t_train']} t_test={res['t_test']} final_test={res['final_test_acc']:.3f} ({res['seconds']}s)"


if __name__ == "__main__":
    groups = build_groups()
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*", default=list(groups), help=f"any of {list(groups)}")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    jobs, seen = [], set()
    for g in args.groups:
        for name, kwargs in groups[g]:
            if name not in seen:          # wd=1, frac=0.5 appears in two groups
                seen.add(name)
                jobs.append((name, kwargs))
    print(f"{len(jobs)} runs", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with Pool(args.workers) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(work, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)
