"""Run every experiment of the project and store one JSON file per run.

    python run_experiments.py                # everything (about 1.5 h on 4 CPU cores)
    python run_experiments.py A              # only one group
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

SEEDS = (0, 1, 2, 3, 4)
GAPS = (5, 10, 20, 30, 50, 100)
MAX_STEPS = 5000


def run_name(model, hidden, gap, filler, forget_bias, seed, track=False):
    fb = "default" if forget_bias is None else f"{forget_bias:g}"
    return f"{model}{hidden}_gap{gap}_{filler}_fb{fb}_seed{seed}" + ("_track" if track else "")


def job(model, gap, seed, filler="blank", hidden=64, forget_bias=None, track=False):
    cfg = dict(model=model, gap=gap, seed=seed, filler=filler, hidden=hidden,
               forget_bias=forget_bias, max_steps=MAX_STEPS, track_grad=track)
    return run_name(model, hidden, gap, filler, forget_bias, seed, track), cfg


def build_groups() -> dict[str, list[tuple[str, dict]]]:
    groups = {}

    # Experiment A: three models, growing gap, blank fillers. The plain RNN is the baseline.
    # A wider RNN (128 units) is added because it has about as many parameters as the LSTM.
    groups["A"] = [job(m, g, s, hidden=h)
                   for s in SEEDS for g in GAPS
                   for m, h in (("rnn", 64), ("lstm", 64), ("gru", 64), ("rnn", 128))]

    # Experiment B: the same, but the filler steps are random symbols that must be ignored.
    groups["B"] = [job(m, g, s, filler="noise")
                   for s in SEEDS for g in GAPS for m in ("rnn", "lstm", "gru")]

    # Experiment C: LSTM only, initial forget-gate bias 1, 2 or 4 (default is about 0).
    groups["C"] = [job("lstm", g, s, forget_bias=fb)
                   for s in SEEDS for g in (20, 30, 50, 100, 200) for fb in (1.0, 2.0, 4.0)]
    groups["C"] += [job("lstm", 200, s) for s in SEEDS]   # default init at the longest gap

    # Experiment D: repeat gap 30 while recording the first-step gradient during training.
    groups["D"] = [job(m, 30, s, track=True) for s in SEEDS for m in ("rnn", "lstm", "gru")]
    return groups


def work(item):
    name, kwargs = item
    import torch
    from memory_task import Config, save_result, train_run

    torch.set_num_threads(1)
    out = RESULTS / f"{name}.json"
    if out.exists():
        return name, "skipped"
    res = train_run(Config(**kwargs))
    save_result(res, out)
    return name, f"solved_step={res['solved_step']} final_acc={res['final_test_acc']:.3f} ({res['seconds']}s)"


if __name__ == "__main__":
    groups = build_groups()
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*", default=list(groups), help=f"any of {list(groups)}")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    jobs, seen = [], set()
    for g in args.groups:
        for name, kwargs in groups[g]:
            if name not in seen:
                seen.add(name)
                jobs.append((name, kwargs))
    print(f"{len(jobs)} runs", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with Pool(args.workers) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(work, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)
