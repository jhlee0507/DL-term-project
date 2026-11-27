"""Grokking on modular addition with a 2-layer MLP.

Task  : predict (a + b) mod p from the pair (a, b)
Input : one-hot(a) concatenated with one-hot(b)  -> 2p dimensions
Model : Linear(2p, width) -> ReLU -> Linear(width, p)   (a 2-layer MLP)
Train : full-batch AdamW, cross-entropy loss

One call to `train_run` trains one model and returns the logged history plus
the three numbers the project is about:

    t_train : first step where train accuracy >= threshold  (memorized step)
    t_test  : first step where test accuracy  >= threshold  (generalized step)
    delay   : t_test - t_train                               (the grokking delay)

Runs on the GPU when one is available (e.g. a Colab GPU runtime), else on the CPU.

    python grokking.py --wd 1 --frac 0.5            # one run, prints the curve
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    p: int = 97                # modulus
    train_frac: float = 0.5    # fraction of the p*p pairs used for training
    width: int = 256           # hidden units
    lr: float = 1e-3
    weight_decay: float = 1.0
    max_steps: int = 60_000
    seed: int = 0              # controls both the data split and the initialization
    threshold: float = 0.99    # accuracy that counts as "reached"
    extra_frac: float = 0.3    # keep training this much longer after t_test


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_data(p: int, train_frac: float, seed: int):
    """All p*p pairs, randomly split into train / test."""
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    y = (a + b) % p
    x = torch.stack([a, b], dim=1)     # (p*p, 2) integer pairs; see MLP.forward

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(round(train_frac * p * p))
    tr, te = perm[:n_train], perm[n_train:]
    return x[tr], y[tr], x[te], y[te]


class MLP(nn.Module):
    """Linear(2p, width) -> ReLU -> Linear(width, p), written for speed.

    The input is the one-hot pair [onehot(a), onehot(b)]. Multiplying the first
    weight matrix by that vector simply adds up two of its columns (column a
    and column p + b), so `w1` is stored as a (2p, width) table and the two
    rows are looked up directly. This gives exactly the same output as
    nn.Linear on the one-hot vector and uses the same initialization
    (uniform in +-1/sqrt(fan_in), PyTorch's default for nn.Linear).
    """

    def __init__(self, p: int, width: int):
        super().__init__()
        self.p = p
        bound = 1.0 / math.sqrt(2 * p)
        self.w1 = nn.Parameter(torch.empty(2 * p, width).uniform_(-bound, bound))
        self.b1 = nn.Parameter(torch.empty(width).uniform_(-bound, bound))
        self.fc2 = nn.Linear(width, p)

    def forward(self, x):
        a, b = x[:, 0], x[:, 1]
        h = F.embedding(a, self.w1) + F.embedding(b + self.p, self.w1) + self.b1
        return self.fc2(F.relu(h))


@torch.no_grad()
def weight_norm(model: nn.Module) -> float:
    """L2 norm of all weights and biases together (the overall size of the weights)."""
    return float(torch.sqrt(sum((prm ** 2).sum() for prm in model.parameters())))


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    return float(F.cross_entropy(logits, y)), float((logits.argmax(1) == y).float().mean())


def log_interval(step: int) -> int:
    """Log every 10 steps at first, then roughly every 1% of the step count."""
    if step < 1000:
        return 10
    return 10 ** (len(str(step)) - 3) * (1 if str(step)[0] in "12" else 2 if str(step)[0] in "34" else 5)


def train_run(cfg: Config, verbose: bool = False, device: str | None = None) -> dict:
    device = device or default_device()
    torch.manual_seed(cfg.seed)
    xtr, ytr, xte, yte = (t.to(device) for t in make_data(cfg.p, cfg.train_frac, cfg.seed))
    model = MLP(cfg.p, cfg.width).to(device)       # initialized on the CPU, so CPU and GPU start the same
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    keys = ["step", "train_loss", "train_acc", "test_loss", "test_acc", "weight_norm"]
    hist = {k: [] for k in keys}
    t_train = t_test = None
    stop_at = cfg.max_steps
    next_log = 0
    t0 = time.time()

    for step in range(cfg.max_steps + 1):
        if step == next_log or step == stop_at:
            tr_loss, tr_acc = evaluate(model, xtr, ytr)
            te_loss, te_acc = evaluate(model, xte, yte)
            row = [step, tr_loss, tr_acc, te_loss, te_acc, weight_norm(model)]
            for k, v in zip(keys, row):
                hist[k].append(v)
            if t_train is None and tr_acc >= cfg.threshold:
                t_train = step
            if t_test is None and te_acc >= cfg.threshold:
                t_test = step
                stop_at = min(cfg.max_steps, int(step * (1 + cfg.extra_frac)) + 500)
            if verbose:
                print(f"step {step:6d}  train acc {tr_acc:.3f}  test acc {te_acc:.3f}  "
                      f"weight norm {row[5]:7.2f}", flush=True)
            next_log = step + log_interval(step)
        if step >= stop_at:
            break

        loss = F.cross_entropy(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return {
        "config": asdict(cfg),
        "device": device,
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "t_train": t_train,
        "t_test": t_test,
        "delay": (t_test - t_train) if (t_train is not None and t_test is not None) else None,
        "final_step": hist["step"][-1],
        "final_train_acc": hist["train_acc"][-1],
        "final_test_acc": hist["test_acc"][-1],
        "final_weight_norm": hist["weight_norm"][-1],
        "seconds": round(time.time() - t0, 1),
        "history": {k: ([round(v, 5) for v in vals] if k != "step" else vals) for k, vals in hist.items()},
    }


def save_result(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Train one model and print its curve.")
    ap.add_argument("--wd", type=float, default=1.0, help="weight decay")
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of pairs used for training")
    ap.add_argument("--steps", type=int, default=60_000, help="maximum number of training steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--out", default="", help="optional path of a .json file to save the run")
    args = ap.parse_args()

    if (args.device or default_device()) == "cpu":
        torch.set_num_threads(1)
    cfg = Config(train_frac=args.frac, weight_decay=args.wd, max_steps=args.steps, seed=args.seed)
    res = train_run(cfg, verbose=True, device=args.device)
    print({k: v for k, v in res.items() if k != "history"})
    if args.out:
        save_result(res, Path(args.out))
