"""How long can an RNN, an LSTM and a GRU remember one symbol?

Task  : the first input is one of 8 symbols. Then come `gap` filler steps.
        After the last step the model must say which symbol it saw first.
Fillers: "blank" - a dedicated blank token at every filler step
         "noise" - a random symbol (from the same 8) at every filler step,
                   so the model must also ignore what comes after the first one
Model : one recurrent layer (RNN / LSTM / GRU) -> Linear on the last hidden state
Train : Adam, fresh random sequences in every batch, gradient clipping

One call to `train_run` trains one model and returns its accuracy curve and
the size of the gradient that reaches each time step.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

N_SYMBOLS = 8
BLANK = N_SYMBOLS            # index of the blank token
INPUT_DIM = N_SYMBOLS + 1    # one-hot size


@dataclass
class Config:
    model: str = "lstm"        # "rnn", "lstm" or "gru"
    gap: int = 50              # number of filler steps between the symbol and the answer
    filler: str = "blank"      # "blank" or "noise"
    hidden: int = 64
    lr: float = 1e-3
    batch: int = 64
    clip: float = 1.0          # gradient-norm clipping (0 = off)
    max_steps: int = 3000
    eval_every: int = 50
    solved_at: float = 0.99    # test accuracy that counts as "solved"
    forget_bias: float | None = None   # LSTM only: initial forget-gate bias (None = PyTorch default)
    track_grad: bool = False   # also record gradients and the "keep factor" at every evaluation
    seed: int = 0


def make_batch(n: int, gap: int, filler: str, gen: torch.Generator):
    """Returns one-hot inputs of shape (n, gap + 1, 9) and the target symbols (n,)."""
    target = torch.randint(0, N_SYMBOLS, (n,), generator=gen)
    if filler == "blank":
        rest = torch.full((n, gap), BLANK)
    elif filler == "noise":
        rest = torch.randint(0, N_SYMBOLS, (n, gap), generator=gen)
    else:
        raise ValueError(filler)
    tokens = torch.cat([target[:, None], rest], dim=1)
    return F.one_hot(tokens, INPUT_DIM).float(), target


class Recaller(nn.Module):
    def __init__(self, model: str, hidden: int, forget_bias: float | None = None):
        super().__init__()
        cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[model]
        self.rnn = cls(INPUT_DIM, hidden, batch_first=True)
        self.out = nn.Linear(hidden, N_SYMBOLS)
        if model == "lstm" and forget_bias is not None:
            # PyTorch keeps two bias vectors, each ordered [input, forget, cell, output].
            # Put the whole forget bias in one of them and zero the other.
            with torch.no_grad():
                self.rnn.bias_ih_l0[hidden:2 * hidden].fill_(forget_bias)
                self.rnn.bias_hh_l0[hidden:2 * hidden].zero_()

    def forward(self, x):
        states, _ = self.rnn(x)
        return self.out(states[:, -1])


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def gradient_per_step(model: Recaller, x, y) -> list[float]:
    """Norm of d(loss)/d(input at step t), averaged over the batch, for every t.

    This is how strongly the loss 'feels' what was fed in at step t. If the
    value at t = 0 is tiny, the model gets almost no signal about the symbol
    it is supposed to remember, so it cannot learn to remember it.
    """
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y, reduction="sum")
    (grad,) = torch.autograd.grad(loss, x)
    return grad.norm(dim=2).mean(dim=0).tolist()


@torch.no_grad()
def keep_factor(model: Recaller, x) -> float:
    """How much of the previous state survives one step (about 1 = it is kept).

    RNN : largest |eigenvalue| of d h_t / d h_{t-1} = diag(1 - h_t^2) W_hh at the last step
    LSTM: mean forget gate over the filler steps
    GRU : mean update gate z over the filler steps (PyTorch: h_t = (1 - z) n_t + z h_{t-1})
    """
    rnn = model.rnn
    states, _ = rnn(x)
    if isinstance(rnn, nn.RNN):
        h = states[:8, -1]                                           # a few sequences are enough
        jac = (1 - h ** 2)[:, :, None] * rnn.weight_hh_l0[None]
        return float(torch.linalg.eigvals(jac).abs().amax(dim=1).mean())
    n = rnn.hidden_size                      # both LSTM and GRU keep this gate in rows n..2n
    gate = torch.sigmoid(x[:, 1:] @ rnn.weight_ih_l0[n:2 * n].T + rnn.bias_ih_l0[n:2 * n]
                         + states[:, :-1] @ rnn.weight_hh_l0[n:2 * n].T + rnn.bias_hh_l0[n:2 * n])
    return float(gate.mean())


@torch.no_grad()
def accuracy(model, x, y) -> float:
    return float((model(x).argmax(1) == y).float().mean())


def train_run(cfg: Config, verbose: bool = False) -> dict:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    test_x, test_y = make_batch(1000, cfg.gap, cfg.filler, torch.Generator().manual_seed(10_000 + cfg.seed))
    grad_x, grad_y = test_x[:200], test_y[:200]

    model = Recaller(cfg.model, cfg.hidden, cfg.forget_bias)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    hist = {"step": [], "test_acc": [], "train_loss": []}
    if cfg.track_grad:
        hist.update(grad_first=[], grad_last=[], keep=[])
    grad_init = gradient_per_step(model, grad_x, grad_y)
    solved_step = None
    recent_loss = []
    t0 = time.time()

    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_every == 0:
            acc = accuracy(model, test_x, test_y)
            hist["step"].append(step)
            hist["test_acc"].append(round(acc, 4))
            hist["train_loss"].append(round(sum(recent_loss) / len(recent_loss), 5) if recent_loss else None)
            recent_loss = []
            if cfg.track_grad:
                g = gradient_per_step(model, grad_x, grad_y)
                hist["grad_first"].append(float(f"{g[0]:.4e}"))
                hist["grad_last"].append(float(f"{g[-1]:.4e}"))
                hist["keep"].append(round(keep_factor(model, grad_x), 5))
            if verbose:
                print(f"step {step:5d}  test acc {acc:.3f}  loss {hist['train_loss'][-1]}", flush=True)
            if solved_step is None and acc >= cfg.solved_at:
                solved_step = step
            # stop once the task has stayed solved for three evaluations in a row
            if len(hist["test_acc"]) >= 3 and min(hist["test_acc"][-3:]) >= cfg.solved_at:
                break
        if step == cfg.max_steps:
            break

        x, y = make_batch(cfg.batch, cfg.gap, cfg.filler, gen)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        recent_loss.append(loss.item())

    return {
        "config": asdict(cfg),
        "n_parameters": n_parameters(model),
        "solved_step": solved_step,
        "final_step": hist["step"][-1],
        "final_test_acc": hist["test_acc"][-1],
        "best_test_acc": max(hist["test_acc"]),
        "grad_init": [float(f"{g:.4e}") for g in grad_init],
        "grad_final": [float(f"{g:.4e}") for g in gradient_per_step(model, grad_x, grad_y)],
        "seconds": round(time.time() - t0, 1),
        "history": hist,
    }


def save_result(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Train one model and print its accuracy curve.")
    ap.add_argument("--model", default="lstm", choices=["rnn", "lstm", "gru"])
    ap.add_argument("--gap", type=int, default=50)
    ap.add_argument("--filler", default="blank", choices=["blank", "noise"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--forget-bias", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = Config(model=args.model, gap=args.gap, filler=args.filler, hidden=args.hidden,
                 max_steps=args.steps, forget_bias=args.forget_bias, seed=args.seed)
    res = train_run(cfg, verbose=True)
    print({k: v for k, v in res.items() if k not in ("history", "grad_init", "grad_final")})
    print("gradient at first step, init -> final:", res["grad_init"][0], "->", res["grad_final"][0])
    if args.out:
        save_result(res, Path(args.out))
