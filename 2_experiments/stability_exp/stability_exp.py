"""Stability baselines for None (21 December 2026). Factory, GNN + GRU + PPO, the 5e protocol. main/*.py is not edited.

Every model continues from the 5e agent A_none of the same seed and trains 51,200 episodes on B (standard change):
  lr3_none   learning rate 3e-4 instead of 1e-3 (same linear decay to 5%)
  lr1_none   learning rate 1e-4
  l2a_none   L2-SP: loss + (lambda / 2) * ||theta - theta_A||^2, lambda = 0.03
  l2b_none   L2-SP with lambda = 0.3
lambda was set before any run from the 5e checkpoints only: None's weights move ||theta_B - theta_A|| = 18.6 on
average (seeds 200-211), so lambda = 0.5 / 18.6 = 0.027 (rounded to 0.03) makes the penalty's gradient equal to the
gradient-clipping norm (0.5) at None's usual drift; 0.3 is ten times stronger.
Evaluation: the main experiment's test set ("main", 1,000 episodes per regime, same reference histories), so the
results are directly comparable with main_result.json (None at lr 1e-3, Replay, R).
Command line:  python stability_exp.py --seed 200 --model lr3_none --out runs     (then --evaluate)
"""
import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FJSP_MAIN", "1")
HERE = Path(__file__).resolve().parent
MAIN = HERE / "main" if (HERE / "main" / "agent.py").exists() else HERE.parent / "main"
sys.path.insert(0, str(HERE if (HERE / "agent.py").exists() else MAIN))
import numpy as np                                         # noqa: E402
import torch                                               # noqa: E402
import agent as A                                          # noqa: E402
import fixes as X                                          # noqa: E402
import fjsp as F                                           # noqa: E402

MODELS = {"lr3_none": dict(lr=3e-4), "lr1_none": dict(lr=1e-4),
          "l2a_none": dict(l2sp=0.03), "l2b_none": dict(l2sp=0.3)}
SEEDS = list(range(200, 212))
TAG, N_EVAL, EPISODES = "main", 1000, 51200
EVALS = [("A_none", "A")] + [(m, g) for m in MODELS for g in "AB"]


@contextlib.contextmanager
def l2sp(lam):
    """While active, every Adam optimizer made by agent.train pulls its parameters towards their values at
    creation (the A weights): the gradient of (lam / 2) * ||theta - theta_0||^2 is added before clipping."""
    real = A.torch.optim.Adam

    def make(params, *a, **k):
        params = list(params)
        for p in params:
            p0 = p.detach().clone()
            p.register_hook(lambda g, p=p, p0=p0: g + lam * (p.detach() - p0))
        return real(params, *a, **k)
    A.torch.optim.Adam = make
    try:
        yield
    finally:
        A.torch.optim.Adam = real


def train_one(seed, model, d, episodes=EPISODES, dev=None):
    cfg = MODELS[model]
    ctx = l2sp(cfg["l2sp"]) if "l2sp" in cfg else contextlib.nullcontext()
    with X.factory("standard"), ctx:
        return A.train("B", seed, episodes, d / model, False, init=d / "A_none" / "model.pt",
                       watch=("A", False), dev=dev, lr=cfg.get("lr", 1e-3))


def load(d, model, dev):
    net = A.Agent().to(dev)
    net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
    net.eval()
    return net


def play_set(net, g, dev, tag, n):
    out = []
    with X.factory("standard"):
        for a in range(0, n, 250):
            ids = range(a, min(n, a + 250))
            sc = [F.episode(g, tag, i) for i in ids]
            hs = [A.stream_reference(g, False, tag, i // F.STREAM) for i in ids]
            out += list(A.costs(A.play(net, sc, hs, dev, True)[1]))
    return np.array(out)


def evaluations(d, dev=None, tag=TAG, n=N_EVAL):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache, done = d / "evaluations.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for m, g in EVALS:
        if f"{m}|{g}" not in done:
            done[f"{m}|{g}"] = play_set(load(d, m, dev), g, dev, tag, n)
            np.savez(d / "evaluations_tmp.npz", **done)
            (d / "evaluations_tmp.npz").replace(cache)
    return done


def drift(d):
    a = torch.load(d / "A_none" / "model.pt", map_location="cpu")["net"]
    out = {}
    for m in MODELS:
        b = torch.load(d / m / "model.pt", map_location="cpu")["net"]
        out[m] = float(sum(((b[k].float() - a[k].float()) ** 2).sum() for k in a if a[k].dtype.is_floating_point) ** .5)
    return out


def checks(d):
    bad = [f"{m}: missing" for m in ["A_none"] + list(MODELS) if not (d / m / "model.pt").exists()]
    bad += [f"{m}: not finished" for m in MODELS if not (d / m / "done.json").exists()]
    if not (d / "evaluations.npz").exists():
        return bad + ["evaluations missing"]
    with np.load(d / "evaluations.npz") as z:
        bad += [f"{k}: missing" for k in (f"{m}|{g}" for m, g in EVALS) if k not in z.files]
        bad += [f"{k}: invalid" for k in z.files if not np.all(np.isfinite(z[k])) or z[k].min() <= 0]
    return bad


def seed_row(d):
    with np.load(d / "evaluations.npz") as z:
        e = {k: float(z[k].mean()) for k in z.files}
    r = dict(seed=int(d.name[4:]), A0_none=e["A_none|A"], drift=drift(d))
    for m in MODELS:
        r[f"A1_{m}"], r[f"B1_{m}"] = e[f"{m}|A"], e[f"{m}|B"]
        r[f"F_{m}"] = 100 * (r[f"A1_{m}"] / r["A0_none"] - 1)
        lg = json.loads((d / m / "done.json").read_text())
        r[f"minutes_{m}"] = lg["minutes"]
        r[f"curve_{m}"] = [[p["episode"], p["val"], p.get("watch", float("nan"))] for p in lg["log"]]
    return r


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--model", choices=list(MODELS))
    pa.add_argument("--evaluate", action="store_true")
    pa.add_argument("--out", default="runs")
    pa.add_argument("--episodes", type=int, default=EPISODES)
    pa.add_argument("--tag", default=TAG)
    pa.add_argument("--n", type=int, default=N_EVAL)
    pa.add_argument("--dev", default=None)
    a = pa.parse_args()
    dd = Path(a.out) / f"seed{a.seed}"
    if a.model:
        train_one(a.seed, a.model, dd, a.episodes, a.dev)
    if a.evaluate:
        evaluations(dd, a.dev, a.tag, a.n)
        bad = checks(dd)
        (dd / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (dd / "finished.json").write_text(json.dumps(dict(seed=a.seed, episodes=a.episodes, tag=a.tag)))
        print("checks:", "all passed" if not bad else bad, flush=True)
