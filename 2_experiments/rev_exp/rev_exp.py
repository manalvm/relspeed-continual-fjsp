"""Four experiments requested in review (December 2026). Factory, GNN + GRU + PPO, the 5e protocol; main/*.py is not edited.
Seeds 200-211, 51,200 episodes per regime. None, Estimate and R of the main experiment (5e) are the reference arms.

1. gru      The history reader (GRU) and its speed prediction are removed: the network gets zeros instead.
            none / est / rel, trained from scratch in A, then B and B'. With the main experiment this is a 2 x 3 design
            (GRU yes/no) x (no estimate / absolute / relative).
2. random   Domain randomization. While training in A, all processing times of a stream are multiplied by one common factor,
            log-uniform in [1, 9] (it covers the common part of B' and beyond); the lower bound is scaled with it, as in B'.
            none and est, then B and B' as usual. Tests in A use the ordinary A (factor 1).
3. nobreak  No machine ever fails, in any regime: here a common slowdown provably leaves the optimal schedule unchanged.
            none / est / rel, trained from scratch in A, then B and B'.
4. hetero   Independent slowdowns. For every seed two configurations h1, h2: each machine's factor is drawn independently,
            log-uniform in [1, 9], and stays fixed during training (24 different configurations). They continue from the 5e A agents.

RULES FIXED BEFORE ANY RUN
  Forgetting F = 100 (A1 / A0 - 1), A0 = the arm's own A agent. Test set `main`, 1,000 episodes per regime (nobreak: without failures).
  All tests: two-sided exact sign-flip over 12 seeds. "Shown" = corrected p < 0.05 and mean difference >= 3 points.
  gru      P: F(none) - F(rel), both without GRU, in B and in B' (Holm over 2). Shown -> R protects without a learned estimate.
           Descriptive: the effect of the GRU for each encoding, and Estimate - R without GRU.
  random   Randomization SOLVES THE SAME PROBLEM if, for Estimate, the 95% interval of F(est randomized) - F(R) is below 2 points
           in B and in B', and its cost in A before the change is at most 1% above that of R (mean).
           It HELPS if F(est) - F(est randomized) in B' is shown (one test). Both can be true, one, or none. None randomized: descriptive.
  nobreak  P: F(none) - F(rel) in B and in B' (Holm over 2). Descriptive: Estimate - R; difference from the main experiment.
  hetero   Unit: the mean of h1 and h2 of a seed. Informative only if None forgets >= 5% on average.
           P: F(none) - F(rel) (one test). Descriptive: Estimate - R; every configuration is listed.
  No seed or configuration is removed. Every arm is reported, also if R loses.
Command line:  python rev_exp.py --seed 200 --model nogru_A_rel --out runs      (then --evaluate gru random)
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("FJSP_MAIN", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "agent.py").exists() else HERE.parent / "main"))
import numpy as np                                         # noqa: E402
import torch                                               # noqa: E402
import agent as A                                          # noqa: E402
import fixes as X                                          # noqa: E402
import fjsp as F                                           # noqa: E402

SEEDS = list(range(200, 212))
TAG, N_EVAL, EPISODES, KAPPA = "main", 1000, 51200, 9.0
ENC = {"none": X.NONE, "est": X.EST, "rel": X.REL}
CHANGES = {"std": "standard", "slow": "slower"}


def config(seed, j):
    """Slowdown factors of configuration j (1 or 2) of a seed: independent, log-uniform in [1, 9]."""
    r = random.Random(f"hetero|{seed}|{j}")
    return tuple(math.exp(r.random() * math.log(9.0)) for _ in F.TYPES)


for _s in SEEDS:
    for _j in (1, 2):
        X.B_CHANGE[f"hetero|{_s}|{_j}"] = config(_s, _j)


def spec(enc, start, where="standard", **k):
    return dict(inf=ENC[enc], start=start, where=where, regime="B" if start else "A", **{**dict(gru=True, kappa=False, fail=True), **k})


GROUPS = {g: {} for g in ("gru", "random", "nobreak", "hetero")}
for g, prefix, encs, opt in (("gru", "nogru", ("none", "est", "rel"), dict(gru=False)), ("random", "random", ("none", "est"), {}),
                             ("nobreak", "nobreak", ("none", "est", "rel"), dict(fail=False))):
    for e in encs:
        GROUPS[g][f"{prefix}_A_{e}"] = spec(e, None, kappa=g == "random", **opt)
        for c, w in CHANGES.items():
            GROUPS[g][f"{prefix}_{c}_{e}"] = spec(e, f"{prefix}_A_{e}", w, **opt)
for j in (1, 2):
    for e in ENC:
        GROUPS["hetero"][f"h{j}_{e}"] = spec(e, f"A_{e}", f"h{j}")
MODELS = {m: s for g in GROUPS.values() for m, s in g.items()}
OLD = {f"A_{e}": spec(e, None) for e in ENC}
ALL = {**OLD, **MODELS}


# ------------------------------------------------------------------ worlds and network

@contextlib.contextmanager
def world(s, seed):
    """Factory of one model: change B, failures on or off, common random factor of the training streams in A."""
    where = f"hetero|{seed}|{s['where'][1]}" if s["where"] in ("h1", "h2") else s["where"]
    old_regimes = dict(F.REGIMES)
    with X.factory(where):
        Base = F.Scenario

        class Scenario(Base):
            def __init__(self, regime, *a, **k):
                super().__init__(regime, *a, **k)
                if s["kappa"] and str(self.stream).startswith("train|"):
                    c = math.exp(random.Random(f"kappa|{self.stream}").random() * math.log(KAPPA))
                    self.mult = [x * c for x in self.mult]
                    self.lb_factor *= c
        F.Scenario = Scenario
        if not s["fail"]:
            for g, p in old_regimes.items():
                F.REGIMES[g] = tuple((F.INF, 1.0, x[2]) for x in p)
        try:
            yield
        finally:
            F.Scenario = Base
            F.REGIMES.update(old_regimes)


class NullGRU(torch.nn.Module):
    """Stands in for the history reader: its state is always zero."""

    def forward(self, x, h=None):
        z = x.new_zeros(x.shape[0], x.shape[1], A.H)
        return z, z[:, 0][None]


class NullSpeed(torch.nn.Module):
    def forward(self, h):
        return h.new_zeros(*h.shape[:-1], A.SLOTS)


REAL_AGENT = A.Agent


class NoHistory(REAL_AGENT):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.gru, self.speed = NullGRU(), NullSpeed()


REAL_MEDIAN = np.median


def fast_median(a, *args, **kw):
    """The same value as np.median for a short vector, without its overhead."""
    if args or kw or getattr(a, "ndim", 0) != 1 or len(a) > 32 or a.dtype != np.float32:
        return REAL_MEDIAN(a, *args, **kw)
    v, n = np.sort(a), len(a)
    return v[n // 2] if n % 2 else np.mean(v[n // 2 - 1:n // 2 + 1])


@contextlib.contextmanager
def network(gru):
    A.Agent, np.median = (REAL_AGENT if gru else NoHistory), fast_median
    try:
        yield
    finally:
        A.Agent, np.median = REAL_AGENT, REAL_MEDIAN


# ------------------------------------------------------------------ training and evaluation

def load(d, model, dev):
    s = ALL[model]
    with network(s["gru"]):
        net = A.Agent(*s["inf"]).to(dev)
    net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
    return net


def train_one(seed, model, d, episodes=EPISODES, dev=None):
    s = MODELS[model]
    with world(s, seed), network(s["gru"]):
        return A.train(s["regime"], seed, episodes, d / model, False, init=s["start"] and d / s["start"] / "model.pt",
                       watch=("A", False) if s["start"] else None, where=s["inf"][0], window=s["inf"][1], dev=dev)


def play_set(d, seed, model, g, dev, tag, n):
    s = ALL[model]
    net = load(d, model, dev)
    net.eval()
    out = []
    with world(s, seed), network(s["gru"]):
        for a in range(0, n, 250):
            ids = range(a, min(n, a + 250))
            hs = [A.stream_reference(g, False, tag, i // F.STREAM) for i in ids]
            out += list(A.costs(A.play(net, [F.episode(g, tag, i) for i in ids], hs, dev, True)[1]))
    return np.array(out)


def evals(groups):
    out = [(m, "A") for m in OLD]
    for g in groups:
        for m, s in GROUPS[g].items():
            out += [(m, "A")] + ([(m, "B")] if s["start"] else [])
    return out


def evaluations(d, seed, groups, dev=None, tag=TAG, n=N_EVAL):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache, done = d / "evaluations.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for m, g in evals(groups):
        if f"{m}|{g}" not in done:
            done[f"{m}|{g}"] = play_set(d, seed, m, g, dev, tag, n)
            np.savez(d / "evaluations_tmp.npz", **done)
            (d / "evaluations_tmp.npz").replace(cache)
    return done


def checks(d, groups):
    bad = [f"{m}: not finished" for g in groups for m in GROUPS[g] if not (d / m / "done.json").exists()]
    with np.load(d / "evaluations.npz") as z:
        keys = [f"{m}|{g}" for m, g in evals(groups)]
        bad += [f"{k}: missing" for k in keys if k not in z.files]
        bad += [f"{k}: invalid" for k in keys if k in z.files and (not np.all(np.isfinite(z[k])) or z[k].min() <= 0)]
    return bad


def seed_row(d, groups):
    with np.load(d / "evaluations.npz") as z:
        e = {k: float(z[k].mean()) for k in z.files}
    seed = int(d.name[4:])
    r = dict(seed=seed, groups=list(groups), cost=e, forgetting={}, minutes={}, B0={}, configs=[config(seed, 1), config(seed, 2)])
    for g in groups:
        for m, s in GROUPS[g].items():
            log = json.loads((d / m / "done.json").read_text())
            r["minutes"][m] = log["minutes"]
            if s["start"]:
                r["forgetting"][m] = 100 * (e[f"{m}|A"] / e[f"{s['start']}|A"] - 1)
                r["B0"][m] = log["log"][0]["val"]
    return r


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--model", choices=list(MODELS))
    pa.add_argument("--evaluate", nargs="+", choices=list(GROUPS))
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
        evaluations(dd, a.seed, a.evaluate, a.dev, a.tag, a.n)
        bad = checks(dd, a.evaluate)
        (dd / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (dd / "finished.json").write_text(json.dumps(dict(seed=a.seed, groups=a.evaluate, episodes=a.episodes, tag=a.tag)))
        print("checks:", "all passed" if not bad else bad, flush=True)
