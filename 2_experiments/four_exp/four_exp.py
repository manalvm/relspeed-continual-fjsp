"""Four additional experiments for the paper (December 2026). Factory, GNN + GRU + PPO, the 5e protocol.
main/*.py is not edited. B models continue from the 5e A agents of the same seed; 51,200 episodes per regime.

1. causal (12 seeds, larger change B' = 3 x B). A constant is added to the speed column of ALL machines, in B' only.
   It carries no information about which machine is slower.
     rel_plus3   R + log 3        rel_plus9   R + log 9        est_minus3   Estimate - log 3 (its common factor removed)
   Reference arms, already trained in 5e: R and Estimate under B'.
2. speedup (12 seeds)
     up      machines 3, 4 three times FASTER                 c = (1, 1, 1, 1/3, 1/3)
     mixed   machine 0 three times slower, machine 4 three times faster   c = (3, 1, 1, 1, 1/3)
   for None, Estimate, R. The lower bound follows the 5e rule (0.65 x smallest factor), so costs are larger here.
3. baselines (12 seeds, standard change)
     ewc1, ewc10   None + EWC. Fisher: squared gradients of log pi at 1,000 decisions sampled by the A agent in A.
                   Strength: penalty gradient at None's own A -> B displacement = the clipping norm 0.5 (x1, x10);
                   the same rule as L2-SP. The value head has no Fisher information and is free.
     joint_none, joint_rel   from scratch on streams of A and B mixed, 102,400 episodes (the same total). Upper reference.
4. hyper (6 seeds: 200, 201, 204, 205, 208, 209), standard and larger change
     w1, w3, w10, w20   window of R (5 in the paper)      mean   mean instead of median      norec   no recency feature
     lr3e-3, lr3e-4, lr1e-4   learning rate of R on B (1e-3 in the paper), standard change

RULES FIXED BEFORE ANY RUN
  Forgetting F = 100 (A1 / A0 - 1); A0 is the A agent of the same encoding. Test: set `main`, 1,000 episodes per regime.
  causal: two predictions, exact sign-flip over 12 seeds, Holm over the two:
     P1  F(rel_plus9) - F(R) > 0          P2  F(Estimate) - F(est_minus3) > 0
     SUPPORTED if p < 0.05 and mean and median >= 3 points. Opposite sign with p < 0.05: CONTRADICTED. Else NOT SUPPORTED.
     rel_plus3 is reported as the middle dose. If only one prediction holds, the paper says so.
  speedup: a change counts only if None forgets >= 5 points on average there; R helps if None - R has p < 0.05
     (Holm over the two changes) and mean and median >= 3 points. Otherwise reported as not informative / no benefit.
  baselines and hyper: descriptive, with intervals. No seed is removed. Every arm is reported.
Command line:  python four_exp.py --seed 200 --model rel_plus3 --out runs      (then --evaluate causal speedup)
"""
import argparse
import contextlib
import json
import math
import os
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

SEEDS, HYPER_SEEDS = list(range(200, 212)), [200, 201, 204, 205, 208, 209]
TAG, N_EVAL, EPISODES = "main", 1000, 51200
X.B_CHANGE.update(up=(1, 1, 1, 1 / 3, 1 / 3), mixed=(3, 1, 1, 1, 1 / 3))
NONE, EST, REL = X.NONE, X.EST, X.REL
L3, L9 = math.log(3), math.log(9)


def spec(start, inf, where="standard", view=None, regime="B", lr=1e-3, ewc=0.0, length=1):
    return dict(start=start, inf=inf, where=where, view=view or {}, regime=regime, lr=lr, ewc=ewc, length=length)


GROUPS = {
    "causal": {"rel_plus3": spec("A_rel", REL, "slower", dict(offset=L3)),
               "rel_plus9": spec("A_rel", REL, "slower", dict(offset=L9)),
               "est_minus3": spec("A_est", EST, "slower", dict(offset=-L3))},
    "speedup": {f"{c}_{k}": spec(f"A_{k}", i, c) for c in ("up", "mixed") for k, i in (("none", NONE), ("est", EST), ("rel", REL))},
    "baselines": {"ewc1": spec("A_none", NONE, ewc=1.0), "ewc10": spec("A_none", NONE, ewc=10.0),
                  "joint_none": spec(None, NONE, regime=("A", "B"), length=2),
                  "joint_rel": spec(None, REL, regime=("A", "B"), length=2)},
    "hyper": {}}
VARIANTS = {f"w{w}": (("graph", f"relative{w}"), {}) for w in (1, 3, 10, 20)}
VARIANTS |= {"mean": (EST, dict(centre="mean")), "norec": (REL, dict(recency=False))}
for v, (i, view) in VARIANTS.items():
    GROUPS["hyper"][f"A_{v}"] = spec(None, i, view=view, regime="A")
    GROUPS["hyper"][f"std_{v}"] = spec(f"A_{v}", i, view=view)
    GROUPS["hyper"][f"slow_{v}"] = spec(f"A_{v}", i, "slower", view)
for lr in ("3e-3", "3e-4", "1e-4"):
    GROUPS["hyper"][f"lr{lr}"] = spec("A_rel", REL, lr=float(lr))
MODELS = {m: s for g in GROUPS.values() for m, s in g.items()}
OLD = {"A_none": spec(None, NONE, regime="A"), "A_est": spec(None, EST, regime="A"), "A_rel": spec(None, REL, regime="A")}


def seeds_of(group):
    return HYPER_SEEDS if group == "hyper" else SEEDS


# ------------------------------------------------------------------ interventions on the written speed column

@contextlib.contextmanager
def viewer(offset=0.0, centre=None, recency=True):
    """While active, agents see a modified speed column. The offset is added in changed regimes only (never in A)."""
    real = A.Viewer

    class Changed(real):
        def obs(self):
            o, a, g, mask, nxt = super().obs()
            if a.shape[1] > 6:                                   # reference rules and None have no speed column
                if centre == "mean":
                    a[:, 6] -= a[:, 6].mean()
                if not recency:
                    a[:, 7] = 0
                if offset and any(x != 1 for x in self.env.sc.regime_mult):
                    a[:, 6] += offset
            return o, a, g, mask, nxt
    A.Viewer = Changed
    try:
        yield
    finally:
        A.Viewer = real


# ------------------------------------------------------------------ EWC

@contextlib.contextmanager
def penalty(weights, lam):
    """Adds lam * weights * (theta - theta_0) to the gradients (before clipping); theta_0 = values at creation."""
    real = A.torch.optim.Adam

    def make(params, *a, **k):
        params = list(params)
        assert len(params) == len(weights) and all(p.shape == w.shape for p, w in zip(params, weights))
        for p, w in zip(params, weights):
            p.register_hook(lambda g, p=p, w=w.to(p.device), p0=p.detach().clone(): g + lam * w * (p.detach() - p0))
        return real(params, *a, **k)
    A.torch.optim.Adam = make
    try:
        yield
    finally:
        A.torch.optim.Adam = real


def fisher(net, seed, dev, episodes=128, decisions=1000):
    """Diagonal Fisher information of the policy in A, from actions the agent samples itself."""
    torch.manual_seed(seed)
    sc = [F.episode("A", f"fisher|{seed}", i) for i in range(episodes)]
    hs = [A.stream_reference("A", False, f"fisher|{seed}", i // F.STREAM) for i in range(episodes)]
    d, _, views, edge = A.play(net, sc, hs, dev, False)
    ev = [v.episode_events() for v in views]
    seq = np.zeros((episodes, A.L + max(map(len, ev)), A.EV), np.float32)
    for i, x in enumerate(ev):
        seq[i, :A.L], seq[i, A.L:A.L + len(x)] = hs[i], x
    seq, t = torch.from_numpy(seq).to(dev), {k: torch.from_numpy(v).to(dev) for k, v in d.items()}
    params = list(net.parameters())
    out = [torch.zeros_like(p) for p in params]
    pick = np.random.default_rng(seed).choice(len(d["act"]), min(decisions, len(d["act"])), replace=False)
    net.train()
    for r in pick:
        rows = torch.tensor([int(r)], device=dev)
        logits, _ = A.forward_batch(net, t, seq, edge, t["ep"][rows], rows, dev)
        lp = torch.log_softmax(logits, 1)[0, t["act"][rows][0]]
        for o, g in zip(out, torch.autograd.grad(lp, params, allow_unused=True)):
            if g is not None:
                o += g.detach() ** 2 / len(pick)
    return out


def ewc_setup(d, seed, factor, dev, decisions=1000):
    """Fisher weights and the strength at which the penalty gradient equals 0.5 x factor at None's displacement."""
    net = load(d, "A_none", dev)
    w = fisher(net, seed, dev, decisions=decisions)
    moved = load(d, "B_std_none", dev)
    norm = math.sqrt(sum(float(((f * (q - p).detach()) ** 2).sum()) for f, p, q in zip(w, net.parameters(), moved.parameters())))
    return w, 0.5 * factor / norm


# ------------------------------------------------------------------ training and evaluation

def load(d, model, dev):
    net = A.Agent(*(MODELS | OLD).get(model, spec(None, NONE))["inf"]).to(dev)
    net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
    return net


def train_one(seed, model, d, episodes=EPISODES, dev=None, decisions=1000):
    s, dev = MODELS[model], dev or ("cuda" if torch.cuda.is_available() else "cpu")
    ctx = contextlib.nullcontext()
    if s["ewc"] and not (d / model / "done.json").exists():
        with X.factory("standard"):
            w, lam = ewc_setup(d, seed, s["ewc"], dev, decisions)
        (d / model).mkdir(parents=True, exist_ok=True)
        (d / model / "ewc.json").write_text(json.dumps(dict(lam=lam)))
        ctx = penalty(w, lam)   # anchor = A also on resume: agent.train makes the optimizer before loading a checkpoint
    with X.factory(s["where"]), viewer(**s["view"]), ctx:
        return A.train(s["regime"], seed, episodes * s["length"], d / model, False,
                       init=s["start"] and d / s["start"] / "model.pt",
                       watch=("A", False) if s["start"] else None, where=s["inf"][0], window=s["inf"][1], lr=s["lr"], dev=dev)


def play_set(d, model, g, dev, tag, n):
    s = (MODELS | OLD)[model]
    net = load(d, model, dev)
    net.eval()
    out = []
    with X.factory(s["where"]), viewer(**s["view"]):
        for a in range(0, n, 250):
            ids = range(a, min(n, a + 250))
            hs = [A.stream_reference(g, False, tag, i // F.STREAM) for i in ids]
            out += list(A.costs(A.play(net, [F.episode(g, tag, i) for i in ids], hs, dev, True)[1]))
    return np.array(out)


def evals(groups):
    """(model, regime) pairs to evaluate."""
    out = [(m, "A") for m in OLD]
    for g in groups:
        for m, s in GROUPS[g].items():
            out += [(m, "A")] + ([] if s["regime"] == "A" else [(m, "B")])
    return out


def evaluations(d, groups, dev=None, tag=TAG, n=N_EVAL):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache, done = d / "evaluations.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for m, g in evals(groups):
        if f"{m}|{g}" not in done:
            done[f"{m}|{g}"] = play_set(d, m, g, dev, tag, n)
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
    r = dict(seed=int(d.name[4:]), groups=list(groups), cost=e, forgetting={}, minutes={}, B0={}, lam={})
    for g in groups:
        for m, s in GROUPS[g].items():
            log = json.loads((d / m / "done.json").read_text())
            r["minutes"][m] = log["minutes"]
            if s["start"]:
                r["forgetting"][m] = 100 * (e[f"{m}|A"] / e[f"{s['start']}|A"] - 1)
                r["B0"][m] = log["log"][0]["val"]               # zero-shot validation cost
            if s["ewc"]:
                r["lam"][m] = json.loads((d / m / "ewc.json").read_text())["lam"]
    return r


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--model", choices=list(MODELS))
    pa.add_argument("--evaluate", nargs="+", choices=list(GROUPS))
    pa.add_argument("--out", default="runs")
    pa.add_argument("--episodes", type=int, default=EPISODES)
    pa.add_argument("--decisions", type=int, default=1000)
    pa.add_argument("--tag", default=TAG)
    pa.add_argument("--n", type=int, default=N_EVAL)
    pa.add_argument("--dev", default=None)
    a = pa.parse_args()
    dd = Path(a.out) / f"seed{a.seed}"
    if a.model:
        train_one(a.seed, a.model, dd, a.episodes, a.dev, a.decisions)
    if a.evaluate:
        evaluations(dd, a.evaluate, a.dev, a.tag, a.n)
        bad = checks(dd, a.evaluate)
        (dd / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (dd / "finished.json").write_text(json.dumps(dict(seed=a.seed, groups=a.evaluate, episodes=a.episodes, tag=a.tag)))
        print("checks:", "all passed" if not bad else bad, flush=True)
