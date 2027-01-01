"""Extra experiments for the course brief (20 December 2026). Factory, GNN + GRU + PPO, the 5e protocol.
Starts from the trained 5e agents (seeds 200-211). main/*.py is not edited.

1. Sequence A -> B -> C. C = "majority" slowdown: machines 0, 1, 2 three times slower, 3 and 4 unchanged.
   C_x continues from the 5e agent B_std_x (x = none, est, rel). Retention of A and of B is measured after C.
2. Periodic retraining baseline. S_rel = an R agent trained from scratch on B (standard), same budget.
   Compared with B_std_rel (R that continued from A) and with keeping two specialists (A_rel for A, S_rel for B).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MAIN = HERE / "main" if (HERE / "main" / "agent.py").exists() else HERE.parent / "main"
sys.path.insert(0, str(HERE if (HERE / "agent.py").exists() else MAIN))
import agent as A                                          # noqa: E402
import fixes as X                                          # noqa: E402
import fjsp as F                                           # noqa: E402

X.B_CHANGE["majority"] = (3, 3, 3, 1, 1)                   # added at import; fixes.py unchanged
FORMS = {"none": (None, 0), "est": ("graph", 5), "rel": ("graph", "relative5")}
OLD = [f"A_{f}" for f in FORMS] + [f"B_std_{f}" for f in FORMS]          # 5e checkpoints used
MODELS = {f"C_{f}": ("majority", f, f"B_std_{f}") for f in FORMS}       # name -> (factory, form, start)
MODELS["S_rel"] = ("standard", "rel", None)
REGIMES = {"A": ("standard", "A"), "B": ("standard", "B"), "C": ("majority", "B")}   # name -> (factory, regime)
EVALS = [(m, g) for f in FORMS for m in (f"A_{f}", f"B_std_{f}", f"C_{f}") for g in "ABC"] + [("S_rel", "A"), ("S_rel", "B")]
SEEDS = list(range(200, 212))
TAG, N_EVAL, EPISODES = "final", 500, 51200
PROTOCOL = "5e factory protocol: agent.py PPO, 51,200 episodes per stage"


def form_of(model):
    return model.split("_")[-1]


def train_one(seed, model, d, episodes=EPISODES, dev=None, **k):
    fac, form, start = MODELS[model]
    w, win = FORMS[form]
    with X.factory(fac):
        return A.train("B", seed, episodes, d / model, False, init=start and d / start / "model.pt",
                       watch=("A", False), where=w, window=win, dev=dev, **k)


def load(d, model, dev="cpu"):
    net = A.Agent(*FORMS[form_of(model)]).to(dev)
    net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
    net.eval()
    return net


def play_set(net, g, dev, tag=TAG, n=N_EVAL):
    fac, regime = REGIMES[g]
    cost, raw = [], []
    with X.factory(fac):
        for a in range(0, n, 250):
            ids = range(a, min(n, a + 250))
            sc = [F.episode(regime, f"{tag}-{g}", i) for i in ids]
            hs = [A.stream_reference(regime, False, f"{tag}-{g}", i // F.STREAM) for i in ids]
            envs = A.play(net, sc, hs, dev, True)[1]
            cost += [e.t / e.lb0 for e in envs]
            raw += [e.t for e in envs]
    return np.array(cost), np.array(raw)


def evaluations(d, dev=None, tag=TAG, n=N_EVAL):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache, done = d / "evaluations.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for m, g in EVALS:
        if f"{m}|{g}" in done:
            continue
        done[f"{m}|{g}"], done[f"raw|{m}|{g}"] = play_set(load(d, m, dev), g, dev, tag, n)
        np.savez(d / "evaluations_tmp.npz", **done)
        (d / "evaluations_tmp.npz").replace(cache)
    return done


def checks(d):
    bad = [f"{m}: missing" for m in OLD + list(MODELS) if not (d / m / "model.pt").exists()]
    bad += [f"{m}: not finished" for m in MODELS if not (d / m / "done.json").exists()]
    if not (d / "evaluations.npz").exists():
        return bad + ["evaluations missing"]
    with np.load(d / "evaluations.npz") as z:
        bad += [f"{m}|{g}: missing" for m, g in EVALS if f"{m}|{g}" not in z.files]
        bad += [f"{k}: invalid" for k in z.files if not np.all(np.isfinite(z[k])) or z[k].min() <= 0]
    return bad


def seed_row(d):
    with np.load(d / "evaluations.npz") as z:
        e = {k: float(z[k].mean()) for k in z.files}
    r = dict(seed=int(d.name[4:]))
    for f in FORMS:
        for stage in ("A", "B_std", "C"):
            for g in "ABC":
                r[f"{f}|{stage}|{g}"] = e[f"{stage}_{f}|{g}"]
                r[f"raw|{f}|{stage}|{g}"] = e[f"raw|{stage}_{f}|{g}"]
    for g in "AB":
        r[f"S_rel|{g}"] = e[f"S_rel|{g}"]
        r[f"raw|S_rel|{g}"] = e[f"raw|S_rel|{g}"]
    logs = {m: json.loads((d / m / "done.json").read_text()) for m in list(MODELS) + ["B_std_rel"] if (d / m / "done.json").exists()}
    for m, lg in logs.items():
        r[f"minutes|{m}"] = lg["minutes"]
        r[f"curve|{m}"] = [[p["episode"], p["val"], p.get("watch", float("nan"))] for p in lg["log"]]
    return r


def interval(x):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else 0.0
    return [round(float(v), 3) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(x):
    import itertools
    x = np.asarray(x, float)
    s = np.array(list(itertools.product((1, -1), repeat=len(x))), np.int8)
    return round(float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-9)), 4)


def analyse(rows):
    g = lambda k: np.array([r[k] for r in rows])
    out = dict(protocol=PROTOCOL, seeds=[r["seed"] for r in rows], n=len(rows), test=f"{TAG}-<regime>, {N_EVAL} episodes")
    seq = {}
    for f in FORMS:
        a0, ab, ac = g(f"{f}|A|A"), g(f"{f}|B_std|A"), g(f"{f}|C|A")
        bb, bc = g(f"{f}|B_std|B"), g(f"{f}|C|B")
        c0, cc = g(f"{f}|B_std|C"), g(f"{f}|C|C")
        seq[f] = dict(
            cost_A_after_A=interval(a0), cost_A_after_B=interval(ab), cost_A_after_C=interval(ac),
            cost_B_after_B=interval(bb), cost_B_after_C=interval(bc),
            cost_C_before_C=interval(c0), cost_C_after_C=interval(cc),
            forgetting_A_after_B=interval(100 * (ab / a0 - 1)), forgetting_A_after_C=interval(100 * (ac / a0 - 1)),
            forgetting_B_after_C=interval(100 * (bc / bb - 1)), learning_in_C=interval(100 * (c0 / cc - 1)),
            average_cost_all_regimes_at_end=interval((ac + bc + cc) / 3),
            collapses_A_after_C=int((100 * (ac / a0 - 1) > 50).sum()))
    out["sequence"] = seq
    comp = {}
    for o in ("none", "est"):
        for k, (num, den) in {"forgetting_A_after_C": (f"|C|A", f"|A|A"), "forgetting_B_after_C": (f"|C|B", f"|B_std|B")}.items():
            d = 100 * (g(o + num) / g(o + den) - 1) - 100 * (g("rel" + num) / g("rel" + den) - 1)
            comp[f"{o}_minus_rel|{k}"] = dict(D=interval(d), median=round(float(np.median(d)), 3),
                                               rel_better=f"{int((d > 0).sum())}/{len(d)}", p=sign_flip(d))
    out["sequence_comparisons"] = comp
    sB, cB, sA, aA, cA = g("S_rel|B"), g("rel|B_std|B"), g("S_rel|A"), g("rel|A|A"), g("rel|B_std|A")
    out["retraining"] = dict(
        scratch_cost_B=interval(sB), continual_cost_B=interval(cB),
        scratch_minus_continual_B_pct=interval(100 * (sB / cB - 1)),
        scratch_cost_A=interval(sA), continual_cost_A=interval(cA), A_specialist_cost_A=interval(aA),
        continual_better_in_B=f"{int((cB < sB).sum())}/{len(sB)}", p_B=sign_flip(100 * (sB / cB - 1)),
        minutes_scratch=interval(g("minutes|S_rel")), minutes_continual=interval(g("minutes|B_std_rel")),
        note="Two specialists (A_rel for A, S_rel for B) need two models, twice the training, and must be told the regime; "
             "R continual is one model that is not told the regime.")
    return out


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
