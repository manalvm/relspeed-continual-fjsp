"""5g Stage 3 (DESIGN_LOG, "Stage 3 rule LOCKED", 20 December 2026): F2 in the factory, seeds 900-909, GPU.

The factory code (main/agent.py, fjsp.py, fixes.py, main.py) is NOT edited. This module adds two machine encodings
to agent.Viewer at import time; every other encoding is unchanged:
  f2     window-5 estimate e_m; value = log1p(nominal time left on the machine's current operation x exp(e_m)),
         minus its median over the machines at that step. Written in machine column 3; columns 4 and 6 set to 0;
         column 7 (staleness) kept.
  f2abs  the same value without the median, standardized with its A mean and SD and mapped to F2's A mean and SD
         (constants below: reference rule, tag `f2scale`, regime A, standard factory, fixed before training).
Training method: the factory protocol of 5e (agent.py PPO, 51,200 episodes per stage, B continues from A).
"""
import argparse
import json
import math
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

PROTOCOL = "factory protocol of 5e: agent.py PPO, 51,200 episodes per stage, B continues from the A weights"
F2_MEAN, F2_SD, ABS_MEAN, ABS_SD = None, None, None, None   # set below, fixed before training
M = 5
_init, _obs = A.Viewer.__init__, A.Viewer.obs


def raw_f2(view):
    """(M,) log1p(nominal time left x exp(estimate)) for the first M machines, from the viewer's own state."""
    e = view.env
    left = np.array([max(e.est[m] - e.t, 0.0) if e.cur[m] is not None else 0.0 for m in range(e.M)])
    est = np.array([sum(r) / len(r) if r else 0.0 for r in view.ratios])
    return np.log1p(left * np.exp(est))


def init(self, env, history=None, window=0):
    self.f2 = window if window in ("f2", "f2abs") else None
    _init(self, env, history, 5 if self.f2 else window)


def obs(self):
    out = _obs(self)
    if not getattr(self, "f2", None):
        return out
    mach = out[1]
    y = raw_f2(self)
    mach[:, 3] = y - np.median(y) if self.f2 == "f2" else (y - ABS_MEAN) / ABS_SD * F2_SD + F2_MEAN
    mach[:, 4] = 0.0
    mach[:, 6] = 0.0
    return out


A.Viewer.__init__, A.Viewer.obs = init, obs

FORMS = {"none": (None, 0), "est": ("graph", 5), "rel": ("graph", "relative5"), "f2": ("graph", "f2"),
         "f2abs": ("graph", "f2abs")}
MODELS = {f"A_{f}": ("standard", f, None) for f in FORMS}
for f in FORMS:
    MODELS[f"B_std_{f}"] = ("standard", f, f"A_{f}")
    MODELS[f"B_slow_{f}"] = ("slower", f, f"A_{f}")
ARMS = {m[2:]: (fa, start, m) for m, (fa, _, start) in MODELS.items() if m.startswith("B_")}
CLAIMS = {"T1": "std_rel", "T2": "slow_rel", "T3": "std_est", "T4": "slow_est", "T5": "std_none", "T6": "slow_none",
          "T7": "std_f2abs", "T8": "slow_f2abs"}
F2_OF = lambda arm: arm.split("_")[0] + "_f2"
SEEDS = list(range(900, 910))
TAG, N_EVAL, EPISODES = "stage3", 1000, 51200
MIN_D, SHARE, MAX_WORSE, MIN_SEEDS, COLLAPSE = 3.0, 0.8, 1.0, 8, 50.0


def scale_values(streams=20, tag="f2scale"):
    """F2 and absolute values over all decisions of the reference rule in A (standard factory)."""
    f2, ab = [], []
    with X.factory("standard"):
        for k in range(streams):
            h = A.stream_reference("A", False, tag, k)
            for i in range(F.STREAM):
                env = F.Env(F.episode("A", tag, k * F.STREAM + i))
                v, act = A.Viewer(env, h, 5), F.weighted_rule(*A.REFERENCE)
                while not env.done:
                    v.new_events()
                    y = raw_f2(v)
                    ab.append(y)
                    f2.append(y - np.median(y))
                    env.step(act(env))
    return np.concatenate(f2), np.concatenate(ab)


CONSTANTS = HERE / "stage3_constants.json"
if CONSTANTS.exists():
    F2_MEAN, F2_SD, ABS_MEAN, ABS_SD = json.loads(CONSTANTS.read_text())["values"]


def train_one(seed, model, d, episodes=EPISODES, dev=None, **k):
    where, form, start = MODELS[model]
    w, win = FORMS[form]
    with X.factory(where):
        return A.train(model[0], seed, episodes, d / model, False, init=start and d / start / "model.pt",
                       watch=("A", False) if start else None, where=w, window=win, dev=dev, **k)


def load(d, model, dev="cpu"):
    net = A.Agent(*FORMS[MODELS[model][1]]).to(dev)
    net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
    net.eval()
    return net


def play_set(net, regime, where, dev, tag=TAG, n=N_EVAL):
    """Greedy play on `n` test episodes; (cost = makespan / lower bound, raw makespan) per episode."""
    cost, raw = [], []
    with X.factory(where):
        for a in range(0, n, 250):
            ids = range(a, min(n, a + 250))
            sc = [F.episode(regime, tag, i) for i in ids]
            hs = [A.stream_reference(regime, False, tag, i // F.STREAM) for i in ids]
            envs = A.play(net, sc, hs, dev, True)[1]
            cost += [e.t / e.lb0 for e in envs]
            raw += [e.t for e in envs]
    return np.array(cost), np.array(raw)


def jobs():
    out = []
    for arm, (fa, a, b) in ARMS.items():
        out += [(a, "A", "standard"), (a, "B", fa), (b, "A", "standard"), (b, "B", fa)]
    return list(dict.fromkeys(out))


def evaluations(d, dev=None, tag=TAG, n=N_EVAL):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache, done = d / "evaluations.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for model, g, fa in jobs():
        key = f"{model}|{g}|{fa}"
        if key in done:
            continue
        done[key], done["raw|" + key] = play_set(load(d, model, dev), g, fa, dev, tag, n)
        np.savez(d / "evaluations_tmp.npz", **done)
        (d / "evaluations_tmp.npz").replace(cache)
    flat = lambda net: torch.cat([p.detach().cpu().ravel() for p in net.parameters()])
    w = {arm: float((flat(load(d, b)) - flat(load(d, a))).norm() / flat(load(d, a)).norm()) for arm, (_, a, b) in ARMS.items()}
    (d / "weights.json").write_text(json.dumps(w))
    return done


def checks(d):
    bad = [f"{m}: not finished" for m in MODELS if not (d / m / "done.json").exists()]
    if not (d / "evaluations.npz").exists() or not (d / "weights.json").exists():
        return bad + ["evaluations missing"]
    with np.load(d / "evaluations.npz") as z:
        bad += [f"{k}: missing" for k in sorted({f"{m}|{g}|{fa}" for m, g, fa in jobs()} - set(z.files))]
        bad += [f"{k}: invalid" for k in z.files if not np.all(np.isfinite(z[k])) or z[k].min() <= 0]
    return bad


def seed_row(d):
    with np.load(d / "evaluations.npz") as z:
        e = {k: float(z[k].mean()) for k in z.files}
    w = json.loads((d / "weights.json").read_text())
    r = dict(seed=int(d.name[4:]))
    for arm, (fa, a, b) in ARMS.items():
        where = {"A0": (a, "A", "standard"), "A1": (b, "A", "standard"), "B0": (a, "B", fa), "B1": (b, "B", fa)}
        for k, (m, g, f) in where.items():
            r[f"{k}_{arm}"] = e[f"{m}|{g}|{f}"]
            r[f"raw{k}_{arm}"] = e[f"raw|{m}|{g}|{f}"]
        r[f"F_{arm}"] = 100 * (r[f"A1_{arm}"] / r[f"A0_{arm}"] - 1)
        r[f"L_{arm}"] = 100 * (r[f"B0_{arm}"] / r[f"B1_{arm}"] - 1)
        r[f"W_{arm}"] = w[arm]
    return r


def interval(x, level=0.975):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(level, len(x) - 1) * x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else 0.0
    return [round(float(v), 2) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(d):
    import itertools
    d = np.asarray(d, float)
    s = np.array(list(itertools.product((1, -1), repeat=len(d))), np.int8)
    return float(np.mean(np.abs(s @ d) >= abs(d.sum()) - 1e-9))


def holm(p):
    order, out, run = sorted(p, key=p.get), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def analyse(rows):
    n = len(rows)
    g = lambda k: np.array([r[k] for r in rows])
    mean = lambda k: round(float(g(k).mean()), 4)
    collapsed = {a: int((g("F_" + a) > COLLAPSE).sum()) for a in ARMS}
    out = dict(protocol=PROTOCOL, seeds=sorted(r["seed"] for r in rows), n=n,
               status="FULL" if n >= 10 else ("PRELIMINARY" if n >= MIN_SEEDS else "TOO FEW SEEDS"),
               stop=[f"{a}: collapses in {c} of {n} seeds" for a, c in collapsed.items() if c > n / 2],
               forgetting={a: interval(g("F_" + a)) for a in ARMS},
               forgetting_median={a: round(float(np.median(g("F_" + a))), 2) for a in ARMS}, collapses=collapsed,
               cost={a: {k: mean(f"{k}_{a}") for k in ("A0", "A1", "B0", "B1")} for a in ARMS},
               raw_makespan={a: {k: mean(f"raw{k}_{a}") for k in ("A0", "A1", "B0", "B1")} for a in ARMS},
               L={a: mean("L_" + a) for a in ARMS}, W={a: mean("W_" + a) for a in ARMS})
    d = {c: g("F_" + o) - g("F_" + F2_OF(o)) for c, o in CLAIMS.items()}
    p = {c: sign_flip(x) for c, x in d.items()}
    ph = holm(p)
    out["claims"] = {}
    for c, o in CLAIMS.items():
        f2 = F2_OF(o)
        wA = interval(100 * (g("A0_" + f2) / g("A0_" + o) - 1), 0.95)[2]
        ok = dict(p=ph[c] < 0.05, mean=d[c].mean() >= MIN_D, median=np.median(d[c]) >= MIN_D,
                  seeds=(d[c] > 0).sum() >= math.ceil(SHARE * n), A_before_B=wA <= MAX_WORSE)
        v = "CONFIRMED" if all(ok.values()) and n >= MIN_SEEDS else ("PARTLY CONFIRMED" if ok["mean"] else "NOT CONFIRMED")
        out["claims"][c] = dict(verdict=v, compared=f"{o} - {f2}", D=interval(d[c]), D_median=round(float(np.median(d[c])), 2),
                                F2_wins=f"{int((d[c] > 0).sum())}/{n}", p=round(p[c], 4), p_holm=round(ph[c], 4),
                                worse_in_A_before_B_upper=wA, conditions={k: bool(x) for k, x in ok.items()})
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
    assert F2_MEAN is not None, "stage3_constants.json missing"
    dd = Path(a.out) / f"seed{a.seed}"
    dd.mkdir(parents=True, exist_ok=True)
    if a.model:
        train_one(a.seed, a.model, dd, a.episodes, a.dev)
    if a.evaluate:
        evaluations(dd, a.dev, a.tag, a.n)
        bad = checks(dd)
        (dd / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (dd / "finished.json").write_text(json.dumps(dict(seed=a.seed, episodes=a.episodes, tag=a.tag, protocol=PROTOCOL)))
        print("checks:", "all passed" if not bad else bad, flush=True)
