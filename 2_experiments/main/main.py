"""Main run (PAPER_IDEA.md, section 5e): does writing the speed estimate relative to the factory (R) prevent forgetting?
Hidden change, A -> B, window 5, test set `main`. Seeds 200-219; every seed fully finished at the stopping time counts.

Agents (A agents are trained in the standard factory; "slower" changes only B)
  None         no estimate                          Frozen   None, GNN frozen while learning B
  Estimate     plain estimate in the graph          Replay   None, 20% of B's streams are A streams
  R            estimate minus the factory median    One      true log(own speed x slowdown), one column
                                                    Two      the same information: true own speed + mark
Factories: standard (fast machines 3x), slower (fast 9x, slow 3x).

RULES FIXED BEFORE RUNNING
  Forgetting = 100 x (cost in A after B / cost in A before B - 1), same agent, test set `main`.
  C1 None - R (standard)   C2 Estimate - R (slower)   C3 None - R (slower)   C4 Frozen - R (standard)
  C5 Two - One (standard)
  Two-sided exact sign-flip test per claim, Holm correction over C1-C5.
  CONFIRMED: corrected p < 0.05; mean and median difference >= 3 points; the better agent at most 1% worse in B and
  at most 1% worse in A before B (one-sided 95% upper bound of the per-seed % difference). PARTLY CONFIRMED: mean
  difference >= 3 but another condition fails. Otherwise NOT CONFIRMED.
  Fewer than 8 finished seeds: no claim can be confirmed (smallest p = 2/2^n). Fewer than 10: PRELIMINARY.
  Mechanism: distance = mean distance (log units) of the written values (column 6, every decision, B test episodes)
  outside the 1st-99th percentile of the same agent type's values in its A agent's A test episodes, same seed.
  Spearman rho between distance and forgetting over Estimate and R units (2 factories x seeds); bootstrap over seeds.
  SUPPORTED if rho >= 0.5 and the 95% interval is above 0. Wording: "consistent with", never "proves".
  Secondary: R vs Replay "as good" if the 95% interval of (R - Replay) is below 2; collapses (forgetting > 50);
  medians and 20% trimmed means of every difference; within-group rho (exploratory). No seed removed.
Command lines:  python main.py --seed 200 --model A_rel      python main.py --seed 200 --evaluate
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

import agent as A
import fixes as X
import fjsp as F
import repeats as R

SEEDS = list(range(200, 220))
TAG, N_EVAL = "main", 1000
NONE, EST, REL = (None, 0), ("graph", 5), ("graph", "relative5")
ONE, TWO = ("graph", "joined"), ("graph", "split")
REPLAY = ("B", "B", "B", "B", "A")
# name -> (factory, information, A agent it continues from, options)
MODELS = {
    "A_none": ("standard", NONE, None, {}), "A_est": ("standard", EST, None, {}),
    "A_rel": ("standard", REL, None, {}), "A_true": ("standard", TWO, None, {}),
    "B_std_none": ("standard", NONE, "A_none", {}), "B_std_est": ("standard", EST, "A_est", {}),
    "B_std_rel": ("standard", REL, "A_rel", {}),
    "B_std_frozen": ("standard", NONE, "A_none", dict(freeze_gnn=True)),
    "B_std_replay": ("standard", NONE, "A_none", dict(regime=REPLAY)),
    "B_std_one": ("standard", ONE, "A_true", {}), "B_std_two": ("standard", TWO, "A_true", {}),
    "B_slow_none": ("slower", NONE, "A_none", {}), "B_slow_est": ("slower", EST, "A_est", {}),
    "B_slow_rel": ("slower", REL, "A_rel", {}),
}
ARMS = {m[2:]: (f, start, m) for m, (f, _, start, _) in MODELS.items() if m.startswith("B_")}   # arm -> factory, A, B
CLAIMS = {"C1": ("std_none", "std_rel"), "C2": ("slow_est", "slow_rel"), "C3": ("slow_none", "slow_rel"),
          "C4": ("std_frozen", "std_rel"), "C5": ("std_two", "std_one")}          # (forgets more, forgets less)
RECORDED = {"std_est", "std_rel", "slow_est", "slow_rel"}                       # written values kept (mechanism)
MIN_SEEDS, FULL_SEEDS, MIN_D, MAX_WORSE, AS_GOOD, COLLAPSE, RHO = 8, 10, 3.0, 1.0, 2.0, 50.0, 0.5


def info(model):
    return MODELS[model][1]


def train_one(seed, model, d, episodes, dev=None, **k):
    where, inf, start, opt = MODELS[model]
    opt = dict(opt)
    regime = opt.pop("regime", model[0])
    with X.factory(where):
        return A.train(regime, seed, episodes, d / model, False, init=start and d / start / "model.pt",
                       watch=("A", False) if start else None, where=inf[0], window=inf[1], dev=dev, **opt, **k)


def play_set(net, regime, dev, tag, n, record=None):
    net.eval()
    cost = []
    for a in range(0, n, 250):
        ids = range(a, min(n, a + 250))
        sc = [F.episode(regime, tag, i) for i in ids]
        hs = [A.stream_reference(regime, False, tag, i // F.STREAM) for i in ids]
        cost += list(A.costs(A.play(net, sc, hs, dev, True, record=record)[1]))
    return np.array(cost)


def jobs():
    """(key, model, factory, regime, record): every evaluation of a seed."""
    out = []
    for arm, (f, a, b) in ARMS.items():
        rec = arm in RECORDED
        out += [(f"{a}|A", a, "standard", "A", rec), (f"{b}|A", b, f, "A", False), (f"{b}|B", b, f, "B", rec)]
    return list(dict.fromkeys(out))


def evaluations(d, dev=None, tag=TAG, n=N_EVAL):
    """Costs (and written values where needed) of every agent. Continues if interrupted. Nothing is printed."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = d / "evaluations.npz"
    done = {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for key, model, where, g, rec in jobs():
        if key in done:
            continue
        net = A.Agent(*info(model)).to(dev)
        net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
        r = [] if rec else None
        with X.factory(where):
            done[key] = play_set(net, g, dev, tag, n, r)
        if rec:
            done["values|" + key] = np.concatenate([x.ravel() for x in r]).astype(np.float32)
        np.savez(d / "evaluations_tmp.npz", **done)
        (d / "evaluations_tmp.npz").replace(cache)
    return done


def checks(d):
    """Automatic checks that show no forgetting: every training complete, no NaN, every cost >= 1."""
    bad = []
    for m in MODELS:
        f = d / m / "done.json"
        if not f.exists():
            bad.append(f"{m}: not finished")
            continue
        r = json.loads(f.read_text())
        nums = [v for x in r["log"] for k, v in x.items() if isinstance(v, float)]
        if not all(math.isfinite(v) for v in nums):
            bad.append(f"{m}: NaN or inf in the training log")
    e = d / "evaluations.npz"
    if e.exists():
        with np.load(e) as z:
            ev = dict(z)
        for k, v in ev.items():
            if not np.all(np.isfinite(v)):
                bad.append(f"{k}: NaN in evaluation")
            elif not k.startswith("values|") and v.min() < 1 - 1e-6:
                bad.append(f"{k}: cost below the lower bound")
    else:
        bad.append("evaluations missing")
    return bad


def distance(values, a_values):
    lo, hi = np.percentile(a_values, [1, 99])
    return float((np.maximum(lo - values, 0) + np.maximum(values - hi, 0)).mean())


def seed_row(d):
    with np.load(d / "evaluations.npz") as z:
        e = dict(z)
    m = lambda k: float(e[k].mean())
    r = dict(seed=int(d.name[4:]))
    for arm, (f, a, b) in ARMS.items():
        r[f"A0_{arm}"], r[f"A1_{arm}"], r[f"B1_{arm}"] = m(f"{a}|A"), m(f"{b}|A"), m(f"{b}|B")
        r[f"F_{arm}"] = 100 * (r[f"A1_{arm}"] / r[f"A0_{arm}"] - 1)
        if arm in RECORDED:
            r[f"dist_{arm}"] = distance(e[f"values|{b}|B"], e[f"values|{a}|A"])
    return r


def sign_flip(d):
    """Exact two-sided sign-flip test of mean(d) = 0."""
    d = np.asarray(d, float)
    s = np.array(list(itertools.product((1, -1), repeat=len(d))), np.int8)
    return float(np.mean(np.abs(s @ d) >= abs(d.sum()) - 1e-9))


def holm(p):
    order, out, run = sorted(p, key=p.get), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def spearman(x, y):
    from scipy import stats
    return float(stats.spearmanr(x, y)[0])


def boot_rho(rows, units, reps=10000, seed=0):
    """Spearman rho over units (arm list), with a 95% bootstrap interval over seeds."""
    g = np.random.default_rng(seed)
    x = np.array([[r[f"dist_{u}"] for u in units] for r in rows])
    y = np.array([[r[f"F_{u}"] for u in units] for r in rows])
    rho = spearman(x.ravel(), y.ravel())
    bs = []
    for _ in range(reps):
        i = g.integers(0, len(rows), len(rows))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearman(x[i].ravel(), y[i].ravel()))
    return [round(rho, 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def analyse(rows):
    """The fixed analysis on every fully finished seed."""
    from scipy import stats
    n = len(rows)
    g = lambda k: np.array([r[k] for r in rows])
    pct = lambda x, y: 100 * (g(x) / g(y) - 1)
    out = dict(seeds=sorted(r["seed"] for r in rows), n=n,
               status="PRELIMINARY" if n < FULL_SEEDS else "FULL")
    if n < MIN_SEEDS:
        out["status"] = "TOO FEW SEEDS: no claim can be confirmed"
    out["forgetting"] = {a: R.interval(g("F_" + a)) for a in ARMS}
    out["forgetting_median"] = {a: round(float(np.median(g("F_" + a))), 2) for a in ARMS}
    out["collapses"] = {a: int((g("F_" + a) > COLLAPSE).sum()) for a in ARMS}
    out["cost_in_B"] = {a: R.interval(g("B1_" + a)) for a in ARMS}
    out["cost_in_A_before_B"] = {a: R.interval(g("A0_" + a)) for a in ARMS}
    p = {c: sign_flip(g("F_" + w) - g("F_" + b)) for c, (w, b) in CLAIMS.items()}
    ph = holm(p)
    out["claims"] = {}
    for c, (w, b) in CLAIMS.items():
        d = g("F_" + w) - g("F_" + b)
        worse_B = R.interval(pct("B1_" + b, "B1_" + w), 0.95)[2]
        worse_A = R.interval(pct("A0_" + b, "A0_" + w), 0.95)[2] if np.ptp(pct("A0_" + b, "A0_" + w)) > 0 \
            else float(pct("A0_" + b, "A0_" + w).mean())
        ok = dict(p=ph[c] < 0.05, mean=d.mean() >= MIN_D, median=np.median(d) >= MIN_D,
                  B=worse_B <= MAX_WORSE, A=worse_A <= MAX_WORSE)
        if all(ok.values()) and n >= MIN_SEEDS:
            v = "CONFIRMED"
        elif ok["mean"]:
            v = "PARTLY CONFIRMED"
        else:
            v = "NOT CONFIRMED"
        out["claims"][c] = dict(verdict=v, compared=f"{w} - {b}", D=R.interval(d), D_median=round(float(np.median(d)), 2),
                                D_trimmed=round(float(stats.trim_mean(d, 0.2)), 2), in_seeds=f"{int((d > 0).sum())}/{n}",
                                p=round(p[c], 4), p_holm=round(ph[c], 4), worse_in_B_upper=round(worse_B, 2),
                                worse_in_A_before_B_upper=round(float(worse_A), 2), conditions=ok)
    d = g("F_std_rel") - g("F_std_replay")
    out["R_vs_replay"] = dict(D=R.interval(d), as_good=bool(R.interval(d)[2] < AS_GOOD),
                              D_median=round(float(np.median(d)), 2))
    units = sorted(RECORDED)
    rho = boot_rho(rows, units)
    out["mechanism"] = dict(rho=rho, verdict="SUPPORTED (consistent with the explanation)" if rho[0] >= RHO and rho[1] > 0
                            else "NOT SUPPORTED", distance={u: R.interval(g("dist_" + u)) for u in units},
                            within_group_exploratory={u: boot_rho(rows, [u]) if np.ptp(g("dist_" + u)) > 0 else None
                                                      for u in units})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--out", default="runs")
    p.add_argument("--episodes", type=int, default=51200)
    p.add_argument("--tag", default=TAG)
    p.add_argument("--n", type=int, default=N_EVAL)
    a = p.parse_args()
    d = Path(a.out) / f"seed{a.seed}"
    d.mkdir(parents=True, exist_ok=True)
    if a.model:
        train_one(a.seed, a.model, d, a.episodes, verbose=False)
    if a.evaluate:
        evaluations(d, tag=a.tag, n=a.n)
        bad = checks(d)
        (d / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (d / "finished.json").write_text(json.dumps(dict(seed=a.seed, episodes=a.episodes, tag=a.tag)))
        print("checks:", "all passed" if not bad else bad, flush=True)
