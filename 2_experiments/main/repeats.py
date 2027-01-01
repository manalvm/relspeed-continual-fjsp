"""Stage 3b: is forgetting larger when the change is hidden? 30 new training seeds, A -> B, tested on A.

Per seed: A (from scratch), then A fine-tuned on B with the change hidden (AB_hidden) or flagged (AB_flagged).
Both start from the same A model. Seeds 0-3 suggested the question, so they are not used here.
Evaluation uses the fresh scenario set `repeat`.

RULES FIXED BEFORE RUNNING
  Primary: in how many seeds does the hidden version forget more? Two-sided exact sign test, 5%: 21 of 30 needed.
  Always reported: mean difference with its 95% interval, medians, every seed. No seed is ever removed.
  No result is computed until all seeds are finished.
  Stage 4 planning, in each version:
    forgetting exists    mean >= 3 points and lower 95% bound above 0
    stable enough        SD / mean <= 0.57 (with 20 seeds the mean is then known to about +-25%)
Command line:  python repeats.py --seed 100 --out runs
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import agent as A
import fjsp as F

SEEDS = list(range(100, 130))
VERSIONS = {"hidden": False, "flagged": True}
TAG, N = "repeat", 1000
MAX_CV = 0.57


def train_all(seed, out, episodes, dev=None):
    d = Path(out) / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    for name, regime, f, init in [("A", "A", False, None)] + [(f"AB_{v}", "B", f, "A") for v, f in VERSIONS.items()]:
        if not (d / name / "done.json").exists():
            print(f"--- seed {seed}: training {name} ---", flush=True)
        A.train(regime, seed, episodes, d / name, f, init=init and d / init / "model.pt",
                watch=("A", False) if init else None, dev=dev)
    return d


def play_set(net, regime, flagged, dev, force_flag=False, n=N):
    """Cost and share of operations put on fast machines, per episode. The correct reference history is given.
    force_flag: the fast machines are marked although the regime is A (only the mark changes, not the factory)."""
    net.eval()
    cost, fast = [], []
    for a in range(0, n, 250):
        ids = range(a, min(n, a + 250))
        sc = [F.episode(regime, TAG, i, flagged) for i in ids]
        if force_flag:
            for s in sc:
                s.flag = [int(x == 0) for x in s.types]
        hs = [A.stream_reference(regime, flagged, TAG, i // F.STREAM) for i in ids]
        envs = A.play(net, sc, hs, dev, True)[1]
        cost += list(A.costs(envs))
        fast += [np.mean([F.TYPES[x[2]] == 0 for x in e.schedule]) for e in envs]
    return np.array([cost, fast])


def evaluations(d, dev=None, n=N):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = d / "evaluations.npz"
    done = dict(np.load(cache)) if cache.exists() else {}

    def save(key, name, *a, **kw):
        if key not in done:
            net = A.Agent().to(dev)
            net.load_state_dict(torch.load(d / name / "model.pt", map_location=dev)["net"])
            done[key] = play_set(net, *a, dev, n=n, **kw)
            tmp = d / "evaluations_tmp.npz"
            np.savez(tmp, **done)
            tmp.replace(cache)

    save("A|in A", "A", "A", False)
    save("A|in A, mark forced", "A", "A", False, force_flag=True)
    for v, f in VERSIONS.items():
        save(f"AB_{v}|in A", f"AB_{v}", "A", False)
        save(f"AB_{v}|in A, mark forced", f"AB_{v}", "A", False, force_flag=True)
        save(f"AB_{v}|in B", f"AB_{v}", "B", f)
    return done


def seed_row(d):
    """Everything reported for one seed. Forgetting is in points: percent of the same seed's A agent's cost in A."""
    e = dict(np.load(d / "evaluations.npz"))
    m = lambda k: float(e[k][0].mean())
    base = m("A|in A")
    r = dict(seed=int(d.name[4:]), cost_A=base, A_mark_forced=100 * (m("A|in A, mark forced") / base - 1),
             fast_share_A=float(e["A|in A"][1].mean()))
    for v in VERSIONS:
        log = json.loads((d / f"AB_{v}" / "done.json").read_text())["log"]
        w = np.array([x["watch"] for x in log])
        late = w[1:][np.array([x["episode"] for x in log[1:]]) > log[-1]["episode"] / 2]
        r[f"forgetting_{v}"] = 100 * (m(f"AB_{v}|in A") / base - 1)
        r[f"mark_forced_{v}"] = 100 * (m(f"AB_{v}|in A, mark forced") / base - 1)
        r[f"late_average_{v}"] = 100 * (late.mean() / w[0] - 1)            # validation set, second half of training
        r[f"cost_in_B_{v}"] = m(f"AB_{v}|in B")
        r[f"fast_share_{v}"] = float(e[f"AB_{v}|in A"][1].mean())
    return r


def sign_test(wins, n):
    """Two-sided exact p-value for `wins` out of n against a fair coin."""
    k = max(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def interval(x, level=0.975):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(level, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 2) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def analyse(rows, expected):
    """The fixed analysis. Refuses to run on an incomplete set of seeds."""
    if sorted(r["seed"] for r in rows) != sorted(expected):
        raise ValueError("not all seeds are finished: no result is computed")
    g = lambda k: np.array([r[k] for r in rows])
    out = {}
    for name, key in (("end_of_training", "forgetting"), ("late_average", "late_average"), ("mark_forced", "mark_forced")):
        h, f = g(f"{key}_hidden"), g(f"{key}_flagged")
        wins, n = int((h > f).sum()), int((h != f).sum())
        out[name] = dict(hidden_worse_in=f"{wins}/{n}", p_sign_test=round(sign_test(wins, n), 4),
                         hidden=interval(h), flagged=interval(f), difference=interval(h - f),
                         median_hidden=round(float(np.median(h)), 2), median_flagged=round(float(np.median(f)), 2),
                         sd_hidden=round(float(h.std(ddof=1)), 2), sd_flagged=round(float(f.std(ddof=1)), 2))
    x = out["end_of_training"]
    wins = int(x["hidden_worse_in"].split("/")[0])
    sig = x["p_sign_test"] < 0.05
    n = len(rows)
    out["primary"] = ("hidden forgets more in most seeds" if sig and wins > n / 2 else
                      "flagged forgets more in most seeds" if sig else "not confirmed in either direction")
    out["stage4"] = {}
    for v in VERSIONS:
        mean, low, _ = x[v]
        cv = x[f"sd_{v}"] / mean if mean > 0 else math.inf
        out["stage4"][v] = dict(forgetting_exists=bool(mean >= 3 and low > 0), sd_over_mean=round(cv, 2),
                                stable_enough=bool(cv <= MAX_CV))
    out["stage4"]["ready"] = all(out["stage4"][v][k] for v in VERSIONS for k in ("forgetting_exists", "stable_enough"))
    out["A_agent_mark_forced"] = interval(g("A_mark_forced"))
    out["cost_in_B_hidden_minus_flagged_percent"] = interval(100 * (g("cost_in_B_hidden") / g("cost_in_B_flagged") - 1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--episodes", type=int, default=51200)
    a = p.parse_args()
    t = time.time()
    d = train_all(a.seed, a.out, a.episodes)
    evaluations(d)
    (d / "finished.json").write_text(json.dumps(dict(seed=a.seed, episodes=a.episodes)))
    print(f"seed {a.seed} finished ({(time.time() - t) / 60:.1f} min in this session)", flush=True)
