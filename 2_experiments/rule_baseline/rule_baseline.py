"""Dispatching-rule baselines for the paper (21 December 2026). CPU only, no training. main/*.py is not edited.

Rules (all from fjsp.weighted_rule: earliest weighted finish time, may wait for a better busy machine):
  static    ignores speeds. Parameters tuned on regime A validation episodes, then kept for every regime.
  adaptive  multiplies each machine's nominal time by its estimated actual/nominal ratio: mean of the last 100
            finished operations of that machine, read from the SAME reference history the agents receive
            (10 episodes of the stream) and updated during the episode. Tuned on A validation episodes, then kept.
  oracle    knows every machine's true factor (own speed x regime slowdown x mean noise). Reference only.
  *_B       the same rule re-tuned on the new regime's validation set (it would need to be told of the change).
Tuning uses set "rulesel" (episodes 0..N_VAL-1); the test is the main experiment's set "main" (1,000 episodes per
regime, the same episodes and reference histories as the agents). Rules have no seed: one cost per regime.
Command line:  python rule_baseline.py [--n-val 300] [--n-test 1000] [--workers 10]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["FJSP_MAIN"] = "1"                     # opens the main test set for evaluation (no tuning on it)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "main"))
import numpy as np                                # noqa: E402
import agent as A                                 # noqa: E402
import fixes as X                                 # noqa: E402
import fjsp as F                                  # noqa: E402

REGIMES = {"A": ("standard", "A"), "B": ("standard", "B"), "B_larger": ("slower", "B")}
WINDOW = 100


def history_ratios(h, M):
    """Per machine, actual/nominal ratios of the finished operations in an encoded history (oldest first)."""
    out = [[] for _ in range(M)]
    for row in h[h[:, A.FINISH] == 1]:
        out[int(row[:A.SLOTS].argmax())].append(float(np.exp(row[-2])))
    return out


def adaptive(params, ratios):
    """weighted_rule whose per-machine scale is re-estimated before every decision."""
    est = [1.0] * len(ratios)
    inner = F.weighted_rule(*params, scale=est)
    seen = [0]

    def act(env):
        for t, m, kind, r in env.events[seen[0]:]:
            if kind == "finish":
                ratios[m].append(r)
        seen[0] = len(env.events)
        for m, x in enumerate(ratios):
            x = x[-WINDOW:]
            est[m] = sum(x) / len(x) if x else 1.0
        return inner(env)
    return act


def episode_costs(task):
    """Costs of several rules on one episode. task = (factory, regime, tag, i, [(kind, params), ...])."""
    fac, regime, tag, i, rules = task
    out = []
    with X.factory(fac):
        for kind, params in rules:
            sc = F.episode(regime, tag, i)
            if kind == "static":
                act = F.weighted_rule(*params)
            elif kind == "oracle":
                act = F.weighted_rule(*params, scale=[x * (1 + F.NOISE) for x in sc.mult])
            else:
                h = A.stream_reference(regime, False, tag, i // F.STREAM)
                act = adaptive(params, history_ratios(h, len(sc.types)))
            env = F.run(sc, act)
            out.append(env.t / env.lb0)
    return out


def costs(pool, fac, regime, tag, n, rules):
    """Array [n episodes, len(rules)]. Episodes of one stream go to one worker (cached reference history)."""
    tasks = [(fac, regime, tag, i, rules) for i in range(n)]
    return np.array(pool.map(episode_costs, tasks, chunksize=F.STREAM))


def tune(pool, fac, regime, n_val, kind):
    grid = [(kind, r) for r in F.RULES]
    c = costs(pool, fac, regime, "rulesel", n_val, grid).mean(0)
    k = int(c.argmin())
    return list(F.RULES[k]), float(c[k])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", default=str(HERE / "rule_result.json"))
    a = p.parse_args()
    t0 = time.time()
    res = dict(protocol=__doc__, n_val=a.n_val, n_test=a.n_test, tuned={}, test={})
    with Pool(a.workers) as pool:
        for kind in ("static", "adaptive", "oracle"):
            for g in ("A", "B", "B_larger"):
                if g != "A" and kind == "oracle":
                    continue
                fac, regime = REGIMES[g]
                res["tuned"][f"{kind}|{g}"] = tune(pool, fac, regime, a.n_val, kind)
                print(f"tuned {kind} on {g}: {res['tuned'][f'{kind}|{g}']}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        for g, (fac, regime) in REGIMES.items():
            rules = {f"{k}": (k, res["tuned"][f"{k}|A"][0]) for k in ("static", "adaptive", "oracle")}
            if g != "A":
                rules.update({f"{k}_B": (k, res["tuned"][f"{k}|{g}"][0]) for k in ("static", "adaptive")})
            c = costs(pool, fac, regime, "main", a.n_test, list(rules.values()))
            res["test"][g] = {name: float(c[:, j].mean()) for j, name in enumerate(rules)}
            print(g, {k: round(v, 4) for k, v in res["test"][g].items()}, f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("written", a.out)
