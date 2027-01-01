"""Stage 7: two fixes for the two failures of the speed estimate. Hidden change, A -> B, nothing frozen, window 5.

R  relative estimate: each machine's estimate minus the median estimate of its factory (log scale), in A and in B
W  spread: training in A gets random own speeds in the design range 0.65 to 1.54. In the equal-speed factory this is
   exactly the standard factory's A, so W's A agent is, by this rule, the standard Estimate A agent (A_est).

Factories (change in B; machines 0, 1 are of the fast type, 2-4 of the slow type)
  standard  B: machines 0, 1 x3                      seen before
  slower    B: 0, 1 x9; 2, 3, 4 x3                   seen before, suggested R
  equal     own speeds all 1; B: 0, 1 x3             seen before, suggested W
  h1        B: 0, 1 x4; 2, 3, 4 x2                   held out, for R
  h2        B: 0 x3, 1 x2.5, 2 x2, 3 x1.5, 4 x1      held out, for R
  h3        own speeds all 1; B: 0 and 2 x2.5        held out, for W
Lower bound: 0.65 x the smallest slowdown of any machine in that regime (Stage 5 and 6 follow the same rule).

RULES FIXED BEFORE RUNNING (PAPER_IDEA.md, section 5d), against Estimate on the same seeds (300-304)
  A held-out factory counts only if None forgets >= 5 points and Estimate >= 3 points there (means).
  The fix wins there if Estimate - fix >= 3 points in mean and median, and > 0 in at least 4 of 5 seeds.
  Two factories count: win both. One counts: win it ("supported by one factory"). None counts: UNINFORMATIVE.
  Also needed: R at most 2 points more forgetting in the standard factory; before B at most 1% worse than Estimate
  in the real A (R standard, W equal); at most 1% worse in B in every factory used (means).
  Factories that suggested a fix are reported but do not decide. No seed removed. No early look.
Command line:  python fixes.py --seed 300 --family std --out runs     (family std or eq: they share nothing)
"""
import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import agent as A
import fjsp as F
import repeats as R

SEEDS = list(range(300, 305))
MIN_NONE, MIN_EST, WIN, WINS, MAX_HARM, MAX_WORSE = 5.0, 3.0, 3.0, 4, 2.0, 1.0
NONE, EST, REL = (None, 0), ("graph", 5), ("graph", "relative5")
B_CHANGE = {"standard": (3, 3, 1, 1, 1), "slower": (9, 9, 3, 3, 3), "equal": (3, 3, 1, 1, 1),
            "h1": (4, 4, 2, 2, 2), "h2": (3, 2.5, 2, 1.5, 1), "h3": (2.5, 1, 2.5, 1, 1)}
EQUAL = ("equal", "h3")                                        # own speeds are all 1 (A and B)
STANDARD = F.Scenario
# name -> (family, factory, information, A agent it continues from)
MODELS = {
    "A_none": ("std", "standard", NONE, None), "A_est": ("std", "standard", EST, None), "A_rel": ("std", "standard", REL, None),
    "B_standard_est": ("std", "standard", EST, "A_est"), "B_standard_rel": ("std", "standard", REL, "A_rel"),
    "B_slower_est": ("std", "slower", EST, "A_est"), "B_slower_rel": ("std", "slower", REL, "A_rel"),
    "B_h1_none": ("std", "h1", NONE, "A_none"), "B_h1_est": ("std", "h1", EST, "A_est"), "B_h1_rel": ("std", "h1", REL, "A_rel"),
    "B_h2_none": ("std", "h2", NONE, "A_none"), "B_h2_est": ("std", "h2", EST, "A_est"), "B_h2_rel": ("std", "h2", REL, "A_rel"),
    "B_equal_w": ("std", "equal", EST, "A_est"), "B_h3_w": ("std", "h3", EST, "A_est"),
    "A_eq_none": ("eq", "equal", NONE, None), "A_eq_est": ("eq", "equal", EST, None),
    "B_equal_est": ("eq", "equal", EST, "A_eq_est"),
    "B_h3_none": ("eq", "h3", NONE, "A_eq_none"), "B_h3_est": ("eq", "h3", EST, "A_eq_est"),
}
FAMILIES = ("std", "eq")
# arm -> (factory, A model, B model)
ARMS = {f"{f}_{k}": (f, {"none": "A_none", "est": "A_est", "rel": "A_rel", "w": "A_est"}[k] if f not in EQUAL or k == "w"
                     else {"none": "A_eq_none", "est": "A_eq_est"}[k], f"B_{f}_{k}")
        for f, ks in (("standard", "est rel"), ("slower", "est rel"), ("h1", "none est rel"), ("h2", "none est rel"),
                      ("equal", "est w"), ("h3", "none est w")) for k in ks.split()}
FIX_FACTORIES = {"rel": ("h1", "h2"), "w": ("h3",)}
USED = {"rel": ("standard", "slower", "h1", "h2"), "w": ("equal", "h3")}


@contextlib.contextmanager
def factory(name):
    """Switches the simulator for everything inside the block; fjsp.py itself is unchanged."""
    if name not in B_CHANGE:
        raise ValueError(name)
    old = F.SPEED, F.Scenario

    class Scenario(STANDARD):
        def __init__(self, regime, *a, **k):
            super().__init__(regime, *a, **k)
            if regime == "B":
                self.regime_mult = [float(x) for x in B_CHANGE[name][:len(self.types)]]
                self.mult = [x * s for x, s in zip(self.regime_mult, self.speed)]
                assert not any(self.flag)
            if self.stream is not None:
                self.lb_factor = old[0][0] * min(self.regime_mult)

    A._REF.clear()                                                  # cached histories belong to one factory
    if name in EQUAL:
        F.SPEED = (1.0, 1.0)
    F.Scenario = Scenario
    try:
        yield
    finally:
        F.SPEED, F.Scenario = old
        A._REF.clear()


def info(model):
    return MODELS[model][2]


def train_family(seed, family, d, episodes, dev=None):
    d.mkdir(parents=True, exist_ok=True)
    for name, (fam, where, inf, start) in MODELS.items():
        if fam != family:
            continue
        if not (d / name / "done.json").exists():
            print(f"--- seed {seed}: training {name} ---", flush=True)
        with factory(where):
            A.train(name[0], seed, episodes, d / name, False, init=start and d / start / "model.pt",
                    watch=("A", False) if start else None, where=inf[0], window=inf[1], dev=dev)


def jobs(family):
    """(key, model, factory, regime) of every evaluation of a family."""
    out = []
    for arm, (f, a, b) in ARMS.items():
        if MODELS[b][0] == family:
            out += [(f"{b}|in A", b, f, "A"), (f"{b}|in B", b, f, "B"), (f"{a}@{f}|in A", a, f, "A")]
    return list(dict.fromkeys(out))


def evaluations(d, family, dev=None, n=R.N):
    """Costs on the `repeat` set, correct reference history given. Continues if interrupted."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = d / f"evaluations_{family}.npz"
    done = dict(np.load(cache)) if cache.exists() else {}
    for key, model, where, g in jobs(family):
        if key in done:
            continue
        net = A.Agent(*info(model)).to(dev)
        net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
        with factory(where):
            done[key] = R.play_set(net, g, False, dev, n=n)[0]
        np.savez(d / "evaluations_tmp.npz", **done)
        (d / "evaluations_tmp.npz").replace(cache)
    return done


def seed_row(d):
    e = {}
    for fam in FAMILIES:
        e |= dict(np.load(d / f"evaluations_{fam}.npz"))
    m = lambda k: float(e[k].mean())
    r = dict(seed=int(d.name[4:]))
    for arm, (f, a, b) in ARMS.items():
        r[f"A0_{arm}"], r[f"A1_{arm}"], r[f"B1_{arm}"] = m(f"{a}@{f}|in A"), m(f"{b}|in A"), m(f"{b}|in B")
        r[f"R_{arm}"] = 100 * (r[f"A1_{arm}"] / r[f"A0_{arm}"] - 1)        # forgetting, points
    return r


def analyse(rows, expected):
    """The fixed analysis. Refuses to run on an incomplete set of seeds."""
    if sorted(r["seed"] for r in rows) != sorted(expected):
        raise ValueError("not all seeds are finished: no result is computed")
    g = lambda k: np.array([r[k] for r in rows])
    worse = lambda x, y: float(np.mean(100 * (g(x) / g(y) - 1)))
    out = {t: {a: R.interval(g(p + a)) for a in ARMS} for t, p in
           (("forgetting", "R_"), ("cost_in_A_before_B", "A0_"), ("cost_in_A_after_B", "A1_"), ("cost_in_B", "B1_"))}
    out["forgetting_median"] = {a: round(float(np.median(g("R_" + a))), 2) for a in ARMS}
    out["fixes"] = {}
    for fix, held in FIX_FACTORIES.items():
        base = "standard" if fix == "rel" else "equal"
        fs = {}
        for f in held:
            d = g(f"R_{f}_est") - g(f"R_{f}_{fix}")
            counts = bool(g(f"R_{f}_none").mean() >= MIN_NONE and g(f"R_{f}_est").mean() >= MIN_EST)
            fs[f] = dict(counts=counts, D=R.interval(d), D_median=round(float(np.median(d)), 2),
                         in_seeds=f"{int((d > 0).sum())}/{len(d)}",
                         wins=bool(d.mean() >= WIN and np.median(d) >= WIN and (d > 0).sum() >= WINS),
                         none=R.interval(g(f"R_{f}_none")), est=R.interval(g(f"R_{f}_est")))
        harm = float(np.mean(g(f"R_standard_{fix}") - g("R_standard_est"))) if fix == "rel" else None
        checks = dict(no_harm_in_standard=bool(harm is None or harm <= MAX_HARM),
                      A_before_B_not_worse=worse(f"A0_{base}_{fix}", f"A0_{base}_est") <= MAX_WORSE,
                      B_not_worse={f: worse(f"B1_{f}_{fix}", f"B1_{f}_est") <= MAX_WORSE for f in USED[fix]})
        counting = [f for f in held if fs[f]["counts"]]
        if not counting:
            verdict = "UNINFORMATIVE"
        elif all(fs[f]["wins"] for f in counting) and checks["no_harm_in_standard"] and checks["A_before_B_not_worse"] \
                and all(checks["B_not_worse"].values()):
            verdict = "PASS" if len(counting) == len(held) else "PASS, supported by one factory"
        else:
            verdict = "FAIL"
        out["fixes"][fix] = dict(verdict=verdict, held_out=fs, **checks,
                                 more_forgetting_in_standard=None if harm is None else round(harm, 2),
                                 worse_in_A_before_B_percent=round(worse(f"A0_{base}_{fix}", f"A0_{base}_est"), 2),
                                 worse_in_B_percent={f: round(worse(f"B1_{f}_{fix}", f"B1_{f}_est"), 2) for f in USED[fix]},
                                 suggesting_factory={"rel": "slower", "w": "equal"}[fix] + ": D = " +
                                 str(R.interval(g("R_{0}_est".format("slower" if fix == "rel" else "equal")) -
                                                g("R_{0}_{1}".format("slower" if fix == "rel" else "equal", fix)))))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--episodes", type=int, default=51200)
    a = p.parse_args()
    t, d = time.time(), Path(a.out) / f"seed{a.seed}"
    train_family(a.seed, a.family, d, a.episodes)
    evaluations(d, a.family)
    (d / f"finished_{a.family}.json").write_text(json.dumps(dict(seed=a.seed, family=a.family, episodes=a.episodes)))
    print(f"seed {a.seed} {a.family} finished ({(time.time() - t) / 60:.1f} min in this session)", flush=True)
