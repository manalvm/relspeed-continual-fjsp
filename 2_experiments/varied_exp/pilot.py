"""Pilot before the main runs. Seed 399, regime A only, varied validation factories only: no B, no forgetting, no published instance.
Questions: do agents trained on varied factories reach the Adaptive rule, and how long does a training take on a T4?

RULE FIXED BEFORE THE PILOT
  Settings: base (lr 1e-3, entropy 0.02, as in the paper), lr3e-4, lr3e-3, ent0.005. The setting with the lowest mean of None's and R's
  final cost on 400 validation episodes in A is used for ALL agents in the main runs; base is kept unless another is better by >= 0.5%.
  Go: with that setting, R is at most 5% above the Adaptive rule. Otherwise the training is improved first (new pilot seed).
Command line:  python pilot.py --run base_rel [--scale 1]
"""
import argparse
import json
from pathlib import Path

import torch

import varied as V

SETTINGS = {"base": {}, "lr3e-4": dict(lr=3e-4), "lr3e-3": dict(lr=3e-3), "ent0.005": dict(ent=0.005)}
RUNS = ["base_none", "base_est", "base_rel"] + [f"{s}_{k}" for s in SETTINGS if s != "base" for k in ("none", "rel")]
SEED, N = 399, 400


def decide(cost, rule):
    pair = {s: (cost[f"{s}_none"] + cost[f"{s}_rel"]) / 2 for s in SETTINGS}
    best = min(pair, key=pair.get)
    best = best if pair[best] <= pair["base"] * 0.995 else "base"
    gap = 100 * (cost[f"{best}_rel"] / rule - 1)
    return dict(setting=best, R_above_rule_percent=round(gap, 2), go=bool(gap <= 5))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=RUNS + ["rule"])
    p.add_argument("--out", default="pilot_runs")
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args()
    out, n = Path(a.out), max(2, int(N * a.scale))
    out.mkdir(parents=True, exist_ok=True)
    if a.run == "rule":
        res = dict(cost=float(V.rule_costs(V.RULE, "varied-val", "A", n).mean()))
    else:
        s, k = a.run.rsplit("_", 1)
        small = {} if a.scale == 1 else dict(eval_every=256, n_val=4)
        log = V.train("A", k, SEED, max(256, int(V.EPISODES["A"] * a.scale)), out / a.run, **SETTINGS[s], **small)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = V.Agent(*V.KINDS[k]).to(dev)
        net.load_state_dict(torch.load(out / a.run / "model.pt", map_location=dev)["net"])
        res = dict(cost=float(V.evaluate(net, "varied-val", "A", n, dev).mean()), minutes=log["minutes"],
                   memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else 0)
    (out / f"{a.run}.json").write_text(json.dumps(res))
