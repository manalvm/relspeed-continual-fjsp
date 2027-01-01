"""Agents (main experiment, 12 seeds, same 1,000 test episodes per regime) against the rule baselines.
Difference = 100 x (agent cost / rule cost - 1): negative means the agent is better. Exact sign-flip test over seeds."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE.parent / "main/main_result.json").read_text())["rows"]
rule = json.loads((HERE / "rule_result.json").read_text())["test"]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 2) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(x):
    s = np.array(list(itertools.product((1, -1), repeat=len(x))))
    return round(float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-9)), 4)


# agent cost per seed in each test regime, at the end of the continual sequence (after B) and before B (A0)
AGENTS = {
    "A (before change)": ("A", {a: f"A0_std_{a}" for a in ("none", "est", "rel")}),
    "A (after training on B)": ("A", {a: f"A1_std_{a}" for a in ("none", "est", "rel", "replay")}),
    "B (after training on B)": ("B", {a: f"B1_std_{a}" for a in ("none", "est", "rel", "replay")}),
    "B larger (after training)": ("B_larger", {a: f"B1_slow_{a}" for a in ("none", "est", "rel")}),
}
out = {}
for label, (g, keys) in AGENTS.items():
    out[label] = {"rules": {k: round(v, 4) for k, v in rule[g].items()}}
    for agent, key in keys.items():
        c = np.array([r[key] for r in rows])
        out[label][agent] = {"cost": round(float(c.mean()), 4)}
        for rname, rc in rule[g].items():
            d = 100 * (c / rc - 1)
            out[label][agent][f"vs_{rname}"] = dict(diff_pct=ci(d), agent_better=f"{int((d < 0).sum())}/{len(d)}",
                                                    p=sign_flip(d))
(HERE / "compare_result.json").write_text(json.dumps(out, indent=1))
for label, d in out.items():
    print("\n==", label, "rules:", d["rules"])
    for agent, v in d.items():
        if agent == "rules":
            continue
        print(f"  {agent:7s} cost {v['cost']:.3f} | " + " | ".join(
            f"{k[3:]} {x['diff_pct'][0]:+.2f}% ({x['agent_better']})" for k, x in v.items() if k.startswith("vs_")))
