"""Larger factories: applies the rules fixed in size_eval.py to size_raw.json. Writes size_result.json."""
import itertools, json
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent
raw = json.loads((HERE / "size_raw.json").read_text())
SIZES, SEEDS = ["10x8-m10", "10x8-m7", "15x10-m15"], list(range(200, 212))
C = {(r["seed"], r["size"]): r["cost"] for r in raw["rows"]}
missing = [(s, z) for s in [None, *SEEDS] for z in SIZES if (s, z) not in C]
assert not missing and raw["n"] == 200, f"incomplete: {missing}"
F = {(z, c, k): np.array([100 * (C[s, z][f"B_{c}_{k}|A"] / C[s, z][f"A_{k}|A"] - 1) for s in SEEDS]) for z in SIZES for c in ("std", "slow") for k in ("none", "est", "rel")}


def ci(x):
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 6) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def p(x):
    s = np.array(list(itertools.product((1, -1), repeat=len(x))))
    return float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-9))


out = dict(n=raw["n"], forgetting={}, tests={}, cost={}, rule={})
for (z, c, k), v in F.items():
    out["forgetting"][f"{z}|{c}|{k}"] = dict(ci=ci(v), median=round(float(np.median(v)), 2), max=round(float(v.max()), 1))
for z in SIZES:
    out["rule"][z] = C[None, z]
    for m in ("A_none|A", "A_est|A", "A_rel|A") + tuple(f"B_{c}_{k}|{g}" for c in ("std", "slow") for k in ("none", "est", "rel") for g in "AB"):
        out["cost"][f"{z}|{m}"] = round(float(np.mean([C[s, z][m] for s in SEEDS])), 4)
    for c in ("std", "slow"):
        d = F[z, c, "none"] - F[z, c, "rel"]
        out["tests"][f"{z}|{c}"] = dict(none_minus_R=ci(d), better=f"{int((d > 0).sum())}/12", p=p(d))
        for g, name in (("A", "A"), ("B", c)):                          # R against the adaptive rule, % (negative = R better)
            q = np.array([100 * (C[s, z][f"B_{c}_rel|{g}"] / C[None, z][f"rule|{name}"] - 1) for s in SEEDS])
            out["tests"][f"{z}|{c}"][f"R_vs_rule_{g}"] = ci(q) + [f"{int((q < 0).sum())}/12", p(q)]
        q = np.array([100 * (C[s, z][f"B_{c}_none|B"] / C[s, z][f"B_{c}_rel|B"] - 1) for s in SEEDS])
        out["tests"][f"{z}|{c}"]["none_vs_R_cost_B"] = ci(q)
top = 0
for i, t in enumerate(sorted(out["tests"].values(), key=lambda t: t["p"])):
    top = max(top, min(1, t["p"] * (6 - i)))
    t["p_holm"] = round(top, 4)
    t["verdict"] = "CARRIES OVER" if top < .05 and t["none_minus_R"][0] >= 3 else "NOT SHOWN"
for k in ("forgetting", "tests", "cost", "rule"):
    print(k.upper()); [print("  ", a, b) for a, b in out[k].items()]
(HERE / "size_result.json").write_text(json.dumps(out, indent=1))
