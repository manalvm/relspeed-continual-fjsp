"""Applies the rules fixed in bench.py to bench_raw.json. Writes bench_result.json."""
import itertools, json
from pathlib import Path
import numpy as np
from scipy import stats
H = Path(__file__).resolve().parent
raw = json.loads((H / "bench_raw.json").read_text())
NAMES, SEEDS = [f"mk{i:02d}" for i in range(1, 11)], list(range(200, 212))
C = {(r["seed"], r["name"]): r["cost"] for r in raw["rows"]}
missing = [(s, z) for s in [None, *SEEDS] for z in NAMES if (s, z) not in C]
assert not missing and raw["n"] == 40, f"incomplete: {missing}"
def ci(x):
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 6) for v in (x.mean(), x.mean() - h, x.mean() + h)]
SG = np.array(list(itertools.product((1, -1), repeat=12)))
p = lambda x: float(np.mean(np.abs(SG @ x) >= abs(x.sum()) - 1e-9))
g = lambda key: np.array([[C[s, z][key] for z in NAMES] for s in SEEDS])                 # seeds x instances
rule = lambda key: np.array([C[None, z]["rule|" + key] for z in NAMES])
out, FF = dict(forgetting={}, tests={}, cost={}, against_rule={}), {}
for c in ("std", "slow"):
    for k in ("none", "est", "rel"):
        f = FF[c, k] = 100 * (g(f"B_{c}_{k}|A") / g(f"A_{k}|A") - 1)
        s = f.mean(1)
        out["forgetting"][f"{c}_{k}"] = dict(ci=ci(s), median=float(np.median(s)), max=float(s.max()), per_instance=dict(zip(NAMES, f.mean(0).round(2).tolist())))
        out["against_rule"][f"{c}_{k}"] = {r: ci((100 * (g(f"B_{c}_{k}|{r}") / rule("A" if r == "A" else c) - 1)).mean(1)) for r in "AB"}
        out["cost"][f"{c}_{k}"] = dict(A=float(g(f"B_{c}_{k}|A").mean()), B=float(g(f"B_{c}_{k}|B").mean()))
        out["against_rule"][f"before_{k}"] = ci((100 * (g(f"A_{k}|A") / rule("A") - 1)).mean(1))
    d = (FF[c, "none"] - FF[c, "rel"]).mean(1)
    e = (FF[c, "est"] - FF[c, "rel"]).mean(1)
    out["tests"][c] = dict(none_minus_R=ci(d), better=f"{(d > 0).sum()}/12", p=p(d), instances=f"{((FF[c, 'none'] - FF[c, 'rel']).mean(0) > 0).sum()}/10",
                           est_minus_R=ci(e), est_p=p(e), none_vs_R_cost_B=ci((100 * (g(f"B_{c}_none|B") / g(f"B_{c}_rel|B") - 1)).mean(1)))
top = 0
for i, t in enumerate(sorted(out["tests"].values(), key=lambda t: t["p"])):
    top = max(top, min(1, t["p"] * (2 - i)))
    t["p_holm"], t["verdict"] = top, "CARRIES OVER" if top < .05 and t["none_minus_R"][0] >= 3 else "NOT SHOWN"
for k, v in out.items():
    print(k.upper()); [print("  ", a, b) for a, b in v.items()]
(H / "bench_result.json").write_text(json.dumps(out, indent=1))
