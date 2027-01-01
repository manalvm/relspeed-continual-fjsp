"""Fixed analysis of the four review experiments (rules: top of rev_exp.py). Needs all 12 seeds of a group; others are skipped.
Usage: python analyse_rev.py rev_part1a_results.zip ... rev_part3b_results.zip     -> rev_result.json"""
import io, itertools, json, sys, zipfile
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); SEEDS = list(range(200, 212))
rows, hashes = {}, set()
for z in sys.argv[1:]:
    with zipfile.ZipFile(z) as f:
        s = json.loads(f.read("summary.json")); assert not s["quick"] and s["tag"] == "main" and s["episodes"] == 51200 and s["n"] == 1000, z
        assert not any(s["checks"].values()), s["checks"]; hashes.add(f.read("rev_exp.py"))
        for r in json.loads(f.read("rows.json")):
            q = rows.setdefault(r["seed"], dict(cost={}, forgetting={}, configs=r["configs"], groups=set()))
            for k, v in r["cost"].items(): assert abs(q["cost"].get(k, v) - v) < 2e-3, (r["seed"], k); q["cost"].setdefault(k, v)
            q["forgetting"].update(r["forgetting"]); q["groups"].update(r["groups"])
assert len(hashes) <= 1, "different code versions"
main = {r["seed"]: r for r in json.loads((HERE.parent / "main/main_result.json").read_text())["rows"]}
SIGNS = np.array(list(itertools.product((1, -1), repeat=len(SEEDS))))
def ci(x): x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]
def p(d): return float(np.mean(np.abs(SIGNS @ d) >= abs(d.sum()) - 1e-9))
def holm(ps):
    o, out, top = np.argsort(ps), [0] * len(ps), 0
    for i, k in enumerate(o): top = max(top, min(1, ps[k] * (len(ps) - i))); out[k] = top
    return out
def test(ds):                                               # name -> paired differences; Holm within the family
    ph = holm([p(d) for d in ds.values()])
    return {k: dict(diff=ci(d), median=float(np.median(d)), better=int((d > 0).sum()), p=p(d), p_holm=q, shown=bool(q < .05 and d.mean() >= 3)) for (k, d), q in zip(ds.items(), ph)}
F = lambda m: np.array([rows[s]["forgetting"][m] for s in SEEDS]); C = lambda k: np.array([rows[s]["cost"][k] for s in SEEDS])
M = lambda k: np.array([main[s]["F_" + k] for s in SEEDS])
have = lambda g: all(s in rows and g in rows[s]["groups"] for s in SEEDS)
arm = lambda m, a: dict(forgetting=ci(F(m)), median=float(np.median(F(m))), max=float(F(m).max()), cost_new=ci(C(m + "|B")), cost_A_before=ci(C(a + "|A")), seeds=F(m).tolist())
out = {}
for g, pre, encs in (("gru", "nogru", ("none", "est", "rel")), ("random", "random", ("none", "est")), ("nobreak", "nobreak", ("none", "est", "rel"))):
    if not have(g): print(g, "not complete: skipped"); continue
    o = out[g] = dict(arms={f"{c}_{e}": arm(f"{pre}_{c}_{e}", f"{pre}_A_{e}") for c in ("std", "slow") for e in encs})
    if g == "random":
        o["est_random_minus_R"] = {c: ci(F(f"random_{c}_est") - M(f"{c}_rel")) for c in ("std", "slow")}
        o["cost_A_vs_R_percent"] = ci(100 * (C("random_A_est|A") / C("A_rel|A") - 1))
        o["helps"] = test({"slow": M("slow_est") - F("random_slow_est")})
        o["solves_the_same_problem"] = bool(all(v[2] < 2 for v in o["est_random_minus_R"].values()) and o["cost_A_vs_R_percent"][0] <= 1)
        o["cost_new_vs_R_percent"] = {c: ci(100 * (C(f"random_{c}_est|B") / np.array([main[s][f"B1_{c}_rel"] for s in SEEDS]) - 1)) for c in ("std", "slow")}
    else:
        o["none_minus_R"] = test({c: F(f"{pre}_{c}_none") - F(f"{pre}_{c}_rel") for c in ("std", "slow")})
        o["est_minus_R"] = {c: ci(F(f"{pre}_{c}_est") - F(f"{pre}_{c}_rel")) for c in ("std", "slow")}
        o["change_from_main"] = {f"{c}_{e}": ci(F(f"{pre}_{c}_{e}") - M(f"{c}_{e}")) for c in ("std", "slow") for e in encs}
if have("hetero"):
    m = {e: (F(f"h1_{e}") + F(f"h2_{e}")) / 2 for e in ("none", "est", "rel")}
    out["hetero"] = dict(arms={e: dict(forgetting=ci(v), median=float(np.median(v)), max=float(max(F(f"h1_{e}").max(), F(f"h2_{e}").max()))) for e, v in m.items()},
                         informative=bool(m["none"].mean() >= 5), none_minus_R=test({"mean of h1 and h2": m["none"] - m["rel"]}), est_minus_R=ci(m["est"] - m["rel"]),
                         cost_new_none_vs_R_percent=ci(np.mean([100 * (C(f"h{j}_none|B") / C(f"h{j}_rel|B") - 1) for j in (1, 2)], 0)),
                         configurations=[dict(seed=s, j=j, factors=[round(x, 2) for x in rows[s]["configs"][j - 1]], **{e: rows[s]["forgetting"][f"h{j}_{e}"] for e in ("none", "est", "rel")}) for s in SEEDS for j in (1, 2)])
else: print("hetero not complete: skipped")
(HERE / "rev_result.json").write_text(json.dumps(out, indent=1)) if out else None
show = lambda o, d=0: [print("  " * d + str(k)) or show(v, d + 1) if isinstance(v, dict) else print("  " * d + f"{k}: {[round(x, 2) for x in v] if isinstance(v, list) and v and isinstance(v[0], float) else v}") for k, v in o.items() if k not in ("seeds", "configurations")]
show(out)
