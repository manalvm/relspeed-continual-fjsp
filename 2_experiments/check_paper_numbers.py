"""Recomputes the main numbers of the paper from the result files, formats them as in the text (decimal, half up), and, if
the paper is present (../1_paper/main.tex, or the file given as argument), checks that each string is in it."""
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
R = Path(__file__).resolve().parent
J = lambda f: json.loads((R / f).read_text())
def d(x, n=1):
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)
    q = abs(q) if q == 0 else q
    return str(q).replace("-", "$-$")
ci = lambda c, n=1: f"{d(c[0], n)} [{d(c[1], n)}, {d(c[2], n)}]"
N = []
_p = R / (sys.argv[1] if len(sys.argv) > 1 else "../1_paper/main.tex")
LONG = not _p.exists() or "\\label{tab:speedup}" in _p.read_text(encoding="utf8")
S_med = lambda z: d(S["forgetting"][f"{z}|slow|est"]["median"])
main, four, stab = J("main/main_result.json"), J("four_exp/four_result.json"), J("stability_exp/stability_result.json")
import statistics as st
rows = main["rows"]
for k in ("std_none", "std_est", "std_rel", "slow_none", "slow_est", "slow_rel", "std_replay", "std_frozen", "std_one", "std_two"):
    N.append((f"main {k}", d(st.mean(r["F_" + k] for r in rows))))
N.append(("median Estimate larger", d(st.median(r["F_slow_est"] for r in rows)) + "\\%"))
T = four["tables"]
for m, name in (("main_slow_rel", "\\R{}"), ("rel_plus3", "\\R{} $+ \\log 3$"), ("rel_plus9", "\\R{} $+ \\log 9$"), ("main_slow_est", "Estimate"), ("est_minus3", "Estimate $- \\log 3$")):
    t = T["causal"][m]
    med = st.median(r["F_slow_" + m[-3:]] for r in rows) if m.startswith("main") else t["median"]
    N.append((f"causal {m}", f"{name} & {ci(t['forgetting'])} & {d(med)} & {d(t['max'])} & {d(t['cost_B'][0], 3)}"))
for c in ("up", "mixed"):
    for k in ("none", "est", "rel"):
        t = T["speedup"][f"{c}_{k}"]; N += [(f"{c}_{k}", ci(t["forgetting"]))] + ([(f"{c}_{k} cost", d(t["cost_B"][0], 3))] if LONG else [])   # only the long version has this table
for m in ("ewc1", "ewc10"):
    t = T["baselines"][m]; N.append((m, f"{ci(t['forgetting'])} & {d(t['cost_B'][0], 3)}"))
for m in ("joint_none", "joint_rel"):
    t = T["baselines"][m]; N.append((m, f"{d(t['cost_A'][0], 3)} & {d(t['cost_B'][0], 3)}"))
for m, t in stab["arms"].items():
    if "main" not in m:
        N.append((m, f"{ci(t['forgetting'])} & {d(t['cost_B'][0], 3)}"))
for v in ("w1", "w3", "w10", "w20", "mean", "norec"):
    a, b = T["hyper_std"]["std_" + v], T["hyper_slow"]["slow_" + v]
    N.append((f"sensitivity {v}", f"{ci(a['forgetting'])} & {d(a['cost_B'][0], 3)} & {ci(b['forgetting'])} & {d(b['cost_B'][0], 3)}"))
for v in ("lr3e-3", "lr3e-4", "lr1e-4"):
    a = T["hyper_std"][v]; N.append((v, f"{ci(a['forgetting'])} & {d(a['cost_B'][0], 3)}"))
if (R / "overhead_size/size_result.json").exists():
    S = J("overhead_size/size_result.json")
    for z in ("10x8-m10", "10x8-m7", "15x10-m15"):
        for c in ("std", "slow"):
            for k in ("none", "est", "rel"):
                f = S["forgetting"][f"{z}|{c}|{k}"]
                N.append((f"size {z} {c} {k}", f"{S_med(z)} ({d(f['max'])})" if (c, k) == ("slow", "est") else ci(f["ci"])))
old = len(sys.argv) > 1 and "paper_ieee" in sys.argv[1]             # the earlier 12-page version has no published instances
if not old:
    B, V, X = J("benchmark_exp/bench_result.json"), J("varied_exp/varied_result.json"), J("varied_exp/extra_stats.json")
    c1 = lambda c: f"[{d(c[1])}, {d(c[2])}]".replace("$-$", "-")
    for c, cn in (("std", "standard"), ("slow", "larger")):
        for k, n in (("none", "None"), ("est", "Estimate"), ("rel", "\\R{}")):
            f = B["forgetting"][f"{c}_{k}"]; N.append((f"mk, one factory {c} {k}", f"{n}, {cn} & {ci(f['ci'])} & {d(f['median'])} & {d(f['max'])}"))
            f = V["forgetting"][f"mk_{c}_{k}"]; N.append((f"mk, varied {c} {k}", f"{n}, {cn} & {ci(f['ci'])} & {d(f['median'])} & {d(max(f['seeds']))}"))
        t = B["tests"][c]; N += [(f"mk None-R {c}", d(t["none_minus_R"][0]) + " points more"), (f"mk None-R {c} CI", c1(t["none_minus_R"]))]
        assert t["verdict"] == "NOT SHOWN" and d(t["p_holm"], 2) == "0.28"
        t = V["primary"][c]; N += [(f"held-out None-R {c}", d(t["none_minus_R"][0]) + " points more"), (f"held-out None-R {c} CI", c1(t["none_minus_R"]))]
        assert t["verdict"] == "SHOWN" and t["better"] == "12/12" and d(t["p_holm"], 3) == "0.001"
        t = X["cost_B_vs_R"][f"heldout_{c}_none"]; N.append((f"held-out cost None vs R {c}", d(t["ci"][0]) + "\\% $" + c1(t["ci"]) + "$")); assert t["better"] == "12/12"
        N.append((f"held-out Est-R {c}", d(V["est_minus_R"][f"heldout_{c}"][0]) + " points $" + c1(V["est_minus_R"][f"heldout_{c}"]) + "$"))
    N.append(("varied Est-R larger", d(V["est_minus_R"]["varied_slow"][0]) + " points $" + c1(V["est_minus_R"]["varied_slow"]) + "$"))
    row = lambda name, get: N.append((name, f"{name} & " + " & ".join(get(c, k) for c in ("std", "slow") for k in ("none", "est", "rel"))))
    F = V["forgetting"]
    row("All 20 held-out", lambda c, k: d(F[f"heldout_{c}_{k}"]["ci"][0])); row("\\quad 95\\% CI, lower", lambda c, k: d(F[f"heldout_{c}_{k}"]["ci"][1]))
    row("\\quad 95\\% CI, upper", lambda c, k: d(F[f"heldout_{c}_{k}"]["ci"][2])); row("\\quad largest seed", lambda c, k: d(max(F[f"heldout_{c}_{k}"]["seeds"])))
    for n, k0 in (("Fattahi et al.\\ (10)", "fattahi"), ("Kacem et al.\\ (4)", "kacem"), ("Dauz\\`ere-P\\'er\\`es \\& Paulli (6)", "dauzere"), ("New varied factories", "varied")):
        row(n, lambda c, k: d(F[f"{k0}_{c}_{k}"]["ci"][0]))
    sg = lambda x: ("+" if x > 0 else "") + d(x)
    N.append(("rule, A before", "In A, before the change$^\\ast$ & " + " & ".join(sg(V["against_rule_before"][f"heldout_{k}"][0]) for k in ("none", "est", "rel"))))
    row("In the new regime, after training", lambda c, k: sg(V["against_rule_B"][f"heldout_{c}_{k}"][0]))
    N.append(("rule, R interval", f"$+{d(V['against_rule_before']['heldout_rel'][0])}\\%$ $[{d(V['against_rule_before']['heldout_rel'][1])}, {d(V['against_rule_before']['heldout_rel'][2], 2)}]$"))
    m = X["minutes"]; N.append(("minutes", f"{d(m['A_none'])} minutes for None, {d(m['A_est'])} for Estimate and {d(m['A_rel'])} for"))
    d12 = [min(a - b for a, b in zip(X["forgetting_seeds"][f"heldout_{c}_none"], X["forgetting_seeds"][f"heldout_{c}_rel"])) for c in ("std", "slow")]
    N.append(("smallest seed differences", f"{d(d12[0])} and {d(d12[1])} points"))
    M = main["result"]["mechanism"]; N.append(("rank correlation of the distance", f"{d(M['rho'][0], 2)} $[{d(M['rho'][1], 2)}, {d(M['rho'][2], 2)}]$"))
if (R / "rev_exp/rev_result.json").exists():
    Q = J("rev_exp/rev_result.json"); a = lambda g, m: Q[g]["arms"][m]
    for c in ("std", "slow"):
        for g, label, encs in (("gru", "Without GRU", ("none", "est", "rel")), ("random", "Randomized training in A", ("none", "est")), ("nobreak", "Without breakdowns", ("none", "est", "rel"))):
            N.append((f"assumptions {g} {c}", f"{label} & " + " & ".join(ci(a(g, f"{c}_{e}")["forgetting"]) for e in encs)))
        for g in ("gru", "nobreak"):
            q = Q[g]["none_minus_R"][c]; assert q["shown"] and q["better"] == 12 and d(q["p_holm"], 3) == "0.001"
        v = Q["gru"]["est_minus_R"][c]; N.append((f"no GRU Est-R {c}", f"{d(v[0])} points $[{d(v[1])}, {d(v[2])}]$".replace("$-$", "-")))
    for g in ("gru", "nobreak"): N.append((f"{g} None-R", " and ".join(d(Q[g]["none_minus_R"][c]["diff"][0]) for c in ("std", "slow")) + " points"))
    N.append(("independent slowdowns", "Independent slowdowns & " + " & ".join(ci(a("hetero", e)["forgetting"]) for e in ("none", "est", "rel"))))
    N.append(("medians Estimate", f"{d(a('random', 'slow_est')['median'])} and {d(a('nobreak', 'slow_est')['median'])}; under independent slowdowns: {d(a('hetero', 'est')['median'])}"))
    q = Q["hetero"]["none_minus_R"]["mean of h1 and h2"]; v = q["diff"]; assert q["shown"] and q["better"] == 10 and d(q["p"], 3) == "0.002" and Q["hetero"]["informative"]
    N += [("independent None-R", f"{d(v[0])} points more than \\R{{}} $[{d(v[1])}, {d(v[2])}]$".replace("\\\\", "\\")), ("independent, median difference", f"median difference is {d(q['median'])} points")]
    h = [[(x["none"] - x["rel"]) for x in Q["hetero"]["configurations"] if x["seed"] == s] for s in range(200, 212)]; h = sorted(sum(x) / 2 for x in h)
    N.append(("independent, without the largest seed", f"would be {d(sum(h[:-1]) / 11)} points"))
    v = Q["hetero"]["cost_new_none_vs_R_percent"]; N.append(("independent cost", f"{d(v[0])}\\% $[{d(v[1])}, {d(v[2])}]$ more".replace("\\\\", "\\")))
    v = Q["random"]["cost_A_vs_R_percent"]; N.append(("randomized cost in A", f"{d(v[0])}\\% $[{d(v[1])}, {d(v[2])}]$ more".replace("\\\\", "\\")))
    assert not Q["random"]["solves_the_same_problem"] and not Q["random"]["helps"]["slow"]["shown"] and d(Q["random"]["helps"]["slow"]["p"], 2) == "0.95"
    N.append(("no breakdowns, cost of R", f"{d(a('nobreak', 'std_rel')['cost_new'][0], 2)} and {d(a('nobreak', 'slow_rel')['cost_new'][0], 2)}"))
tex = R / (sys.argv[1] if len(sys.argv) > 1 else "../1_paper/main.tex")
raw = tex.read_text(encoding="utf8") if tex.exists() else None
if raw:                                                              # the same words in both versions of the paper
    for x, y in (("$\\rho = 0.46$", "0.46"), ("(A: 2.409)", "2.409"), ("(A: 2.350)", "2.350"), ("\\None{}", "None"), ("\\Est{}", "Estimate"), ("~pp", " points"), ("\\textbf{", ""), ("\\qquad", "&"), ("\\multicolumn{6}{c}{None +", "+"), ("& Estimate ", "& "), ("& \\R{} +2.2", "& +2.2")):
        raw = raw.replace(x, y)
text = " ".join(raw.split()) if raw else None
bad = 0
for name, x in N:
    ok = text is None or x in text or x.replace("}", "") in text.replace("}", "")
    bad += not ok
    print(f"{'' if ok else 'NOT FOUND '}{name}: {x}") if (not ok or text is None) else None
print(f"{len(N)} numbers recomputed;", "paper not present" if text is None else f"{bad} not found in the paper")
