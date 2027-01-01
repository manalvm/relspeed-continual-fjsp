"""Merges four_part*_results.zip (in this folder) with the main experiment and applies the rules fixed in four_exp.py.
Writes four_result.json. Forgetting = 100 (A1 / A0 - 1). Differences: per seed, mean [95% t-CI], exact sign-flip p."""
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
SEEDS, HYPER = list(range(200, 212)), [200, 201, 204, 205, 208, 209]
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
quick = "--quick" in sys.argv                                    # only to test this script on a smoke run
main = {r["seed"]: r for r in json.loads((HERE.parent / "main/main_result.json").read_text())["rows"]}
F, B, A1, minutes, seen = {}, {}, {}, {}, {}
for z in sorted(folder.glob("four_part*_results*.zip")):
    with zipfile.ZipFile(z) as f:
        s = json.loads(f.read("summary.json"))
        assert quick or (s["tag"], s["episodes"], s["n"], s["quick"]) == ("main", 51200, 1000, False), f"{z.name}: smoke run"
        assert all(not c for c in s["checks"].values()), f"{z.name}: checks failed"
        for r in json.loads(f.read("rows.json")):
            for k in ("none", "est", "rel"):                     # the same A agents and test set as the main experiment
                assert quick or abs(r["cost"][f"A_{k}|A"] - main[r["seed"]][f"A0_std_{k}"]) < 1e-6, "A0 differs from the main experiment"
            for g in r["groups"]:
                seen.setdefault(g, set()).add(r["seed"])
            for m, x in r["forgetting"].items():
                F.setdefault(m, {})[r["seed"]] = x
            for m, x in r["minutes"].items():
                minutes.setdefault(m, []).append(x)
            for k, x in r["cost"].items():
                m, g = k.split("|")
                (B if g == "B" else A1).setdefault(m, {})[r["seed"]] = x
for m, k in {f"main_{c}_{a}": f"{c}_{a}" for c, a in itertools.product(("std", "slow"), ("none", "est", "rel"))} .items():
    F[m], B[m] = {s: main[s][f"F_{k}"] for s in SEEDS}, {s: main[s][f"B1_{k}"] for s in SEEDS}
F["main_replay"], B["main_replay"] = ({s: main[s][f"{x}_std_replay"] for s in SEEDS} for x in ("F", "B1"))


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else float("nan")
    return [round(float(v), 3) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(x):
    s = np.array(list(itertools.product((1, -1), repeat=len(x))))
    return float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-9))


def diff(a, b, seeds):
    d = np.array([F[a][s] - F[b][s] for s in seeds])
    return dict(mean=ci(d), median=round(float(np.median(d)), 3), positive=f"{int((d > 0).sum())}/{len(d)}", p=sign_flip(d))


def holm(tests):
    top = 0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        top = max(top, min(1, t["p"] * (len(tests) - i)))
        t["p_holm"] = round(top, 4)


def verdict(t):
    if t["p_holm"] < .05 and t["mean"][0] >= 3 and t["median"] >= 3:
        return "SUPPORTED"
    return "CONTRADICTED" if t["p_holm"] < .05 and t["mean"][0] < 0 else "NOT SUPPORTED"


def table(title, arms, seeds):
    print(f"\n{title} ({len(seeds)} seeds)")
    t = {}
    for m in arms:
        b = [B[m][s] for s in seeds]
        t[m] = dict(cost_B=ci(b))
        if m in F:
            f = [F[m][s] for s in seeds]
            t[m] |= dict(forgetting=ci(f), median=round(float(np.median(f)), 2), max=round(max(f), 2))
        else:
            t[m] |= dict(cost_A=ci([A1[m][s] for s in seeds]))
        print(f"  {m:16s} {t[m]}")
    return t


out = dict(seeds={g: sorted(v) for g, v in seen.items()}, tables={}, tests={}, minutes={m: round(float(np.mean(v)), 1) for m, v in minutes.items()})
for g, v in seen.items():
    want = HYPER if g == "hyper" else SEEDS
    if sorted(v) != want:
        print(f"WARNING: {g} has seeds {sorted(v)}, planned {want}: preliminary, no verdict should be reported")
if "causal" in seen:
    S = sorted(seen["causal"])
    out["tables"]["causal"] = table("CAUSAL, larger change", ["main_slow_rel", "rel_plus3", "rel_plus9", "main_slow_est", "est_minus3"], S)
    t = dict(P1_offset_creates_forgetting_in_R=diff("rel_plus9", "main_slow_rel", S), P2_removing_it_helps_Estimate=diff("main_slow_est", "est_minus3", S))
    holm(list(t.values()))
    for x in t.values():
        x["verdict"] = verdict(x)
    t["middle_dose"] = diff("rel_plus3", "main_slow_rel", S)
    out["tests"]["causal"] = t
if "speedup" in seen:
    S = sorted(seen["speedup"])
    out["tables"]["speedup"] = table("SPEED-UPS", [f"{c}_{k}" for c in ("up", "mixed") for k in ("none", "est", "rel")], S)
    t = {c: diff(f"{c}_none", f"{c}_rel", S) for c in ("up", "mixed")}
    holm(list(t.values()))
    for c, x in t.items():
        ok = np.mean([F[f"{c}_none"][s] for s in S]) >= 5
        x["verdict"] = {"SUPPORTED": "R HELPS"}.get(verdict(x), "NO BENEFIT SHOWN") if ok else "NOT INFORMATIVE: None forgets < 5 points"
    out["tests"]["speedup"] = t
if "baselines" in seen:
    S = sorted(seen["baselines"])
    out["tables"]["baselines"] = table("BASELINES, standard change", ["main_std_none", "ewc1", "ewc10", "main_replay", "main_std_rel", "joint_none", "joint_rel"], S)
    out["tests"]["baselines"] = {m: diff(m, "main_std_rel", S) for m in ("ewc1", "ewc10")}
if "hyper" in seen:
    S, V = sorted(seen["hyper"]), ["w1", "w3", "w10", "w20", "mean", "norec"]
    out["tables"]["hyper_std"] = table("HYPER, standard change", ["main_std_rel", *(f"std_{v}" for v in V), "lr3e-3", "lr3e-4", "lr1e-4"], S)
    out["tables"]["hyper_slow"] = table("HYPER, larger change", ["main_slow_rel", *(f"slow_{v}" for v in V)], S)
print("\nTESTS")
for g, t in out["tests"].items():
    for k, x in t.items():
        print(f"  {g:10s} {k}: {x}")
if not quick:
    (HERE / "four_result.json").write_text(json.dumps(out, indent=1))
