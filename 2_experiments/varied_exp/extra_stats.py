"""Descriptive statistics of the varied-factory experiment that the paper quotes in addition to varied_result.json. Written after the fixed analysis."""
import io, json, zipfile
from pathlib import Path
import numpy as np
import itertools
from scipy import stats
H = Path(__file__).resolve().parent
W = [f"mfjs{i:02d}" for i in range(1, 11)] + [f"k{i}" for i in range(1, 5)] + [f"dpp{i:02d}" for i in range(1, 7)]
MK, S = [f"mk{i:02d}" for i in range(1, 11)], range(400, 412)
E, log = {}, {}
for f in sorted(H.glob("varied_part*.zip")):
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            if n.endswith("evaluations.npz"):
                with np.load(io.BytesIO(z.read(n))) as e:
                    E[int(n.split("seed")[1][:3])] = {k: float(e[k].mean()) for k in e.files}
            if n.endswith("/done.json"):
                p = n.split("/"); log[int(p[-3][4:]), p[-2]] = json.loads(z.read(n))
def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 6) for v in (x.mean(), x.mean() - h, x.mean() + h)]
SG = np.array(list(itertools.product((1, -1), repeat=12)))
p = lambda d: float(np.mean(np.abs(SG @ d) >= abs(d.sum()) - 1e-9))
g = lambda k: np.array([E[s][k] for s in S])
out = dict(cost_B_vs_R={}, forgetting_seeds={}, est_minus_R={}, minutes={}, zero_shot={}, max_seed={}, curves={})
for name, ws in (("heldout", W), ("mk", MK), ("varied", ["varied-test"])):
    for c in ("std", "slow"):
        F = {k: np.mean([100 * (g(f"B_{c}_{k}|A|{w}") / g(f"A_{k}|A|{w}") - 1) for w in ws], 0) for k in ("none", "est", "rel")}
        for k in F:
            out["forgetting_seeds"][f"{name}_{c}_{k}"] = F[k].round(4).tolist(); out["max_seed"][f"{name}_{c}_{k}"] = float(F[k].max())
        d = F["est"] - F["rel"]; out["est_minus_R"][f"{name}_{c}"] = dict(ci=ci(d), better=f"{(d > 0).sum()}/12", p=p(d))
        for k in ("none", "est"):
            d = np.mean([100 * (g(f"B_{c}_{k}|{c}|{w}") / g(f"B_{c}_rel|{c}|{w}") - 1) for w in ws], 0)
            out["cost_B_vs_R"][f"{name}_{c}_{k}"] = dict(ci=ci(d), better=f"{(d > 0).sum()}/12", p=p(d))
for m in sorted({m for _, m in log}):
    out["minutes"][m] = round(float(np.mean([log[s, m]["minutes"] for s in S])), 1)
    if m[0] == "B":
        c = m.split("_")[1]
        out["zero_shot"][m] = round(float(np.mean([log[s, m]["log"][0][f"val_{c}"] for s in S])), 4)
        out["curves"][m] = dict(episode=[x["episode"] for x in log[400, m]["log"]], A=np.mean([[x["val_A"] for x in log[s, m]["log"]] for s in S], 0).round(4).tolist(),
                                B=np.mean([[x[f"val_{c}"] for x in log[s, m]["log"]] for s in S], 0).round(4).tolist())
(H / "extra_stats.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if k not in ("curves", "forgetting_seeds"): print(k, json.dumps(v))
print({m: (v["A"][0], v["A"][-1], v["B"][0], v["B"][-1]) for m, v in out["curves"].items()})
