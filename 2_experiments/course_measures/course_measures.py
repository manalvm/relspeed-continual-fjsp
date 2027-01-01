"""Course measures from the 5e training logs (no training). Usage: python course_measures.py zip1 zip2 zip3
For every B agent: adaptation speed, average B cost over training (average reward over time), A cost during
B training (retention over time), training minutes, parameter count. Writes course_measures.json and curves.json."""
import io
import json
import sys
import zipfile

import numpy as np
import torch

ARMS = ["B_std_none", "B_std_est", "B_std_rel", "B_std_frozen", "B_std_replay", "B_std_one", "B_std_two",
        "B_slow_none", "B_slow_est", "B_slow_rel"]
logs, params = {}, {}
for z in sys.argv[1:]:
    zf = zipfile.ZipFile(z)
    for n in zf.namelist():
        parts = n.split("/")
        if n.endswith("done.json") and "runs" in parts:
            seed, model = parts[-3], parts[-2]
            logs[(seed, model)] = json.loads(zf.read(n))
        if n.endswith("model.pt") and parts[-2] in ("A_none", "A_rel", "A_est") and parts[-2] not in params:
            sd = torch.load(io.BytesIO(zf.read(n)), map_location="cpu", weights_only=False)["net"]
            params[parts[-2]] = int(sum(v.numel() for v in sd.values() if v.dtype.is_floating_point))
seeds = sorted({s for s, _ in logs})


def measures(d):
    ep = np.array([p["episode"] for p in d["log"]])
    val = np.array([p["val"] for p in d["log"]])
    watch = np.array([p.get("watch", np.nan) for p in d["log"]])
    final, start = val[-1], val[0]
    reach = ep[np.argmax(val <= 1.01 * final)]                       # first point within 1% of final B cost
    gain = start - final
    half = ep[np.argmax(val <= start - 0.5 * gain)] if gain > 0 else 0  # half of the total improvement
    return dict(start_B=start, final_B=final, mean_B_over_training=val.mean(), episodes_to_1pct=reach,
                episodes_to_half_gain=half, A_start=watch[0], A_end=watch[-1], A_worst=np.nanmax(watch),
                A_mean_over_training=np.nanmean(watch), minutes=d["minutes"]), (ep, val, watch)


out, curves = {}, {}
for arm in ARMS:
    rows, cv = [], []
    for s in seeds:
        if (s, arm) in logs:
            m, c = measures(logs[(s, arm)])
            rows.append(m); cv.append(c)
    keys = rows[0].keys()
    out[arm] = {k: [round(float(np.mean([r[k] for r in rows])), 4), round(float(np.std([r[k] for r in rows], ddof=1) / len(rows) ** .5), 4)]
                for k in keys}
    out[arm]["n"] = len(rows)
    curves[arm] = dict(episode=cv[0][0].tolist(), B=np.mean([c[1] for c in cv], 0).round(4).tolist(),
                       A=np.mean([c[2] for c in cv], 0).round(4).tolist())
a_min = {m: round(float(np.mean([logs[(s, m)]["minutes"] for s in seeds if (s, m) in logs])), 2) for m in ("A_none", "A_est", "A_rel")}
res = dict(seeds=seeds, note="val set (200 episodes) every 2,560 episodes; costs = makespan / lower bound (lower is better); "
           "[mean, standard error] over seeds", B_agents=out, A_training_minutes=a_min, parameters=params)
json.dump(res, open("course_measures.json", "w"), indent=1)
json.dump(curves, open("curves.json", "w"))
print(f"{'arm':14s} {'B start':>8s} {'B end':>7s} {'B mean':>7s} {'ep1pct':>7s} {'epHalf':>6s} {'A start':>8s} {'A end':>7s} {'A worst':>8s} {'min':>5s}")
for a, v in out.items():
    print(f"{a:14s} {v['start_B'][0]:8.3f} {v['final_B'][0]:7.3f} {v['mean_B_over_training'][0]:7.3f} {v['episodes_to_1pct'][0]:7.0f} "
          f"{v['episodes_to_half_gain'][0]:6.0f} {v['A_start'][0]:8.3f} {v['A_end'][0]:7.3f} {v['A_worst'][0]:8.3f} {v['minutes'][0]:5.1f}")
print("A training minutes", a_min, "params", params)
