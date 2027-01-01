"""Merges stability_part1-3_results.zip (in this folder) with the main experiment and prints the table.
Forgetting = 100 (A1 / A0 - 1); cost in B on the main test set. Differences: per seed, mean [95% CI], sign-flip p."""
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rows = []
for z in sorted(HERE.glob("stability_part*_results.zip")):
    with zipfile.ZipFile(z) as f:
        rows += json.loads(f.read("rows.json"))
rows = {r["seed"]: r for r in rows}
main = {r["seed"]: r for r in json.loads((HERE.parent / "main/main_result.json").read_text())["rows"]}
seeds = sorted(set(rows) & set(main))
assert all(abs(rows[s]["A0_none"] - main[s]["A0_std_none"]) < 1e-9 for s in seeds), "A0 differs from the main experiment"

ARMS = {"None lr 1e-3 (main)": ("F_std_none", "B1_std_none", main), "None lr 3e-4": ("F_lr3_none", "B1_lr3_none", rows),
        "None lr 1e-4": ("F_lr1_none", "B1_lr1_none", rows), "L2-SP 0.03": ("F_l2a_none", "B1_l2a_none", rows),
        "L2-SP 0.3": ("F_l2b_none", "B1_l2b_none", rows), "Replay (main)": ("F_std_replay", "B1_std_replay", main),
        "R (main)": ("F_std_rel", "B1_std_rel", main)}


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 3) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(x):
    s = np.array(list(itertools.product((1, -1), repeat=len(x))))
    return round(float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-9)), 4)


val = {k: (np.array([src[s][f] for s in seeds]), np.array([src[s][b] for s in seeds])) for k, (f, b, src) in ARMS.items()}
out = dict(seeds=seeds, arms={}, against_R={})
fr, br = val["R (main)"]
print(f"{len(seeds)} seeds: {seeds}\n{'agent':22s} {'forgetting %':>24s} {'cost in B':>22s}")
for k, (f, b) in val.items():
    out["arms"][k] = dict(forgetting=ci(f), cost_B=ci(b), forgetting_median=round(float(np.median(f)), 3))
    print(f"{k:22s} {str(ci(f)):>24s} {str(ci(b)):>22s}")
    if k != "R (main)":
        df, db = f - fr, 100 * (b / br - 1)
        out["against_R"][k] = dict(forgetting_minus_R=ci(df), R_forgets_less=f"{int((df > 0).sum())}/{len(df)}",
                                   p_forgetting=sign_flip(df), cost_B_vs_R_pct=ci(db),
                                   R_better_in_B=f"{int((db > 0).sum())}/{len(db)}", p_cost_B=sign_flip(db))
print("\nagainst R (positive = R better):")
for k, v in out["against_R"].items():
    print(f"  {k:22s} forgetting {v['forgetting_minus_R']} ({v['R_forgets_less']}, p {v['p_forgetting']}) | "
          f"B cost {v['cost_B_vs_R_pct']}% ({v['R_better_in_B']}, p {v['p_cost_B']})")
(HERE / "stability_result.json").write_text(json.dumps(out, indent=1))
