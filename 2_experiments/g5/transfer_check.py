"""Experiment 1 (DESIGN_LOG, 20 December 2026): does little to learn in B (small L) go with little forgetting?
Stage 3 data, seeds 900-909. Usage: python transfer_check.py part1.zip part2.zip part3.zip -> transfer_check.json"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage3 as T                                          # noqa: E402

with tempfile.TemporaryDirectory() as t:
    rows = []
    for i, z in enumerate(sys.argv[1:4]):
        out = Path(t) / f"p{i}"
        zipfile.ZipFile(z).extractall(out)
        rows += [T.seed_row(d) for d in sorted(out.rglob("runs/seed*")) if (d / "finished.json").exists()]
rows.sort(key=lambda r: r["seed"])
arms = list(T.ARMS)
assert [r["seed"] for r in rows] == T.SEEDS


def per_seed(x):
    return np.array([stats.spearmanr([r[f"{x}_{a}"] for a in arms], [r[f"F_{a}"] for a in arms])[0] for r in rows])


def boot(v):
    g = np.random.default_rng(0)
    m = g.choice(v, (10000, len(v))).mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


res = {}
for x in ("L", "B0"):
    rho = per_seed(x)
    b = boot(rho)
    res[x] = dict(rho_per_seed=[round(float(v), 3) for v in rho], mean_ci=b,
                  verdict="SUPPORTED" if b[0] >= 0.5 and b[1] > 0 else "NOT SUPPORTED")
L = np.array([[r[f"L_{a}"] for a in arms] for r in rows])
F = np.array([[r[f"F_{a}"] for a in arms] for r in rows])
w = stats.spearmanr((L - L.mean(0)).ravel(), (F - F.mean(0)).ravel())
res["within_arm_exploratory"] = dict(rho=round(float(w[0]), 3), p=float(w[1]), n=int(L.size))
res["arm_means"] = {a: dict(L=round(float(L[:, j].mean()), 2), B0=round(float(np.mean([r[f"B0_{a}"] for r in rows])), 3),
                            F=round(float(F[:, j].mean()), 2)) for j, a in enumerate(arms)}
res["per_arm_within_rho_exploratory"] = {a: round(float(stats.spearmanr(L[:, j], F[:, j])[0]), 3) for j, a in enumerate(arms)}
(HERE / "transfer_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
