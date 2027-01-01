"""Combines the three Kaggle outputs. Usage: python analyse_final.py p1.zip p2.zip p3.zip -> final_result.json"""
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_exp as T                                       # noqa: E402

h = lambda f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n").rstrip()).hexdigest()
with tempfile.TemporaryDirectory() as t:
    rows = []
    for i, z in enumerate(sys.argv[1:4]):
        out = Path(t) / f"p{i}"
        zipfile.ZipFile(z).extractall(out)
        got = next(out.rglob("final_exp.py"))
        assert h(got) == h(HERE / "final_exp.py"), f"{z}: final_exp.py differs"
        for d in sorted(out.rglob("runs/seed*")):
            assert json.loads((d / "checks.json").read_text()) == [], d
            rows.append(T.seed_row(d))
rows.sort(key=lambda r: r["seed"])
assert [r["seed"] for r in rows] == T.SEEDS
res = T.analyse(rows)
res["per_seed"] = [{k: v for k, v in r.items() if not k.startswith("curve")} for r in rows]
res["curves"] = {m: [r[f"curve|{m}"] for r in rows] for m in list(T.MODELS) + ["B_std_rel"]}
(HERE / "final_result.json").write_text(json.dumps(res, indent=1))
for f, v in res["sequence"].items():
    print(f"{f:5s}", {k: v[k] for k in v})
print(json.dumps(res["sequence_comparisons"], indent=0))
print(json.dumps({k: v for k, v in res["retraining"].items() if k != "note"}, indent=0))
