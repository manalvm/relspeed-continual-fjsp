"""Run ONCE, after the stopping time (20 December 2026, 23:59 Cairo), on the unzipped results of every part.
python analyse_main.py results_folder_1 results_folder_2 ...   -> main_result.json
Every seed with finished.json (all trainings, evaluation and automatic checks passed) counts. No seed is removed."""
import filecmp
import json
import sys
from pathlib import Path

import main as M

here = Path(__file__).parent
dirs, code = {}, []
for root in map(Path, sys.argv[1:]):
    for f in ("fjsp.py", "agent.py", "fixes.py", "main.py"):
        for g in root.rglob(f):
            if not filecmp.cmp(g, here / f, shallow=False) and g.read_text().replace("\r", "") != (here / f).read_text().replace("\r", ""):
                code.append(str(g))
    for d in root.rglob("runs/seed*"):
        if (d / "finished.json").exists() and json.loads((d / "finished.json").read_text())["tag"] == "main" \
                and int(d.name[4:]) in M.SEEDS:
            dirs.setdefault(d.name, d)
if code:
    raise SystemExit(f"code differs from the tested code: {code}")
rows = [M.seed_row(dirs[k]) for k in sorted(dirs)]
out = M.analyse(rows)
(here / "main_result.json").write_text(json.dumps(dict(result=out, rows=rows), indent=1, default=lambda x: x.item()))
print(json.dumps(out, indent=1, default=lambda x: x.item()))
