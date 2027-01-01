"""Runs the locked Stage 3 analysis ONCE on all three parts. Usage: python analyse_stage3.py p1.zip p2.zip p3.zip
Unzips each into its own new folder, checks every part ran the same code as the local files, applies the stop
conditions, then analyses. Writes stage3_result.json."""
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage3 as T                                          # noqa: E402

h = lambda f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n").rstrip()).hexdigest()
LOCAL = {n: (HERE / n if (HERE / n).exists() else T.MAIN / n)
         for n in ("agent.py", "fjsp.py", "fixes.py", "repeats.py", "stage3.py", "stage3_constants.json", "test_stage3.py")}

with tempfile.TemporaryDirectory() as t:
    dirs, stop = [], []
    for i, z in enumerate(sys.argv[1:4]):
        out = Path(t) / f"part{i + 1}"
        zipfile.ZipFile(z).extractall(out)
        for name, f in LOCAL.items():
            got = next(out.rglob(name))
            assert h(got) == h(f), f"{z}: {name} differs from the local file"
        summ = json.loads(next(out.rglob("summary.json")).read_text())
        assert not summ["quick"] and summ["code_tests"].split("/")[0] == summ["code_tests"].split("/")[1], f"{z}: quick or tests failed"
        if summ["finished"] != summ["seeds"]:
            stop.append(f"{z}: finished {summ['finished']} of {summ['seeds']}")
        for d in sorted(out.rglob("runs/seed*")):
            c = d / "checks.json"
            if not c.exists():
                continue
            bad = json.loads(c.read_text())
            if bad:
                stop.append(f"{d.name}: checks {bad}")
            else:
                dirs.append(d)
    result = T.analyse([T.seed_row(d) for d in dirs])
    result["stop"] = stop + result["stop"]
(HERE / "stage3_result.json").write_text(json.dumps(result, indent=1, default=lambda x: x.item()))
print(json.dumps({k: result[k] for k in ("protocol", "status", "seeds", "stop", "claims")}, indent=1, default=lambda x: x.item()))
if result["stop"]:
    print("\nSTOP CONDITION MET: log it in DESIGN_LOG and report before going on.")
