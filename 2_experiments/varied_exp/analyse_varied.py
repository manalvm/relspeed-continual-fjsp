"""Applies the rules fixed in varied.py to the six Kaggle outputs (varied_part1_results.zip ... in this folder). Run once, when all are finished."""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "main"))
import varied as V


def collect(folder):
    E, rule = {}, []
    for f in sorted(Path(folder).glob("varied_part*.zip")):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n.endswith("finished.json"):
                    s = json.loads(z.read(n))
                    assert s["scale"] == 1, f"{n}: smoke test"
                    base = n[:-len("finished.json")]
                    assert json.loads(z.read(base + "checks.json")) == [], n
                    with np.load(io.BytesIO(z.read(base + "evaluations.npz"))) as e:
                        E[s["seed"]] = dict(e)
                elif n.endswith("runs/rule.json"):
                    rule.append(json.loads(z.read(n)))
                elif n.split("/")[-1] == "varied.py":
                    assert z.read(n).decode().split() == (H / "varied.py").read_text(encoding="utf8").split(), f"{f}: different code"
    assert rule and all(r.keys() == rule[0].keys() and all(np.allclose(r[k], rule[0][k]) for k in r) for r in rule), "the rule costs differ between parts"
    return E, {k: float(np.mean(v)) for k, v in rule[0].items()}


if __name__ == "__main__":
    out = V.analyse(*collect(sys.argv[1] if len(sys.argv) > 1 else H))
    for k, v in out.items():
        print(k.upper())
        for a, b in v.items():
            print("  ", a, {x: y for x, y in b.items() if x != "seeds"} if isinstance(b, dict) else b)
    (H / "varied_result.json").write_text(json.dumps(out, indent=1))
