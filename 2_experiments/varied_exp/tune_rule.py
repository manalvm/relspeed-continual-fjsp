"""Tunes the Adaptive rule on 200 varied validation episodes in A (never on a test set). Writes rule_tuned.json."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main"))
import fjsp as F
import varied as V


def one(r):
    return float(V.rule_costs(r, "varied-val", "A", 200).mean())


if __name__ == "__main__":
    grid = [r for r in F.RULES]
    with Pool(5) as p:
        c = p.map(one, grid, chunksize=8)
    order = sorted(range(len(grid)), key=c.__getitem__)
    out = dict(best=list(grid[order[0]]), cost=c[order[0]], top5=[(str(grid[i]), c[i]) for i in order[:5]],
               paper_rule=c[grid.index((1.0, 1.0, 5, 15, 0))])
    print(out)
    out["best"] = [None if x == F.INF else x for x in out["best"]]
    Path(__file__).with_name("rule_tuned.json").write_text(json.dumps(out, indent=1, default=str))
