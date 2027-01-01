"""Trained agents of the main experiment on larger factories they never saw. Evaluation only, no training. CPU.

Agents: None, Estimate, R (12 seeds, 200-211): after A, after A -> B (standard change), after A -> B' (larger change).
Factories (fjsp.SIZES): 10x8-m10, 10x8-m7 (busier), 15x10-m15. New episodes, set "size-final", 200 per regime and size.
The change is defined by machine type as in the paper: fast x3, slow x1 (standard); fast x9, slow x3 (larger).
Also: the Adaptive rule with the parameters tuned on the small factory in A, on the same episodes.

RULES FIXED BEFORE THE RUN
  Forgetting on a size = 100 (cost in A after B / cost in A before B - 1), same agent, same episodes.
  Six comparisons None - R (3 sizes x 2 changes): exact sign-flip over 12 seeds, Holm over the six.
  R's advantage carries over to a size if p_Holm < 0.05 and the mean difference is >= 3 points. Everything is reported.
  The rest (Estimate, cost in B, the rule) is descriptive.
Command line:  python size_eval.py [--n 200] [--workers 6] [--seeds ...] [--out size_raw.json]
"""
import argparse, contextlib, io, json, os, sys, time, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "rule_baseline")]
import torch
import rule_baseline as RB
from fast_median import A, fast_median
import fixes as X
import fjsp as F

ZIPS = ["Main run1.zip", "Main run, part 2.zip", "Main run, part 3.zip"]
SIZES, KINDS = ["10x8-m10", "10x8-m7", "15x10-m15"], {"none": X.NONE, "est": X.EST, "rel": X.REL}
TAG, RULE = "size-final", (1.0, 1.0, 5, 15, 0)             # adaptive rule: parameters tuned on A, 5x8


@contextlib.contextmanager
def factory(change, size):
    """X.factory for a factory of any size: the slowdown follows the machine type."""
    fast, slow = {"standard": (3, 1), "slower": (9, 3)}[change]
    old = X.B_CHANGE[change]
    X.B_CHANGE[change] = tuple(fast if t == 0 else slow for t in F.SIZES[size]["types"])
    try:
        with X.factory(change):
            yield
    finally:
        X.B_CHANGE[change] = old


def load(seed, model):
    with zipfile.ZipFile(HERE.parent / "main" / ZIPS[(seed - 200) // 4]) as z:
        name = next(n for n in z.namelist() if n.endswith(f"seed{seed}/{model}/model.pt"))
        net = A.Agent(*KINDS[model.split("_")[-1]])
        net.load_state_dict(torch.load(io.BytesIO(z.read(name)), map_location="cpu")["net"])
    return net


def task(x):
    torch.set_num_threads(1)
    seed, size, n = x
    out = {}
    with fast_median():
        for change, short in (("standard", "std"), ("slower", "slow")):
            with factory(change, size):
                if seed is None:                                                       # the rule
                    kw = F.SIZES[size]
                    for g in ("A", "B"):
                        if g == "A" and change == "slower":
                            continue
                        c = []
                        for i in range(n):
                            sc = F.episode(g, TAG, i, **kw)
                            h = A.stream_reference(g, False, TAG, i // F.STREAM, size)
                            env = F.run(sc, RB.adaptive(RULE, RB.history_ratios(h, len(sc.types))))
                            c.append(env.t / env.lb0)
                        out[f"rule|{g if g == 'A' else short}"] = float(np.mean(c))
                    continue
                for k in KINDS:
                    if change == "standard":
                        out[f"A_{k}|A"] = float(A.evaluate(load(seed, f"A_{k}"), "A", TAG, n, "cpu", size=size).mean())
                    net = load(seed, f"B_{short}_{k}")
                    for g in ("A", "B"):
                        out[f"B_{short}_{k}|{g}"] = float(A.evaluate(net, g, TAG, n, "cpu", size=size).mean())
    return dict(seed=seed, size=size, cost=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="*", default=list(range(200, 212)))
    p.add_argument("--sizes", nargs="*", default=SIZES)
    p.add_argument("--out", default="size_raw.json")
    a = p.parse_args()
    t0, rows = time.time(), []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(task, [(s, z, a.n) for z in reversed(a.sizes) for s in [None, *a.seeds]]):
            rows.append(r)
            print(r["seed"], r["size"], f"{(time.time() - t0) / 60:.1f} min", flush=True)
            (HERE / a.out).write_text(json.dumps(dict(protocol=__doc__, n=a.n, rows=rows), indent=1))
