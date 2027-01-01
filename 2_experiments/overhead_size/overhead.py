"""Where does R's extra training time come from? CPU, one thread. Same scenarios for all agents, arms interleaved."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from fast_median import A, fast_median, median
import contextlib
import fjsp as F
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
bad = 0
for M in (5, 7, 10, 15):                                    # the written column must be bit-identical
    for _ in range(50000):
        x = rng.normal(size=M).astype(np.float32); a, b = x.copy(), x.copy()
        a -= np.median(a); b -= median(b); bad += not np.array_equal(a, b)
x = rng.normal(size=5).astype(np.float32)
t = time.perf_counter(); [np.median(x) for _ in range(20000)]; t1 = time.perf_counter(); [median(x) for _ in range(20000)]; t2 = time.perf_counter()
out = dict(columns_that_differ=bad, us_np_median=(t1 - t) / 20000 * 1e6, us_fast_median=(t2 - t1) / 20000 * 1e6)
sc = [F.episode("B", "timing", i) for i in range(64)]
hs = [A.stream_reference("B", False, "timing", i // F.STREAM) for i in range(64)]
ARMS = {"None": ((None, 0), 0), "Estimate": (("graph", 5), 0), "R": (("graph", "relative5"), 0), "R fast": (("graph", "relative5"), 1)}
nets = {}
for k, (i, _) in ARMS.items():
    torch.manual_seed(0); nets[k] = A.Agent(*i)
view, whole, costs = {k: [] for k in ARMS}, {k: [] for k in ARMS}, {}
def replay(window):                                         # encoding only, along a fixed rule trajectory
    n = 0; s = 0.0
    for e, h in zip(sc, hs):
        env = F.Env(e); v = A.Viewer(env, h, window); act = F.weighted_rule(*A.REFERENCE)
        while not env.done:
            q = time.perf_counter(); v.new_events(); v.obs(); s += time.perf_counter() - q; n += 1
            env.step(act(env))
    return s / n * 1e6
for rep in range(5):
    for k, (i, fast) in ARMS.items():
        with fast_median() if fast else contextlib.nullcontext():
            view[k].append(replay(i[1]))
            q = time.perf_counter(); r = A.play(nets[k], sc, hs, "cpu", True); whole[k].append(time.perf_counter() - q)
            costs[k] = A.costs(r[1])
out["encoding_us_per_decision"] = {k: round(float(np.median(v)), 1) for k, v in view.items()}
out["play_seconds_64_episodes"] = {k: round(float(np.median(v)), 3) for k, v in whole.items()}
out["identical_episode_costs_R_and_R_fast"] = bool(np.array_equal(costs["R"], costs["R fast"]))
print(json.dumps(out, indent=1)); (HERE / "overhead_result.json").write_text(json.dumps(out, indent=1))
