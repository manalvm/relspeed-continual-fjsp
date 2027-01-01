"""Checks of the adapter. Needs no downloaded file."""
import random, time
import numpy as np
import bench as B
from bench import A, F, X, Z
jobs, M = B.parse("2 3\n2 2 0 5 1 7 1 2 4\n1 3 0 1 1 2 2 3\n")
assert M == 3 and jobs == [[{0: 5, 1: 7}, {2: 4}], [{0: 1, 1: 2, 2: 3}]]
inst = B.adapt(jobs, M)
assert abs(np.mean([t for j in inst[0] for o in j for t in o.values()]) - B.MEAN) < 1e-9 and inst[1].count(0) == 1 and inst[1][0] == 0
print("parser, scaling, types: ok")

# 1. One of our own factories, passed through the adapter as if it were a file, must give exactly the original costs.
net = {k: Z.load(200, f"B_slow_{k}") for k in Z.KINDS}
for change in ("standard", "slower"):
    for g in "AB":
        with X.factory(change):
            sc = F.episode(g, "t", 3); own = (sc.jobs, sc.types)
            h = A.stream_reference(g, False, "t", 0)
            want = {k: A.costs(A.play(net[k], [F.episode(g, "t", 3)], [h], "cpu", True)[1])[0] for k in net}
        with B.world(own, change):
            sc2 = F.episode(g, "t", 3)
            assert np.allclose(sc.mult, sc2.mult) and sc.lb_factor == sc2.lb_factor
            got = {k: A.costs(A.play(net[k], [sc2], [h], "cpu", True)[1])[0] for k in net}
        assert all(abs(want[k] - got[k]) < 1e-9 for k in net), (change, g, want, got)
print("own factory through the adapter: identical costs")

# 2. Different job lengths: every real operation runs once, in order, on an eligible machine, no overlap; bound holds.
r = random.Random(1)
raw = [[{m: float(r.randint(1, 20)) for m in r.sample(range(8), r.randint(1, 4))} for _ in range(r.randint(3, 9))] for _ in range(12)]
inst = B.adapt(raw, 8)
t = time.time()
with B.world(inst, "standard"):
    for k in net:
        env = A.play(net[k], [F.episode("B", "t", 5)], [A.stream_reference("B", False, "t", 0)], "cpu", True)[1][0]
        assert env.done and env.t >= env.lb0 and len(env.schedule) == sum(map(len, raw))
        for j, job in enumerate(raw):
            ops = sorted(x for x in env.schedule if x[0] == j)
            assert [x[1] - env.pad[j] for x in ops] == list(range(len(job))) and all(x[2] in job[i] for i, x in enumerate(ops))
            assert all(a[4] <= b[3] + 1e-9 for a, b in zip(ops, ops[1:]))
        for m in range(8):
            ops = sorted((x[3], x[4]) for x in env.schedule if x[2] == m)
            assert all(a[1] <= b[0] + 1e-9 for a, b in zip(ops, ops[1:]))
assert F.Env is B.REAL and F.Scenario is X.STANDARD
print("different job lengths: valid schedules; simulator restored")

# 3. Speed: a set the size of mk10 (20 jobs, 15 machines, about 240 operations)
raw = [[{m: float(r.randint(5, 19)) for m in r.sample(range(15), 3)} for _ in range(12)] for _ in range(20)]
with B.world(B.adapt(raw, 15), "standard"), B.fast_median():
    B.torch.set_num_threads(1); t = time.time(); A.evaluate(net["rel"], "A", "t", 40, "cpu"); print(f"one set of 40 episodes, largest size: {time.time() - t:.0f} s")
print("all tests passed")
