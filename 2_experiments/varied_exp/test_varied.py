"""Checks of varied.py. Self-contained (runs on Kaggle before the training)."""
import json, shutil, tempfile
from pathlib import Path
import numpy as np
import torch
import agent as A
import fjsp as F
import varied as V


def ok(name):
    print(f"{name}: PASS", flush=True)


torch.set_num_threads(2)
torch.manual_seed(0)
real_median = np.median
nets = {k: V.Agent(*V.KINDS[k]) for k in V.KINDS}
for n in nets.values():                                     # untrained policies choose almost at random; make them differ
    torch.nn.init.normal_(n.pair[-1].weight, std=1.0)

# 1. Same numbers as the paper's code on its own 5 x 8 factory
for g, c in (("A", "A"), ("B", "std")):
    old = [F.episode(g, "t", i) for i in range(6)]
    lb = F.SPEED[0]
    hs = [A.stream_reference(g, False, "t", 0)] * 6
    new = [V.Scenario(c, s.seed, s.stream, s.jobs, s.types) for s in old]
    for a, b in zip(old, new):
        assert a.mult == b.mult and a.noise == b.noise and b.lb_factor == lb
    for k, net in nets.items():
        want = A.Agent(*V.KINDS[k]); want.load_state_dict(net.state_dict())
        x = A.costs(A.play(want, [F.episode(g, "t", i) for i in range(6)], hs, "cpu", True)[1])
        y = A.costs(V.play(net, new, hs, "cpu", True)[1])
        new = [V.Scenario(c, s.seed, s.stream, s.jobs, s.types) for s in old]
        assert np.allclose(x, y, atol=1e-9), (k, x, y)
ok("identical to the original code on the 5x8 factory")

# 2. Training factories: ranges, constant machines within a stream, mean time, lower bound
seen_M, seen_ops = set(), []
for i in range(300):
    size = V.shape(i)
    s = V.varied("slow", f"x|{i}", f"s|{i // 2}", size)
    n = sum(map(len, s.jobs))
    seen_M.add(len(s.types)); seen_ops.append(n)
    assert n <= V.TOTAL[1] and len(s.jobs) <= size[0] and max(map(len, s.jobs)) <= size[1]
    assert abs(np.mean([t for j in s.jobs for o in j for t in o.values()]) - V.MEAN) < 1e-9
    assert s.types == V.machines(f"s|{i // 2}") and s.types.count(0) == round(.4 * len(s.types))
    assert s.regime_mult == [3.0 if t else 9.0 for t in s.types]
assert seen_M == set(range(4, 16))
ok(f"training factories in range (mean {np.mean(seen_ops):.0f} operations)")

# 3. Padding is invisible: the same episodes alone and in a mixed batch; every schedule is valid
def scenarios():
    out = [V.varied("std", f"p|{i}", f"p|{i}", V.shape(f"p|{i}")) for i in range(6)]
    return out + [V.instance(w)("std", f"p|{w}", f"p|{w}") for w in ("mfjs01", "k2", "dpp03", "mk02")]
hs = [V.reference_history(lambda s, st: V.varied("std", s, st, V.shape(s)), f"p|{i}", f"r|{i}") for i in range(6)]
hs += [V.reference_history(lambda s, st, w=w: V.instance(w)("std", s, st), f"p|{w}", f"r|{w}") for w in ("mfjs01", "k2", "dpp03", "mk02")]
for k, net in nets.items():
    raw = scenarios()
    _, together, _, _ = V.play(net, scenarios(), hs, "cpu", True)
    alone = [V.play(net, [s], [h], "cpu", True)[1][0] for s, h in zip(scenarios(), hs)]
    for r, a, b in zip(raw, together, alone):
        assert abs(a.t - b.t) < 1e-6, (k, a.t, b.t)
        assert a.done and a.t >= a.lb0 and len(a.schedule) == sum(map(len, r.jobs))
        for j, job in enumerate(r.jobs):
            ops = sorted(x for x in a.schedule if x[0] == j)
            assert [x[1] - a.pad[j] for x in ops] == list(range(len(job))) and all(x[2] in job[i] for i, x in enumerate(ops))
            assert all(p[4] <= q[3] + 1e-9 for p, q in zip(ops, ops[1:]))
        for m in range(a.M):
            ops = sorted((x[3], x[4]) for x in a.schedule if x[2] == m)
            assert all(p[1] <= q[0] + 1e-9 for p, q in zip(ops, ops[1:]))
ok("padding is invisible and every schedule is valid")

# 4. Reference history: the backward shortcut gives the full history
make = lambda s, st: V.varied("A", s, st, V.shape(s))
h = A.EMPTY
for e in range(10):
    env = V.Env(make(f"q|{e}", "q")); v, act = V.Viewer(env), F.weighted_rule(*A.REFERENCE)
    while not env.done: env.step(act(env))
    h = A.extend(h, v.episode_events())
assert np.array_equal(h, V.reference_history(make, "q", "q"))
# ... and R's column is the last-5 mean minus the factory median, over real machines only
s = make("q|x", "q"); v = V.Viewer(V.Env(s, (20, 15)), h, "relative5"); a = v.obs()[1]
z = np.array([np.mean([r[-2] for r in h if r[A.FINISH] == 1 and r[m] == 1][-5:] or [0]) for m in range(len(s.types))])
assert np.allclose(a[:, 6], z - real_median(z), atol=1e-6)
ok("reference history and the relative encoding")

# 5. Training: log-probabilities of the update equal those of play; stop and resume; B starts from A
sc = [V.varied("A", f"u|{i}", f"u|{i}", (6, 5)) for i in range(8)]
d, envs, views, edge = V.play(nets["rel"], sc, [A.EMPTY] * 8, "cpu", False)
ev = [x.episode_events() for x in views]
seq = np.zeros((8, A.L + max(map(len, ev)), A.EV), np.float32)
for i, x in enumerate(ev): seq[i, A.L:A.L + len(x)] = x
t = {k: torch.from_numpy(x) for k, x in d.items()}
rows = torch.arange(len(d["ep"]))
with torch.no_grad():
    logits, val = A.forward_batch(nets["rel"], t, torch.from_numpy(seq), edge, torch.arange(8), rows, "cpu")
lp = torch.log_softmax(logits, 1).gather(1, t["act"][:, None])[:, 0]
assert torch.allclose(lp, t["logp"], atol=1e-3) and torch.allclose(val, t["val"], atol=1e-3)
tmp = Path(tempfile.mkdtemp())
A.TRAIN_STREAM = (1, 2)                                      # many new factories in a short run
kw = dict(dev="cpu", batch=32, eval_every=32, n_val=4)
assert V.train("A", "rel", 1, 96, tmp / "A", stop_after=32, **kw) is None
r = V.train("A", "rel", 1, 96, tmp / "A", **kw)
assert [x["episode"] for x in r["log"]] == [0, 32, 64, 96]
b = V.train("std", "rel", 1, 32, tmp / "B", tmp / "A" / "model.pt", **kw)
assert b["log"][0]["val_A"] == r["log"][-1]["val_A"]
shutil.rmtree(tmp)
ok("update matches play; resume works; B starts from A")

# 6. The analysis finds a planted effect and refuses missing seeds
g = np.random.default_rng(0)
def fake(gain):
    E = {}
    for s in V.SEEDS:
        E[s] = {}
        for w, _ in V.tests():
            for m, (c, k, start) in V.MODELS.items():
                f = 1 + (gain if k == "none" and start else 0) + .01 * g.normal()
                for x in ("A", c) if start else ("A",):
                    E[s][f"{m}|{x}|{w}"] = np.full(4, 2 * f)
    return E
rule = {f"{c}|{w}": 2.0 for c in V.CHANGE for w, _ in V.tests()}
assert all(t["verdict"] == "SHOWN" for t in V.analyse(fake(.1), rule)["primary"].values())
z = V.analyse(fake(0), rule)
assert all(t["verdict"] == "NOT SHOWN" and t["little_to_prevent"] for t in z["primary"].values()) and all(z["competitive"].values())
E = fake(0); E.pop(400)
try: V.analyse(E, rule); raise SystemExit("accepted a missing seed")
except ValueError: pass
ok("analysis")
print("all tests passed")
