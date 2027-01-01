"""Fast CPU tests of the four experiments (no training)."""
import math
import numpy as np, torch
import rev_exp as E
A, F = E.A, E.F
mk = lambda s, g, stream="train|1|A|0|1", seed=200: None
def sc(s, g, stream, seed=200):
    with E.world(s, seed):
        return F.Scenario(g, "unit|0", False, stream=stream)
plain, rnd = sc(E.OLD["A_est"], "A", "train|1"), sc(E.MODELS["random_A_est"], "A", "train|1")
k = rnd.mult[0] / plain.mult[0]
assert np.allclose(np.array(rnd.mult) / plain.mult, k) and 1 <= k <= 9 and np.isclose(rnd.lb_factor / plain.lb_factor, k)
ks = [sc(E.MODELS["random_A_est"], "A", f"train|{i}").lb_factor / .65 for i in range(300)]
assert min(ks) < 1.2 and max(ks) > 7.5 and abs(np.mean(np.log(ks)) - math.log(3)) < .15
assert np.allclose(sc(E.MODELS["random_A_est"], "A", "val|1").mult, sc(E.OLD["A_est"], "A", "val|1").mult)      # tests: factor 1
assert np.allclose(sc(E.MODELS["random_slow_est"], "B", "train|1").regime_mult, (9, 9, 3, 3, 3)) and not E.MODELS["random_slow_est"]["kappa"]
with E.world(E.MODELS["nobreak_slow_rel"], 200):
    envs = [F.run(F.Scenario(g, f"x|{i}", stream="x"), F.weighted_rule(*A.REFERENCE)) for i in range(200) for g in "AB"]
    assert not any(e[2] in ("fail", "repair") for v in envs for e in v.events)
assert any(e[2] == "fail" for i in range(200) for e in F.run(F.Scenario("A", f"x|{i}", stream="x"), F.weighted_rule(*A.REFERENCE)).events)
assert F.REGIMES["A"][0] == (1000, 20, 1.0) and F.Scenario is E.X.STANDARD                                        # everything restored
c = np.array([E.config(s, j) for s in E.SEEDS for j in (1, 2)])
assert c.min() >= 1 and c.max() <= 9 and len(np.unique(c)) == 120
assert np.allclose(sc(E.MODELS["h2_rel"], "B", "x", 205).regime_mult, E.config(205, 2))
# invariance without failures: a common factor multiplies the makespan of the same decisions
with E.world(E.MODELS["nobreak_std_rel"], 200):
    r = F.weighted_rule(*A.REFERENCE); a = [F.Scenario("B", f"y|{i}", stream="y") for i in range(20)]
    b = [F.Scenario("B", f"y|{i}", stream="y") for i in range(20)]
    for q in b: q.mult = [3 * x for x in q.mult]
    for p, q in zip(a, b):
        e1, acts = F.Env(p), []
        while not e1.done:
            x = r(e1); acts.append(x); e1.step(x)
        e2 = F.Env(q)
        for x in acts: e2.step(x)
        assert np.isclose(e2.t, 3 * e1.t)
# without GRU the output does not depend on the history
with E.world(E.OLD["A_rel"], 200), E.network(False):
    net = A.Agent(*E.X.REL); assert not any(n.startswith(("gru", "speed")) for n, _ in net.named_parameters())
    s = [F.episode("A", "unit", i) for i in range(4)]; h = [A.stream_reference("A", False, "unit", 0)] * 4
    d = A.play(net, s, h, "cpu", False)[0]
    x = {q: torch.from_numpy(d[q]) for q in ("ops", "mach", "glob", "mask", "nxt")}; edge = torch.from_numpy(np.stack([A.Viewer(F.Env(y), None, net.window).edge for y in s]))[torch.from_numpy(d["ep"])]
    o1 = net(x["ops"], x["mach"], edge, x["glob"], x["mask"], x["nxt"], torch.zeros(len(edge), A.H))[0]
    lp = torch.log_softmax(o1, 1).gather(1, torch.from_numpy(d["act"])[:, None])[:, 0]
    assert np.allclose(lp.detach().numpy(), d["logp"], atol=1e-4)
g = np.random.default_rng(0)
for n in range(1, 33):
    v = g.normal(size=n).astype(np.float32); assert E.fast_median(v) == E.REAL_MEDIAN(v)
assert A.Agent is E.REAL_AGENT and np.median is E.REAL_MEDIAN and [len(x) for x in E.GROUPS.values()] == [9, 6, 9, 6]
print("all tests passed;", len(E.MODELS), "models")
