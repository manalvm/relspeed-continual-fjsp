"""Fast CPU tests of the interventions (no training)."""
import math, sys
import numpy as np, torch
import four_exp as E
A, F, X = E.A, E.F, E.X


def columns(g, where, inf, **view):
    with X.factory(where), E.viewer(**view):
        out = []
        for i in range(6):
            sc = F.episode(g, "unit", i)
            h = A.stream_reference(g, False, "unit", 0)
            env = F.Env(sc); v = A.Viewer(env, h, inf[1]); act = F.weighted_rule(*A.REFERENCE)
            for _ in range(15):
                v.new_events(); out.append(v.obs()[1].copy()); env.step(act(env))
        return np.array(out)


base, est = columns("B", "slower", E.REL), columns("B", "slower", E.EST)
p = columns("B", "slower", E.REL, offset=E.L9)
assert np.allclose(p[..., 6], base[..., 6] + E.L9, atol=1e-5) and np.allclose(np.delete(p, 6, -1), np.delete(base, 6, -1))
assert np.allclose(columns("A", "slower", E.REL, offset=E.L9), columns("A", "slower", E.REL))       # never in A
m = columns("B", "slower", E.EST, offset=-E.L3)
s = columns("B", "standard", E.EST)
print("offset: ok | Estimate - log 3 under B' against Estimate under B, first decision:", np.abs(m[0, :, 6] - s[0, :, 6]).max().round(3))
c = columns("B", "slower", E.EST, centre="mean")
assert np.allclose(c[..., 6].mean(-1), 0, atol=1e-5) and np.allclose(c[..., 6], est[..., 6] - est[..., 6].mean(-1, keepdims=True), atol=1e-5)
assert np.all(columns("B", "slower", E.REL, recency=False)[..., 7] == 0)
assert np.allclose(np.median(columns("B", "standard", ("graph", "relative20"))[..., 6], -1), 0, atol=1e-6)
assert A.Viewer.__name__ == "Viewer"
for w, mult in (("up", (1, 1, 1, 1 / 3, 1 / 3)), ("mixed", (3, 1, 1, 1, 1 / 3))):
    with X.factory(w):
        sc = F.episode("B", "unit", 0)
        assert np.allclose(sc.regime_mult, mult) and np.isclose(sc.lb_factor, 0.65 / 3)
        assert F.episode("A", "unit", 0).lb_factor == 0.65
net = A.Agent()
ws = [torch.full_like(q, 2.0) for q in net.parameters()]
with E.penalty(ws, 0.1):
    A.torch.optim.Adam(net.parameters(), 1e-3)
q = next(net.parameters())
with torch.no_grad():
    q += 1
sum((x * 0).sum() for x in net.parameters()).backward()
assert torch.allclose(q.grad, torch.full_like(q, 0.2)) and torch.optim.Adam.__name__ == "Adam"
assert len(E.MODELS) == 3 + 6 + 4 + 21
print("all tests passed;", len(E.MODELS), "models")
