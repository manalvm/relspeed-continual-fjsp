"""Checks for Stage 7. Run: python test_fixes.py   (agent_old.py is the agent of Stage 6)"""
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

import agent as A
import agent_old as Old
import fixes as X
import fjsp as F

REAL = A.train


def small(*a, **k):
    return REAL(*a, batch=16, eval_every=16, n_val=4, verbose=False, **k)


def test_old_agents_unchanged():
    """Without the relative form, training equals the Stage 6 agent bit for bit (no estimate, estimate, true values)."""
    k = dict(batch=8, eval_every=16, n_val=4, verbose=False, dev="cpu")
    with tempfile.TemporaryDirectory() as t:
        for i, inf in enumerate((dict(), dict(where="graph", window=5), dict(where="graph", window="joined"))):
            for m, n in ((Old, "old"), (A, "new")):
                m.train("B", 5, 16, Path(t) / n / str(i), **k, **inf)
            a, b = (torch.load(Path(t) / n / str(i) / "model.pt")["net"] for n in ("old", "new"))
            assert a.keys() == b.keys() and all(torch.equal(a[q], b[q]) for q in a)


def test_relative_estimate_by_hand():
    h = A.reference_history("B", False, "x", "y", episodes=2)
    env = F.Env(F.Scenario("B", "e", stream="x"))
    plain, rel, act = A.Viewer(env, h, 5), A.Viewer(env, h, "relative5"), F.weighted_rule(*F.RULES[0])
    while not env.done:
        for v in (plain, rel):
            v.new_events()
        p, r = plain.obs()[1], rel.obs()[1]
        assert np.allclose(r[:, 6], p[:, 6] - np.median(p[:, 6]), atol=1e-6) and np.array_equal(np.delete(r, 6, 1), np.delete(p, 6, 1))
        env.step(act(env))


def test_relative_ignores_a_common_slowdown():
    """The same factory, every machine 2x slower: relative values unchanged, plain values shifted by log 2."""
    h = A.reference_history("A", False, "x", "y", episodes=3)
    h2 = h.copy()
    fin = h2[:, A.FINISH] == 1
    h2[fin, -2] += math.log(2)
    env = F.Env(F.Scenario("A", "e", stream="x"))
    a, b = (A.Viewer(env, x, "relative5").obs()[1] for x in (h, h2))
    c, d = (A.Viewer(env, x, 5).obs()[1] for x in (h, h2))
    assert np.allclose(a, b, atol=1e-5) and np.allclose(d[:, 6] - c[:, 6], math.log(2), atol=1e-5)


def test_factories():
    std = {g: F.episode(g, "t", 3) for g in "AB"}
    for f, ch in X.B_CHANGE.items():
        with X.factory(f):
            a, b = F.episode("A", "t", 3), F.episode("B", "t", 3)
            own = [1.0] * 5 if f in X.EQUAL else std["A"].speed
            assert np.allclose(a.mult, own) and np.allclose(b.mult, np.multiply(own, ch)) and b.speed == a.speed
            assert a.jobs == std["A"].jobs and b.noise == std["B"].noise and not any(b.flag)
            assert np.isclose(a.lb_factor, 0.65) and np.isclose(b.lb_factor, 0.65 * min(ch))
    assert np.isclose(min(X.B_CHANGE["h1"]) * 0.65, 1.3)
    for g in "AB":                                                  # everything is restored
        assert F.episode(g, "t", 3).mult == std[g].mult and F.Scenario is X.STANDARD and F.SPEED == (0.65, 1.54)
    try:
        with X.factory("h3"):
            raise KeyError
    except KeyError:
        pass
    assert F.SPEED == (0.65, 1.54) and not A._REF


def test_standard_factory_is_the_old_simulator():
    a = [F.run(F.episode(g, "t", i), F.weighted_rule(*F.RULES[i])) for g in "AB" for i in range(4)]
    with X.factory("standard"):
        b = [F.run(F.episode(g, "t", i), F.weighted_rule(*F.RULES[i])) for g in "AB" for i in range(4)]
    assert all(x.events == y.events and x.lb0 == y.lb0 for x, y in zip(a, b))


def test_lower_bound_holds():
    for f in X.B_CHANGE:
        with X.factory(f):
            for g in "AB":
                for i in range(0, 300, 15):
                    env, act, low = F.Env(F.episode(g, "t", i)), F.weighted_rule(*F.RULES[i % 300]), []
                    low.append(env.lb)
                    while not env.done:
                        env.step(act(env))
                        low.append(env.lb)
                    assert max(low) <= env.t + 1e-6, (f, g, i)


def test_histories_belong_to_their_factory():
    for f in list(X.B_CHANGE) + ["standard"]:
        with X.factory(f):
            err = []
            for k in range(8):
                sc = F.episode("B", "t", k * F.STREAM)
                err += list(A.Viewer(F.Env(sc), A.stream_reference("B", False, "t", k), 5).obs()[1][:, 6] - np.log(sc.mult))
            assert -0.05 < np.mean(err) < 0.2 and np.std(err) < 0.15, (f, np.mean(err), np.std(err))


def test_arms_are_paired_correctly():
    assert len(X.MODELS) == 20 and sum(m[3] is None for m in X.MODELS.values()) == 5
    for arm, (f, a, b) in X.ARMS.items():
        fa, fb = X.MODELS[a], X.MODELS[b]
        assert fb[1] == f and fb[3] == a and fb[2] == fa[2]
        assert (fa[1] in X.EQUAL) == (f in X.EQUAL) or arm.endswith("_w")
    assert X.ARMS["equal_w"][1] == X.ARMS["h3_w"][1] == "A_est" == X.ARMS["standard_est"][1]
    assert X.ARMS["h3_est"][1] == "A_eq_est" and X.ARMS["h1_rel"][1] == "A_rel"


def rows(est=6.0, rel=2.0, w=2.0, none=10.0, a_rel=2.40, b_rel=3.6, std_rel=1.0, h2_est=None, h2_rel=None):
    out = []
    v = lambda x, i: x[i] if isinstance(x, list) else x
    for i, s in enumerate(X.SEEDS):
        r = dict(seed=s)
        for arm, (f, a, b) in X.ARMS.items():
            kind = arm.split("_")[1]
            R_ = {"none": none, "est": est, "rel": rel, "w": w}[kind]
            if f == "standard":
                R_ = {"est": 1.0, "rel": std_rel}[kind]
            if f == "h2" and kind == "est" and h2_est is not None:
                R_ = h2_est
            if f == "h2" and kind == "rel" and h2_rel is not None:
                R_ = h2_rel
            r |= {f"R_{arm}": v(R_, i), f"A0_{arm}": a_rel if kind == "rel" else 2.4, f"A1_{arm}": 2.5,
                  f"B1_{arm}": b_rel if kind == "rel" else 3.6}
        out.append(r)
    return out


def test_decision_rules():
    f = lambda fix, **k: X.analyse(rows(**k), X.SEEDS)["fixes"][fix]["verdict"]
    assert f("rel") == "PASS" and f("w") == "PASS"
    assert f("rel", rel=3.5) == "FAIL" and f("rel", rel=[-14.0, 5, 5, 5, 5]) == "FAIL"   # too small; mean 4.8 but median 1
    assert f("rel", rel=[1, 1, 1, 9, 9]) == "FAIL"                                     # only 3 seeds
    assert f("rel", h2_est=2.0) == "PASS, supported by one factory"                     # h2 does not count
    assert f("rel", h2_est=6.0, h2_rel=5.0) == "FAIL"                                  # counts, not won
    assert f("rel", none=4.0) == "UNINFORMATIVE" == f("w", none=4.0)
    assert f("rel", std_rel=3.5) == "FAIL" and f("rel", std_rel=2.9) == "PASS"         # harm in the standard factory
    assert f("rel", a_rel=2.43) == "FAIL" and f("rel", b_rel=3.64) == "FAIL" and f("rel", b_rel=3.63) == "PASS"
    try:
        X.analyse(rows()[:-1], X.SEEDS)
    except ValueError:
        return
    raise AssertionError("an incomplete set was analysed")


def test_whole_seed():
    A.train = small
    try:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "seed300"
            for fam in X.FAMILIES:
                X.train_family(300, fam, d, 32)
                X.evaluations(d, fam, n=40)
            r = X.seed_row(d)
            assert len(r) == 1 + 4 * len(X.ARMS) and all(np.isfinite(x) for x in r.values())
            assert r["A0_equal_w"] != r["A0_standard_est"] and r["A0_h3_w"] == r["A0_equal_w"]
            assert len(list(d.glob("*/model.pt"))) == 20
    finally:
        A.train = REAL


def test_interrupted_training_continues():
    with tempfile.TemporaryDirectory() as t, X.factory("h1"):
        k = dict(where="graph", window="relative5")
        assert small("B", 3, 48, Path(t) / "x", stop_after=16, **k) is None
        assert small("B", 3, 48, Path(t) / "x", **k)["episodes"] == 48


def run_all():
    out = []
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                out.append((name[5:].replace("_", " "), "PASS", ""))
            except Exception as e:
                out.append((name[5:].replace("_", " "), "FAIL", repr(e)))
    return out


if __name__ == "__main__":
    r = run_all()
    for x in r:
        print(*x)
    raise SystemExit(any(x[1] == "FAIL" for x in r))
