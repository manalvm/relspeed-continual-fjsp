"""Checks for the main run. Run: python test_main.py   (agent_old.py is the Stage 7 agent)"""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import agent as A
import agent_old as Old
import fjsp as F
import main as M

REAL = A.train


def small(*a, **k):
    return REAL(*a, batch=16, eval_every=16, n_val=4, verbose=False, **{x: y for x, y in k.items() if x != "verbose"})


def test_agent_unchanged_for_old_options():
    k = dict(batch=8, eval_every=16, n_val=4, verbose=False, dev="cpu")
    with tempfile.TemporaryDirectory() as t:
        for i, inf in enumerate((dict(), dict(where="graph", window=5), dict(where="graph", window="relative5"),
                                 dict(where="graph", window="joined"), dict(where="graph", window="split"))):
            for m, n in ((Old, "old"), (A, "new")):
                m.train("B", 5, 16, Path(t) / n / str(i), **k, **inf)
            a, b = (torch.load(Path(t) / n / str(i) / "model.pt")["net"] for n in ("old", "new"))
            assert a.keys() == b.keys() and all(torch.equal(a[q], b[q]) for q in a)


def test_recording_changes_nothing_and_is_the_written_column():
    net = A.Agent("graph", "relative5")
    sc = [F.episode("B", "t", i) for i in range(3)]
    hs = [A.stream_reference("B", False, "t", 0)] * 3
    rec = []
    c1 = A.costs(A.play(net, sc, hs, "cpu", True)[1])
    c2 = A.costs(A.play(net, [F.episode("B", "t", i) for i in range(3)], hs, "cpu", True, record=rec)[1])
    assert np.array_equal(c1, c2) and rec and all(x.shape[1] == 5 for x in rec)
    env = F.Env(F.episode("B", "t", 0))
    v = A.Viewer(env, hs[0], "relative5")
    v.new_events()
    assert np.allclose(rec[0][0], v.obs()[1][:, 6])


def test_replay_mixes_one_fifth_A():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seed7"
        (d / "A_none").mkdir(parents=True)
        torch.save(dict(net=A.Agent().state_dict()), d / "A_none" / "model.pt")
        A.train = small
        try:
            assert M.train_one(7, "B_std_replay", d, 48, stop_after=16) is None
        finally:
            A.train = REAL
        st = torch.load(d / "B_std_replay" / "checkpoint.pt", weights_only=False)["streams"]
        share = np.mean([g == "A" for g in st["reg"]])
        assert 0 < share < 0.5 and set(st["reg"]) == {"A", "B"}
        regs = []
        import random
        rng = random.Random(1)
        regs = [M.REPLAY[int(rng.random() * 5)] for _ in range(20000)]
        assert abs(np.mean([g == "A" for g in regs]) - 0.2) < 0.01


def test_frozen_keeps_the_gnn():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seed7"
        (d / "A_none").mkdir(parents=True)
        net = A.Agent()
        torch.save(dict(net=net.state_dict()), d / "A_none" / "model.pt")
        A.train = small
        try:
            M.train_one(7, "B_std_frozen", d, 32)
            M.train_one(7, "B_std_none", d, 32)
        finally:
            A.train = REAL
        a = torch.load(d / "A_none" / "model.pt", map_location="cpu")["net"]
        f, n = (torch.load(d / m / "model.pt", map_location="cpu")["net"] for m in ("B_std_frozen", "B_std_none"))
        g = [k for k in a if k.startswith("gnn.")]
        assert g and all(torch.equal(a[k], f[k]) for k in g) and not all(torch.equal(a[k], n[k]) for k in g)


def test_models_and_claims_are_consistent():
    assert len(M.MODELS) == 14 and sum(m[2] is None for m in M.MODELS.values()) == 4
    for arm, (f, a, b) in M.ARMS.items():
        fb, fa = M.MODELS[b], M.MODELS[a]
        assert fb[0] == f and fb[2] == a and fa[0] == "standard" and (fb[1] == fa[1] or arm == "std_one")
    for c, (w, b) in M.CLAIMS.items():
        assert w in M.ARMS and b in M.ARMS and M.ARMS[w][0] == M.ARMS[b][0]
    assert M.CLAIMS["C5"] == ("std_two", "std_one") and M.ARMS["std_frozen"][1] == "A_none"


def test_statistics():
    assert np.isclose(M.sign_flip(np.arange(1, 9.0)), 2 / 256)
    assert np.isclose(M.sign_flip(np.array([1, 1, 1, 1, 1, 1, 1, -1.0])), 2 * 9 / 256)
    assert np.isclose(M.sign_flip(np.array([2.0, -2.0])), 1.0)
    h = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.allclose([h["a"], h["c"], h["b"]], [0.03, 0.06, 0.06])
    x = np.array([0.0, 1.0, 2.0, 3.0])
    a = np.linspace(-1, 1, 1001)
    assert np.isclose(M.distance(x, a), (0 + 0.02 + 1.02 + 2.02) / 4, atol=1e-9)


def rows(n=10, big=10.0, two=8.0, bad_B=False, slow_bias=0.0):
    out = []
    g = np.random.default_rng(1)
    for i in range(n):
        r = dict(seed=200 + i)
        for arm in M.ARMS:
            f = {"std_none": 16, "std_est": 1.5, "std_rel": 0.3, "std_frozen": 6.7 + big - 10, "std_replay": 1.0,
                 "std_one": 1.0, "std_two": 1.0 + two, "slow_none": 15, "slow_est": 40, "slow_rel": 0.7}[arm]
            f += g.normal(0, 0.5)
            a0 = 2.4
            r |= {f"F_{arm}": f, f"A0_{arm}": a0, f"A1_{arm}": a0 * (1 + f / 100),
                  f"B1_{arm}": 3.6 * (1.03 if bad_B and arm.endswith("rel") else 1.0) + g.normal(0, 0.001)}
            if arm in M.RECORDED:
                r[f"dist_{arm}"] = {"std_est": 0.25, "slow_est": 1.1, "std_rel": 0.18, "slow_rel": 0.19}[arm] + g.normal(0, 0.01)
        out.append(r)
    return out


def test_decision_rules():
    o = M.analyse(rows())
    assert o["status"] == "FULL" and all(c["verdict"] == "CONFIRMED" for c in o["claims"].values()), o["claims"]
    assert o["mechanism"]["verdict"].startswith("SUPPORTED") and o["R_vs_replay"]["as_good"]
    o = M.analyse(rows(two=1.0))
    assert o["claims"]["C5"]["verdict"] == "NOT CONFIRMED" and o["claims"]["C1"]["verdict"] == "CONFIRMED"
    o = M.analyse(rows(big=5.5))                                   # C4: frozen 2.2 against 0.3: below 3 points
    assert o["claims"]["C4"]["verdict"] == "NOT CONFIRMED"
    o = M.analyse(rows(bad_B=True))                                # R 3% worse in B
    assert all(o["claims"][c]["verdict"] == "PARTLY CONFIRMED" for c in ("C1", "C2", "C3", "C4"))
    o = M.analyse(rows(n=7))
    assert o["status"].startswith("TOO FEW") and all(c["verdict"] != "CONFIRMED" for c in o["claims"].values())
    assert all(c["verdict"] == "PARTLY CONFIRMED" for c in o["claims"].values())
    assert M.analyse(rows(n=8))["status"] == "PRELIMINARY" and M.analyse(rows(n=8))["claims"]["C1"]["verdict"] == "CONFIRMED"


def test_main_set_is_locked_without_the_flag():
    try:
        F.episode("A", "main", 0)
    except PermissionError:
        return
    assert F.MAIN_OPEN, "the main set opened without FJSP_MAIN=1"


def test_whole_seed():
    A.train = small
    try:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "seed399"
            for m in M.MODELS:
                M.train_one(399, m, d, 32)
            M.evaluations(d, tag="smoke", n=20)
            assert M.checks(d) == []
            r = M.seed_row(d)
            assert len(r) == 1 + 4 * len(M.ARMS) + len(M.RECORDED) and all(np.isfinite(v) for v in r.values())
            with np.load(d / "evaluations.npz") as z:
                e = dict(z)
            assert {k for k in e if k.startswith("values|")} == {"values|A_est|A", "values|A_rel|A", "values|B_std_est|B",
                                                                 "values|B_std_rel|B", "values|B_slow_est|B", "values|B_slow_rel|B"}
            (d / "B_std_one" / "done.json").unlink()
            assert M.checks(d) == ["B_std_one: not finished"]
    finally:
        A.train = REAL


def test_interrupted_training_continues():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seed5"
        A.train = small
        try:
            assert M.train_one(5, "A_rel", d, 48, stop_after=16) is None
            assert M.train_one(5, "A_rel", d, 48)["episodes"] == 48
        finally:
            A.train = REAL


def run_all():
    out = []
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                out.append((name[5:].replace("_", " "), "PASS", ""))
            except Exception as e:
                out.append((name[5:].replace("_", " "), "FAIL", repr(e)[:400]))
    return out


if __name__ == "__main__":
    r = run_all()
    for x in r:
        print(*x)
    raise SystemExit(any(x[1] == "FAIL" for x in r))
