"""Checks for the server problem. Run: python test_servers.py"""
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

import servers as V


def ep(regime="A", factory="standard", slow=3.0, n=4, tag="t", e=0):
    return V.Episodes(tag, list(range(n)), e, regime, factory, slow)


def test_slowdowns():
    assert np.allclose(V.slowdown("A", "slower", 5), 1)
    assert np.allclose(V.slowdown("B", "standard", 3), [3, 3, 1, 1, 1])
    assert np.allclose(V.slowdown("B", "slower", 3), [9, 9, 3, 3, 3])
    assert np.allclose(V.slowdown("B", "standard", 5), [5, 5, 1, 1, 1])
    assert np.allclose(V.slowdown("B", "slower", 5), [15, 15, 3, 3, 3])


def test_episodes_and_nominal_times():
    a, b = ep("A"), ep("B")
    assert np.array_equal(a.speed, b.speed) and np.allclose(b.mult[0], [3, 3, 1, 1, 1])
    j = a.jtype[0, 0]
    exp = a.size[0, 0] * np.array([1, 1, 1.6, 1.6, 1.6]) * np.array([[1, 1, 1, 1, 1], [1.5, 1.5, .8, .8, .8]])[j]
    assert np.allclose(a.nom[0, 0], exp) and np.all(np.diff(a.arr, axis=1) > 0)
    assert np.array_equal(ep("A").arr, a.arr)                                  # reproducible


def test_fifo_finish_times_by_hand():
    e = ep()
    sim = V.Sim(e, V.empty_history(e.B))
    t0, t1 = e.arr[0, 0], e.arr[0, 1]
    sim.step(0, np.zeros(e.B, int))
    sim.step(1, np.zeros(e.B, int))
    act = lambda j: e.nom[0, j, 0] * e.speed[0, 0] * e.mult[0, 0] * e.noise[0, j]
    f0 = t0 + act(0)
    f1 = max(t1, f0) + act(1)
    assert np.isclose(sim.resp[0, 0], f0 - t0) and np.isclose(sim.resp[0, 1], f1 - t1)


def test_queue_is_nominal_and_estimate_by_hand():
    e = ep()
    sim = V.Sim(e, V.empty_history(e.B))
    for j in range(8):
        sim.step(j, np.full(e.B, j % 2))
    t = np.full(e.B, 1e9)                                                       # everything finished
    q, est, st = sim._seen(t)
    assert np.allclose(q, 0)
    lr = np.log(e.speed[:, 0, None] * e.noise[:, [4, 6]])                       # last 5 jobs on server 0: 0,2,4,6 -> 4 jobs
    lr0 = np.log(e.speed[:, 0, None] * e.noise[:, [0, 2, 4, 6]]).mean(1)
    assert np.allclose(est[:, 0], lr0) and np.allclose(est[:, 2:], 0) and np.allclose(st[:, 2:], 1)
    q, _, _ = sim._seen(np.full(e.B, -1.0))                                     # nothing finished yet
    assert np.allclose(q[:, 0], e.nom[:, [0, 2, 4, 6], 0].sum(1))


def test_history_carries_last_five():
    e = ep()
    sim = V.Sim(e, V.empty_history(e.B))
    for j in range(14):
        sim.step(j, np.zeros(e.B, int))
    hv, hn = sim.history()
    assert np.all(hn[:, 0] == 5) and np.all(hn[:, 1:] == 0)
    assert np.allclose(hv[:, 0], np.log(e.speed[:, 0, None] * e.noise[:, 9:14]))
    e2 = ep(e=1)
    s2 = V.Sim(e2, (hv, hn))
    _, est, _ = s2._seen(e2.arr[:, 0])
    assert np.allclose(est[:, 0], hv[:, 0].mean(1))
    s2.step(0, np.zeros(e.B, int))
    hv2, hn2 = s2.history()
    assert np.allclose(hv2[:, 0, :4], hv[:, 0, 1:]) and np.all(hn2[:, 0] == 5)


def test_forms():
    a, b = ep("A"), ep("B")
    sa, sb = V.Sim(a, V.empty_history(4)), V.Sim(b, V.empty_history(4))
    for j in range(10):
        sa.step(j, np.full(4, j % 5)); sb.step(j, np.full(4, j % 5))
    o1, o2 = sa.obs(10, "one"), sa.obs(10, "two")
    assert np.array_equal(o1, o2)                                               # identical in A
    d = V.in_dim("none")
    assert np.allclose(sb.obs(10, "one")[:, d:d + 5], np.log(b.speed * b.mult))
    assert np.allclose(sb.obs(10, "two")[:, d + 5:], [3 > 1, 3 > 1, 0, 0, 0])
    e, r = sb.obs(10, "est"), sb.obs(10, "rel")
    assert np.allclose(r[:, d:d + 5], e[:, d:d + 5] - np.median(e[:, d:d + 5], 1, keepdims=True), atol=1e-6)
    assert all(sb.obs(10, f).shape[1] == V.in_dim(f) for f in V.FORMS)
    assert np.allclose(e[:, d + 5:], 0) and np.allclose(r[:, d + 5:], 0)          # no staleness column
    n_a, n_b = V.Sim(a, V.empty_history(4)).obs(0, "none"), V.Sim(b, V.empty_history(4)).obs(0, "none")
    assert np.array_equal(V.Sim(ep("A", n=4), V.empty_history(4)).obs(0, "none")[:, :15], n_a[:, :15])


def test_none_sees_no_speed_before_any_job():
    a = ep("A")
    b = V.Episodes("t", list(range(4)), 0, "A")
    b.speed = b.speed * 2.0
    x, y = V.Sim(a, V.empty_history(4)).obs(0, "none"), V.Sim(b, V.empty_history(4)).obs(0, "none")
    assert np.array_equal(x, y)


def test_oracle_beats_reference():
    e = ep("B", n=40)
    o = V.run(e, V.empty_history(40), V.oracle_rule).resp.mean()
    r = V.run(e, V.empty_history(40), V.reference_rule).resp.mean()
    assert o < r


def test_training_resumes_and_continues():
    with tempfile.TemporaryDirectory() as t:
        assert V.train(1, "rel", "A", "standard", 3.0, 64 * 12, Path(t) / "x", batch=64, stop_after=640) is None
        c = torch.load(Path(t) / "x" / "checkpoint.pt", weights_only=False)
        assert c["ep"] == 640 and c["hist"] is not None
        assert V.train(1, "rel", "A", "standard", 3.0, 64 * 12, Path(t) / "x", batch=64)["episodes"] == 768


def test_b_starts_from_its_a_agent():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seed9"
        V.train_one(9, "A_true", d, 64, 3.0, batch=64)
        V.train_one(9, "B_std_one", d, 64, 3.0, batch=64, lr=0.0)            # lr 0: weights must stay
        a, b = (torch.load(d / m / "model.pt")["net"] for m in ("A_true", "B_std_one"))
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_models_and_claims():
    assert len(V.MODELS) == 12
    for arm, (f, a, b) in V.ARMS.items():
        assert V.MODELS[b][0] == f and V.MODELS[b][2] == a and V.MODELS[a][0] == "standard"
        assert V.MODELS[b][1] == V.MODELS[a][1] or arm == "std_one"
    assert V.CLAIMS == {"S1": ("std_none", "std_rel"), "S2": ("slow_est", "slow_rel"), "S3": ("std_two", "std_one")}


def rows(n=10, none=10.0, two=8.0, slow_est=20.0, rel_B=1.0):
    g, out = np.random.default_rng(0), []
    for i in range(n):
        r = dict(seed=600 + i, probe=0.1, reference_A_standard=1.07)
        for arm in V.ARMS:
            f = {"std_none": none, "std_est": 1, "std_rel": 0.5, "std_one": 1, "std_two": 1 + two, "slow_none": none,
                 "slow_est": slow_est, "slow_rel": 0.7}[arm] + g.normal(0, 0.3)
            r |= {f"F_{arm}": f, f"A0_{arm}": 1.1, f"A1_{arm}": 1.1 * (1 + f / 100),
                  f"B1_{arm}": 1.2 * (rel_B if arm.endswith("rel") else 1.0) + g.normal(0, 0.0005)}
        out.append(r)
    return out


def test_pilot_rules():
    p = V.pilot(rows(5))
    assert p["none_forgets_enough"] and all(p["testable"].values()) and p["decision"] == "go to the main run"
    p = V.pilot(rows(5, none=4.0, two=1.0))
    assert not p["none_forgets_enough"] and p["decision"].startswith("change once")
    assert p["testable"] == {"S1": True, "S2": True, "S3": False}


def test_decision_rules():
    o = V.analyse(rows(), ["S1", "S2", "S3"])
    assert all(o["claims"][c]["verdict"] == "CONFIRMED" for c in V.CLAIMS) and o["status"] == "FULL"
    o = V.analyse(rows(), ["S1", "S2"])
    assert o["claims"]["S3"]["verdict"].startswith("NOT TESTABLE")
    o = V.analyse(rows(rel_B=1.03), ["S1", "S2", "S3"])
    assert o["claims"]["S1"]["verdict"] == "PARTLY CONFIRMED" and o["claims"]["S3"]["verdict"] == "CONFIRMED"
    o = V.analyse(rows(two=1.5), ["S1", "S2", "S3"])
    assert o["claims"]["S3"]["verdict"] == "NOT CONFIRMED"
    o = V.analyse(rows(n=7), ["S1"])
    assert o["status"].startswith("TOO FEW") and o["claims"]["S1"]["verdict"] == "PARTLY CONFIRMED"
    assert np.isclose(V.sign_flip(np.arange(1, 11.0)), 2 / 1024)


def test_whole_seed():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seed499"
        for m in V.MODELS:
            V.train_one(499, m, d, 64, 3.0, batch=64)
        V.evaluations(d, 3.0, "smoke", streams=4)
        assert V.checks(d) == []
        r = V.seed_row(d)
        assert all(np.isfinite(v) for v in r.values()) and len([k for k in r if k.startswith("F_")]) == 8


def run_all():
    out = []
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                out.append((name[5:].replace("_", " "), "PASS", ""))
            except Exception as e:
                out.append((name[5:].replace("_", " "), "FAIL", repr(e)[:300]))
    return out


if __name__ == "__main__":
    r = run_all()
    for x in r:
        print(*x)
    raise SystemExit(any(x[1] == "FAIL" for x in r))
