"""Checks for 5g Stage 3 (factory). Run: python test_stage3.py"""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import stage3 as T
A, F, X = T.A, T.F, T.X
HERE = Path(__file__).resolve().parent
RAN = {"agent.py": "80fb16c0dbcb084646e094fb4fdefd8246e900a9b0e295045865c75503a401de",     # as run in 5e
       "fjsp.py": "61b836b7dad462d2889508d872c94a457fb31aa23275a92d8e1a6211376d862f",
       "fixes.py": "79533ffcfaf2400b77b968867fa4abda9d30d5b9077aafdb01a599331c750ec3",
       "repeats.py": "fe71bfe981678541b8002d73f8539b9e8b599a06ec6b0577aa7c41b313901c4e"}


def views(steps=12, regime="B"):
    """The same episode seen by Estimate, R, F2 and F2-abs viewers after `steps` reference-rule decisions."""
    with X.factory("standard"):
        h = A.stream_reference(regime, False, "t3", 0)
        envs = {w: F.Env(F.episode(regime, "t3", 0)) for w in (5, "relative5", "f2", "f2abs", 0)}
        vs = {w: A.Viewer(e, h, w) for w, e in envs.items()}
        act = F.weighted_rule(*A.REFERENCE)
        for _ in range(steps):
            for w, e in envs.items():
                vs[w].new_events()
                e.step(act(e))
        for v in vs.values():
            v.new_events()
        return vs


def test_factory_files_are_the_ones_that_ran():
    for name, h in RAN.items():
        f = HERE / name if (HERE / name).exists() else T.MAIN / name
        assert hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n").rstrip()).hexdigest() == h, name


def test_old_encodings_unchanged():
    vs = views()
    for w in (5, "relative5", 0):
        a, b = vs[w].obs(), T._obs(vs[w])
        assert all(np.array_equal(x, y) for x, y in zip(a, b)), w


def test_f2_by_hand():
    vs = views()
    e, v = vs["f2"].env, vs["f2"]
    left = np.array([max(e.est[m] - e.t, 0) if e.cur[m] is not None else 0 for m in range(e.M)])
    est = vs[5].obs()[1][:, 6]
    y = np.log1p(left * np.exp(est))
    mach, ref = v.obs()[1], vs[5].obs()[1]
    assert np.allclose(mach[:, 3], y - np.median(y), atol=1e-5) and (left > 0).any()
    assert np.allclose(mach[:, [4, 6]], 0) and np.allclose(mach[:, 7], ref[:, 7])
    assert np.array_equal(np.delete(mach, [3, 4, 6], 1), np.delete(ref, [3, 4, 6], 1))
    ab = vs["f2abs"].obs()[1]
    assert np.allclose(ab[:, 3], (y - T.ABS_MEAN) / T.ABS_SD * T.F2_SD + T.F2_MEAN, atol=1e-5)


def test_constants_reproduce():
    f2, ab = T.scale_values()
    c = json.loads(T.CONSTANTS.read_text())["values"]
    assert np.allclose([f2.mean(), f2.std(), ab.mean(), ab.std()], c) and np.allclose(c, [T.F2_MEAN, T.F2_SD, T.ABS_MEAN, T.ABS_SD])


def test_agents_play():
    with X.factory("standard"):
        sc = [F.episode("A", "t3p", i) for i in range(3)]
        hs = [A.stream_reference("A", False, "t3p", 0)] * 3
        for f, (w, win) in T.FORMS.items():
            torch.manual_seed(0)
            envs = A.play(A.Agent(w, win), sc, hs, "cpu", True)[1]
            assert all(e.done for e in envs), f


def test_models_and_claims():
    assert len(T.MODELS) == 15 and len(T.ARMS) == 10 and T.SEEDS == list(range(900, 910)) and len(T.CLAIMS) == 8
    assert {T.F2_OF(o) for o in T.CLAIMS.values()} == {"std_f2", "slow_f2"} and T.TAG == "stage3"
    assert T.MODELS["B_slow_f2"] == ("slower", "f2", "A_f2") and "factory protocol of 5e" in T.PROTOCOL


def rows(n=10, f2=1.0, worseA=0.0, flip=0, collapse=False):
    g, out = np.random.default_rng(4), []
    for i in range(n):
        r = dict(seed=900 + i)
        for arm in T.ARMS:
            fa, f = arm.split("_", 1)
            base = {"none": 13, "est": 8, "rel": 6, "f2": f2, "f2abs": 7}[f] * (1 if fa == "std" else 2)
            if f == "f2" and i < flip:
                base = 40
            if collapse and f == "est":
                base = 80
            fz = base + g.normal(0, 0.3)
            a0 = 2.4 * (1 + worseA / 100 if f == "f2" else 1)
            r |= {f"F_{arm}": fz, f"A0_{arm}": a0, f"A1_{arm}": a0 * (1 + fz / 100), f"B0_{arm}": 4.0, f"B1_{arm}": 3.6,
                  f"L_{arm}": 11.1, f"W_{arm}": 0.3, **{f"raw{k}_{arm}": 100.0 for k in ("A0", "A1", "B0", "B1")}}
        out.append(r)
    return out


def test_decision_rules():
    o = T.analyse(rows())
    assert o["status"] == "FULL" and o["stop"] == [] and all(c["verdict"] == "CONFIRMED" for c in o["claims"].values())
    o = T.analyse(rows(worseA=2.0))
    assert all(c["verdict"] == "PARTLY CONFIRMED" for c in o["claims"].values())
    o = T.analyse(rows(flip=3))
    assert not o["claims"]["T1"]["conditions"]["seeds"] and o["claims"]["T1"]["verdict"] != "CONFIRMED"
    o = T.analyse(rows(f2=6.5))                          # R - F2 = -0.5 in standard
    assert o["claims"]["T1"]["verdict"] == "NOT CONFIRMED"
    o = T.analyse(rows(collapse=True))
    assert any(s.startswith("std_est") for s in o["stop"])
    assert np.isclose(T.sign_flip(np.arange(1, 11.0)), 2 / 1024)


def test_whole_seed_tiny():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "seed493"
        for m in T.MODELS:
            T.train_one(493, m, d, 64, "cpu", batch=32, eval_every=64, n_val=4, verbose=False)
        T.evaluations(d, "cpu", "smoke", 8)
        assert T.checks(d) == []
        r = T.seed_row(d)
        assert len([k for k in r if k.startswith("F_")]) == 10 and all(np.isfinite(v) for v in r.values())
        assert r["rawB0_std_f2"] > 0 and r["W_std_f2"] >= 0
        assert T.analyse([r] * 8)["status"] == "PRELIMINARY"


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
