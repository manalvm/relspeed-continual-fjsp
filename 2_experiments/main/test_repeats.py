"""Checks for the 30-repeat experiment. Run: python test_repeats.py"""
import tempfile
from pathlib import Path

import numpy as np
import torch

import agent as A
import fjsp as F
import repeats as R

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rows(h, f):
    base = dict(A_mark_forced=1.0, cost_in_B_hidden=3.7, cost_in_B_flagged=3.7)
    return [dict(base, seed=s, **{f"{k}_{v}": float(x[i]) for k in ("forgetting", "late_average", "mark_forced")
                                  for v, x in (("hidden", h), ("flagged", f))}) for i, s in enumerate(R.SEEDS)]


def test_new_seeds_and_new_set():
    assert len(R.SEEDS) == 30 and not set(R.SEEDS) & {0, 1, 2, 3} and R.TAG not in ("final", "val", "tune", "main")


def test_sign_test_threshold():
    assert R.sign_test(21, 30) < 0.05 <= R.sign_test(20, 30)
    assert R.sign_test(9, 30) == R.sign_test(21, 30) and R.sign_test(15, 30) == 1.0


def test_decision_rule():
    r = np.random.default_rng(0)
    h = 15 + r.normal(size=30)
    f = h.copy(); f[:21] -= 5; f[21:] += 5
    x = R.analyse(rows(h, f), R.SEEDS)
    assert x["end_of_training"]["hidden_worse_in"] == "21/30" and x["primary"].startswith("hidden") and x["stage4"]["ready"]
    assert R.analyse(rows(f, h), R.SEEDS)["primary"].startswith("flagged")
    f[20] += 10
    assert R.analyse(rows(h, f), R.SEEDS)["primary"].startswith("not confirmed")
    f = np.where(np.arange(30) % 4 == 0, 47.0, 3.0)                 # the pattern of seeds 0-3: unstable
    assert not R.analyse(rows(h, f), R.SEEDS)["stage4"]["flagged"]["stable_enough"]


def test_no_result_before_all_seeds():
    x = rows(np.ones(30), np.zeros(30))
    try:
        R.analyse(x[:29], R.SEEDS)
    except ValueError:
        return
    raise AssertionError("an incomplete set was analysed")


def test_forced_mark_changes_only_the_mark():
    sc = [F.episode("A", "t", 0) for _ in range(2)]
    sc[1].flag = [int(x == 0) for x in sc[1].types]
    a, b = (F.run(s, F.weighted_rule(*F.RULES[0])) for s in sc)
    assert a.schedule == b.schedule and sc[0].flag == [0] * 5 and sc[1].flag == F.episode("B", "t", 0, True).flag
    va, vb = A.Viewer(F.Env(sc[0])).obs(), A.Viewer(F.Env(sc[1])).obs()
    assert np.allclose(va[0], vb[0]) and (np.abs(va[1] - vb[1]).sum(0) > 0).sum() == 1


def test_whole_seed():
    old, A.train = A.train, lambda *a, **k: old(*a, batch=16, eval_every=16, n_val=4, verbose=False, **k)
    try:
        with tempfile.TemporaryDirectory() as t:
            d = R.train_all(100, t, 32)
            e = R.evaluations(d, n=20)
            r = R.seed_row(d)
            net = A.Agent().to(DEV)
            net.load_state_dict(torch.load(d / "A" / "model.pt", map_location=DEV)["net"])
            assert np.allclose(e["A|in A"][0], A.evaluate(net, "A", R.TAG, 20, DEV))
            assert np.isclose(r["forgetting_hidden"], 100 * (e["AB_hidden|in A"][0].mean() / e["A|in A"][0].mean() - 1))
            assert not np.array_equal(e["AB_hidden|in A"][0], e["AB_flagged|in A"][0])
    finally:
        A.train = old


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
