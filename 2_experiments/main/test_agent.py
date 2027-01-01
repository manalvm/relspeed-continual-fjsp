"""Checks for the learning code. Run: python test_agent.py"""
import tempfile
from pathlib import Path

import numpy as np
import torch

import agent as A
import fjsp as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def setup(n=6, regime="B", flagged=True):
    torch.manual_seed(0)
    net = A.Agent().to(DEV)
    hist = [A.stream_reference(regime, flagged, "t", k) for k in range(n)]
    sc = [F.Scenario(regime, f"t|{i}", flagged, stream=f"t|{i}") for i in range(n)]
    return net, hist, sc


def test_fast_observation_equals_simulator():
    for g in F.REGIMES:
        env, act = F.Env(F.episode(g, "t", 1, True)), F.random_rule(1)
        v = A.Viewer(env)
        while not env.done:
            ops, mach, edge, glob, mask, nxt = env.observe()
            o2, m2, g2, k2, n2 = v.obs()
            assert np.allclose(ops, o2) and np.allclose(mach, m2) and np.allclose(glob, g2)
            assert (mask == k2).all() and (nxt == n2).all() and np.array_equal(edge, v.edge)
            env.step(act(env))


def test_history_shows_hidden_speeds():
    """Finish events carry log(actual / nominal) = log(regime x speed x noise)."""
    env = F.Env(F.episode("B", "t", 0))
    v = A.Viewer(env)
    act = F.random_rule(0)
    while not env.done:
        env.step(act(env))
    x = v.episode_events()[1:]
    fin = x[x[:, A.SLOTS + 1 + A.KINDS["finish"]] == 1]
    for j, k, m, s, f, p in env.schedule[:5]:
        r = np.log(env.sc.mult[m] * env.sc.noise[j][k][m])
        assert np.isclose(fin[fin[:, m] == 1][:, -2], r, atol=1e-5).any()


def test_learning_sees_what_playing_saw():
    """Recomputed probabilities and values must equal those recorded while playing."""
    net, hist, sc = setup()
    d, envs, views, edge = A.play(net, sc, hist, DEV, False)
    ev = [v.episode_events() for v in views]
    seq = np.zeros((len(sc), A.L + max(map(len, ev)), A.EV), np.float32)
    for i, x in enumerate(ev):
        seq[i, :A.L], seq[i, A.L:A.L + len(x)] = hist[i], x
    t = {k: torch.from_numpy(v).to(DEV) for k, v in d.items()}
    eps = torch.tensor([4, 1, 3], device=DEV)
    rows = (t["ep"][:, None] == eps).any(1).nonzero()[:, 0]
    lo, val = A.forward_batch(net, t, torch.from_numpy(seq).to(DEV), edge, eps, rows, DEV)
    lp = torch.log_softmax(lo, 1).gather(1, t["act"][rows, None])[:, 0]
    assert (lp - t["logp"][rows]).abs().max() < 1e-3 and (val - t["val"][rows]).abs().max() < 1e-3


def test_rewards_and_returns():
    net, hist, sc = setup()
    d, envs, views, edge = A.play(net, sc, hist, DEV, False)
    for i, e in enumerate(envs):
        assert abs(d["rew"][d["ep"] == i].sum() - (1 - e.t / e.lb0)) < 1e-4
    d["val"][:] = 0
    lam, A.LAM = A.LAM, 1.0
    adv = A.advantages(d, len(sc))
    A.LAM = lam
    for i in range(len(sc)):
        x = d["ep"] == i
        assert np.allclose(adv[x], A.SCALE * d["rew"][x][::-1].cumsum()[::-1], atol=1e-3)


def test_greedy_is_repeatable():
    net = setup()[0]
    a, b = (A.evaluate(net, "B", "t", 40, DEV, True) for _ in range(2))
    assert np.array_equal(a, b)


def test_history_reaches_the_policy():
    net, hist, sc = setup(regime="A", flagged=False)
    other = hist[1:] + hist[:1]
    a = A.play(net, sc, hist, DEV, False)[0]["val"][:6]
    b = A.play(net, sc, other, DEV, False)[0]["val"][:6]
    assert not np.allclose(a, b)


def test_evaluation_histories():
    """Given = own stream's reference; swap = another stream's; both on the same scenarios as the rules."""
    assert F.episode("A", "final", 45).stream == "final|2"
    h = A.stream_reference("A", False, "final", 2)
    assert h is A.stream_reference("A", False, "final", 2) and np.abs(h).sum() > 0
    assert not np.array_equal(h, A.stream_reference("A", False, "final", 3))


def test_own_history_protocol():
    """stream_eval and the adaptive rule play exactly the scored scenarios of evaluate()."""
    net = setup()[0]
    x = A.stream_eval(net, "A", False, "A", DEV, streams=2, warm=1, tag="t")
    y = A.adaptive_rule_eval("A", False, "A", streams=2, warm=1, tag="t")
    assert x.shape == y.shape == (2, F.STREAM)
    sc = F.episode("A", "t", F.STREAM + 3)
    r = F.run(sc, F.weighted_rule(1, 1, 15, 15, 0, scale=[1.0] * 5))
    assert r.lb0 == F.Env(F.episode("A", "t", F.STREAM + 3)).lb0


def test_probe_finds_planted_signal():
    """If the history embedding contains the speeds, the probe must find them (R^2 near 1)."""
    net = setup()[0]
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.k = 0
        def forward(self, x):
            n = len(x)
            y = torch.tensor(np.log([F.speeds(f"probe|{self.k + i}", 5) for i in range(n)]), dtype=torch.float32)
            self.k += n
            return None, torch.cat([y, torch.randn(n, 3)], 1)[None]
    net.gru = Fake()
    assert A.probe(net, "A", "cpu", n_fit=60, n_test=30, ridge=1e-3) > 0.95


def test_freezing_freezes_exactly_the_right_part():
    for g, h in ((True, False), (False, True), (True, True)):
        net, hist, sc = setup()
        net.freeze(g, h)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], 1e-3)
        d, envs, views, edge = A.play(net, sc, hist, DEV, False)
        A.update(net, opt, d, views, hist, edge, 0.01, DEV, minibatches=2)
        moved = {k.split(".")[0] for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
        assert ("gnn" in moved) == (not g) and ("gru" in moved) == (not h) and ("speed" in moved) == (not h)
        assert {"pair", "wait", "value"} <= moved


def test_larger_factory_works():
    net, _, _ = setup()
    sc = [F.Scenario("A", i, types=(0, 0, 1, 1, 1, 0, 1)) for i in range(3)]
    d, envs, *_ = A.play(net, sc, [A.EMPTY] * 3, DEV, True)
    assert all(e.done for e in envs)


def test_interrupted_training_continues():
    with tempfile.TemporaryDirectory() as t:
        kw = dict(batch=16, eval_every=16, n_val=4, verbose=False)
        assert A.train("A", 0, 48, Path(t) / "x", stop_after=16, **kw) is None
        r = A.train("A", 0, 48, Path(t) / "x", **kw)
        assert r["episodes"] == 48 and [x["episode"] for x in r["log"]] == [0, 16, 32, 48]


def test_training_streams():
    """Streams last 10-30 episodes and keep their hidden speeds; the reference history matches the stream."""
    import random
    st = A.TRAIN_STREAM
    lengths = [random.Random(f"x{i}").randint(*st) for i in range(200)]
    assert min(lengths) >= 10 and max(lengths) <= 30
    a = F.Scenario("A", "train|0|5", stream="train|0|A|0|1")
    b = F.Scenario("A", "train|0|9", stream="train|0|A|0|1")
    assert a.speed == b.speed and a.jobs != b.jobs


def test_speed_targets_use_no_hidden_information():
    """Targets are averages of what the history itself shows: log ratios of finished operations."""
    net, hist, sc = setup()
    d, envs, views, edge = A.play(net, sc, hist, DEV, False)
    y, w = A.speed_targets(views)
    for i, v in enumerate(views):
        ev = v.episode_events()
        for m in range(5):
            x = ev[(ev[:, m] == 1) & (ev[:, A.SLOTS + 1 + A.KINDS["finish"]] == 1)][:, -2]
            assert (len(x) > 0) == bool(w[i, m]) and (len(x) == 0 or abs(x.mean() - y[i, m]) < 1e-4)


def test_largest_factory_is_evaluated():
    """The agent plays the 15-machine factory; the history encodes every machine in its own slot."""
    net = setup()[0]
    x = A.evaluate(net, "A", "t15", 20, DEV, size="15x10-m15")
    assert x.shape == (20,) and (x >= 1).all()
    h = A.stream_reference("A", False, "t15", 0, "15x10-m15")
    assert h[:, :A.SLOTS].sum(0)[14] > 0 and h[:, :A.SLOTS].sum(0)[15] == 0
    assert A.stream_reference("A", False, "t15", 0) is not h


def test_regime_probe_runs():
    net = setup()[0]
    x = A.regime_probe(net, DEV, n_fit=20, n_test=10)
    assert 0 <= x <= 1


def test_histories_of_another_regime():
    """Regime swap: the episodes are those of the regime played; only the history comes from the other regime,
    with the same stream (same hidden speeds)."""
    net = setup()[0]
    hb = [A.stream_reference("B", False, "t", k) for k in range(2)]
    ha = [A.stream_reference("A", False, "t", k) for k in range(2)]
    x = A.evaluate(net, "A", "t", 40, DEV, histories=hb)
    y = A.evaluate(net, "A", "t", 40, DEV, histories=ha)
    z = A.evaluate(net, "A", "t", 40, DEV)
    assert np.array_equal(y, z) and x.shape == y.shape
    fin = lambda h: h[h[:, A.SLOTS + 1 + A.KINDS["finish"]] == 1]
    a, b = fin(ha[0]), fin(hb[0])
    assert b[b[:, 0] == 1][:, -2].mean() > a[a[:, 0] == 1][:, -2].mean() + 0.8     # fast machine 3x slower in B


def test_joint_training_mixes_regimes():
    """Joint training: streams are in A or B, each stream keeps its regime, and the run can be continued."""
    with tempfile.TemporaryDirectory() as t:
        kw = dict(batch=16, eval_every=16, n_val=4, verbose=False)
        assert A.train(("A", "B"), 0, 32, Path(t) / "j", stop_after=16, **kw) is None
        st = torch.load(Path(t) / "j" / "checkpoint.pt", weights_only=False)["streams"]
        assert set(st["reg"]) == {"A", "B"}
        r = A.train(("A", "B"), 0, 32, Path(t) / "j", **kw)
        assert r["regime"] == "AB" and len(np.loadtxt(Path(t) / "j" / "test_costs.csv")) == 2000


def test_single_regime_training_unchanged():
    """Adding joint training must not change single-regime training (Stage 2 agents stay valid)."""
    import random
    with tempfile.TemporaryDirectory() as t:
        kw = dict(batch=16, eval_every=16, n_val=4, verbose=False)
        A.train("A", 0, 16, Path(t) / "a", stop_after=16, **kw)
        st = torch.load(Path(t) / "a" / "checkpoint.pt", weights_only=False)["streams"]
        rng = random.Random("train|A|0")
        assert st["left"] == [rng.randint(*A.TRAIN_STREAM) - 1 for _ in range(16)] and set(st["reg"]) == {"A"}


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
