"""Simulator tests required by EXPERIMENT_SPEC.md. Run: python test_fjsp.py"""
import itertools

import numpy as np

import fjsp as F

EPS = 1e-7


def tiny(jobs, calendars=None, mult=None, types=(0, 1)):
    """Hand-made scenario without noise, so exact answers are known."""
    sc = F.Scenario.__new__(F.Scenario)
    sc.regime, sc.seed, sc.types, sc.jobs = "tiny", 0, types, jobs
    sc.noise = [[{m: 1.0 for m in o} for o in j] for j in jobs]
    sc.mult, sc.flag = mult or [1.0] * len(types), [0] * len(types)
    sc.lb_factor = 1.0
    sc.cal = [F.Calendar(fixed=(calendars or {}).get(m, [])) for m in range(len(types))]
    return sc


def play(sc, actions):
    env, total = F.Env(sc), 0.0
    for a in actions:
        total += env.step(a)
    assert env.done and abs(total - (1 - env.t / env.lb0)) < EPS
    return env


def check_schedule(env):
    """Rebuild the schedule independently of the simulator's own bookkeeping."""
    sc, S = env.sc, env.schedule
    assert sorted((j, k) for j, k, *_ in S) == [(j, k) for j in range(env.J) for k in range(env.n[j])]
    for j, k, m, s, f, p in S:
        assert m in sc.jobs[j][k] and p == sc.jobs[j][k][m]
        assert not sc.cal[m].down(s)
        assert abs(f - sc.cal[m].finish(s, p * sc.mult[m] * sc.noise[j][k][m])) < EPS
        assert f - s >= p * sc.mult[m] - EPS                     # noise >= 1; failures only add time
    pos = {(j, k): (s, f) for j, k, _, s, f, _ in S}
    for (j, k), (s, _) in pos.items():
        assert k == 0 or s >= pos[j, k - 1][1] - EPS
    for m in range(env.M):
        x = sorted((s, f) for _, _, q, s, f, _ in S if q == m)
        assert all(a[1] <= b[0] + EPS for a, b in zip(x, x[1:]))
    assert abs(env.t - max(f for *_, f, _ in S)) < EPS


def test_hand_example():
    """J1: M1(3) then M2(2). J2: M1(1) then M2(4). J1 first gives 9, J2 first gives 7."""
    jobs = [[{0: 3}, {1: 2}], [{0: 1}, {1: 4}]]
    assert play(tiny(jobs), [(0, 0), (1, 0), (0, 1), (1, 1)]).t == 9
    assert play(tiny(jobs), [(1, 0), (0, 0), (1, 1), (0, 1)]).t == 7


def test_interrupted_operation_resumes():
    assert play(tiny([[{0: 10}]], {0: [(4, 9)]}), [(0, 0)]).t == 15
    assert play(tiny([[{0: 10}]], {0: [(4, 9), (12, 13)]}), [(0, 0)]).t == 16


def test_machine_down_at_start():
    env = play(tiny([[{0: 10}]], {0: [(0, 6)]}), [(0, 0)])
    assert env.t == 16 and env.auto_advances == 2       # wait for the repair, then for the finish


def test_slowdown_is_hidden():
    sc = tiny([[{0: 10}], [{1: 30}]], mult=[2.5, 1])
    env = F.Env(sc)
    env.step((0, 0))
    assert env.est[0] == 10 and env.fin[0] == 25
    env.step((1, 1))
    assert env.t == 30


def test_finish_before_simultaneous_failure():
    """An operation ending exactly when its machine fails counts as finished; the failure still happens."""
    jobs = [[{0: 5}, {1: 1}], [{1: 20}]]
    env = F.Env(tiny(jobs, {0: [(5, 8)]}))
    env.step((1, 1))
    env.step((0, 0))
    assert [e[2] for e in env.events if e[0] == 5] == ["finish", "fail"]


def test_repair_enables_dispatch_at_same_time():
    jobs = [[{0: 5}, {1: 1}]]
    env = F.Env(tiny(jobs, {1: [(0, 5)]}))
    env.step((0, 0))
    assert env.t == 5 and env.legal() == [(0, 1)]


def test_wait_rules():
    env = F.Env(tiny([[{0: 5}], [{1: 5}]]))
    assert not env.can_wait()                           # nothing in progress and nothing down
    env.step((0, 0))
    assert env.can_wait()
    env.step(F.WAIT)
    assert env.t == 5 and not env.can_wait()


def test_wait_limit():
    cal = {0: [(2 * i + 1, 2 * i + 2) for i in range(40)]}
    env = F.Env(tiny([[{0: 100}], [{1: 5}]], cal))
    env.step((0, 0))
    for _ in range(F.MAX_WAITS):
        env.step(F.WAIT)
    assert not env.can_wait() and env.legal() == [(1, 1)]
    env.step((1, 1))
    assert env.done


def test_many_dispatches_at_one_time():
    env = F.Env(tiny([[{0: 5}], [{1: 5}]]))
    env.step((0, 0))
    assert env.t == 0 and env.legal() == [(1, 1)]


def test_illegal_actions_are_rejected():
    for a in [(0, 1), F.WAIT]:
        env = F.Env(tiny([[{0: 5}], [{1: 5}]]))
        try:
            env.step(a)
        except AssertionError:
            continue
        raise RuntimeError(f"{a} was accepted")


def test_random_play_all_regimes(n=100):
    """Every constraint, the bound and the reward, under random actions, with and without hidden speeds."""
    for g, s, with_speed in itertools.product(F.REGIMES, range(n), (True, False)):
        sc = F.episode(g, "test", 20 * s) if with_speed else F.Scenario(g, f"test|{s}")
        env, act = F.Env(sc), F.random_rule(s)
        bounds, total = [env.lb0, env.lb], 0.0
        while not env.done:
            total += env.step(act(env))
            bounds.append(env.lb)
        check_schedule(env)
        assert all(b <= env.t + EPS for b in bounds), "bound exceeds the makespan"
        assert all(a <= b + EPS for a, b in zip(bounds, bounds[1:])), "bound decreased"
        assert abs(bounds[-1] - env.t) < EPS
        assert abs(total - (1 - env.t / env.lb0)) < EPS, "rewards do not add up"


def test_rules_are_valid():
    for g, s, r in itertools.product(F.REGIMES, range(3), F.RULES[::13] + ["FIFO", "SPT", "MWKR"]):
        check_schedule(F.run(F.episode(g, "test", 20 * s), F.simple_rule(r) if isinstance(r, str) else F.weighted_rule(*r)))


def test_same_seed_same_result():
    for g in F.REGIMES:
        a, b = (F.run(F.Scenario(g, 7), F.simple_rule("SPT")).schedule for _ in range(2))
        assert a == b


def test_failures_do_not_depend_on_schedule():
    for s in range(20):
        a, b = F.run(F.Scenario("D", s), F.simple_rule("SPT")), F.run(F.Scenario("D", s), F.random_rule(s))
        for x, y in zip(a.sc.cal, b.sc.cal):
            n = min(len(x.st), len(y.st))
            assert n > 0 and x.st[:n] == y.st[:n] and x.en[:n] == y.en[:n]


def test_instance_is_the_same_in_every_regime():
    for s in range(20):
        x = [F.Scenario(g, s) for g in F.REGIMES]
        assert all(y.jobs == x[0].jobs and y.noise == x[0].noise for y in x)


def test_hidden_regime_not_in_observation():
    """With failures removed, hidden B looks exactly like A at the start; the flag is the only extra.
    The hidden machine speeds are not visible either."""
    def start(g, flagged, stream="x"):
        sc = F.Scenario(g, 3, flagged, stream=stream)
        sc.cal = [F.Calendar(fixed=[]) for _ in sc.types]
        return F.Env(sc).observe()
    a, hidden, flagged = start("A", False), start("B", False), start("B", True)
    assert all(np.array_equal(x, y) for x, y in zip(a, hidden))
    assert np.array_equal(flagged[1][:, 5], [1, 1, 0, 0, 0]) and not a[1][:, 5].any()
    assert np.array_equal(start("A", True)[1], a[1])
    assert all(np.array_equal(x, y) for x, y in zip(a, start("A", False, "other stream")))


def test_flag_changes_nothing_else():
    h, f = (F.Env(F.Scenario("B", 5, x)) for x in (False, True))
    act = F.random_rule(1)
    while not h.done:
        x, y = h.observe(), f.observe()
        assert np.array_equal(x[1][:, :5], y[1][:, :5])
        assert all(np.array_equal(x[i], y[i]) for i in (0, 2, 3, 4, 5))
        a = act(h)
        assert h.step(a) == f.step(a)
    assert h.t == f.t and f.done


def test_failure_rates_match_design():
    """Average availability and slowdown agree with the regime's settings."""
    for g, k in [(g, k) for g in F.REGIMES for k in (0, 1)]:
        mtbf, mttr, _ = F.REGIMES[g][k]
        m = F.TYPES.index(k)
        up = n = 0
        for s in range(3000):
            c = F.Scenario(g, f"avail|{s}").cal[m]
            for t in (0.0, 60.0, 120.0):
                up += not c.down(t)
                n += 1
        assert abs(up / n - mtbf / (mtbf + mttr)) < 0.025, (g, up / n)
    x = [v for s in range(300) for j in F.Scenario("A", s).noise for o in j for v in o.values()]
    assert min(x) >= 1 and abs(np.mean(x) - 1 - F.NOISE) < 0.005


def test_speeds_per_stream():
    """Same stream: same speeds, in every regime. New stream: new speeds. Always inside the range."""
    a = F.episode("A", "t", 0)
    assert F.episode("B", "t", 19).speed == a.speed and F.episode("A", "t", 20).speed != a.speed
    assert F.Scenario("A", 1).speed == [1.0] * 5                          # no stream: no hidden speeds
    x = np.array([F.episode("A", "t", 20 * i).speed for i in range(2000)])
    lo, hi = F.SPEED
    assert x.min() >= lo and x.max() <= hi
    assert abs(np.log(x).mean() - np.log(lo * hi) / 2) < 0.01           # log-uniform: centred in log space
    b = F.episode("B", "t", 0)
    assert b.mult == [r * v for r, v in zip(b.regime_mult, b.speed)]


def test_speeds_change_actual_times_and_history():
    """An operation takes nominal x regime x speed x noise; the finish event reports that ratio."""
    sc = F.episode("B", "t", 0)
    sc.cal = [F.Calendar(fixed=[]) for _ in sc.types]
    env = F.Env(sc)
    j, m = env.legal()[0]
    env.step((j, m))
    p, ratio = sc.jobs[j][0][m], sc.regime_mult[m] * sc.speed[m] * sc.noise[j][0][m]
    assert abs(env.fin[m] - p * ratio) < EPS
    while env.cur[m] is not None:
        env.step(F.WAIT if env.can_wait() else env.legal()[0])
    assert any(e[1] == m and e[2] == "finish" and abs(e[3] - ratio) < EPS for e in env.events)


def test_no_stream_gives_old_simulator():
    """Without a stream, results equal the simulator before hidden speeds were added."""
    env = F.run(F.Scenario("B", "test|0"), F.simple_rule("SPT"))
    assert env.sc.mult == env.sc.regime_mult


def test_oracle_rule_uses_hidden_speeds():
    sc = F.episode("A", "t", 0)
    a = F.run(sc, F.weighted_rule(1, 1, F.INF, 0, 1, scale="speed")).schedule
    b = F.run(F.episode("A", "t", 0), F.weighted_rule(1, 1, F.INF, 0, 1, scale=sc.speed)).schedule
    c = F.run(F.episode("A", "t", 0), F.weighted_rule(1, 1, F.INF, 0, 1)).schedule
    assert a == b and a != c


def test_bound_holds_at_fastest_speed():
    """Every machine at the fastest possible speed, no noise, no failures: the bound must still hold,
    and it does not use the stream's actual speeds."""
    for s in range(30):
        sc = F.episode("A", "t", 20 * s)
        sc.speed = [F.SPEED[0]] * 5
        sc.mult = list(sc.speed)
        sc.noise = [[{m: 1.0 for m in o} for o in j] for j in sc.jobs]
        sc.cal = [F.Calendar(fixed=[]) for _ in sc.types]
        env, act = F.Env(sc), F.random_rule(s)
        bounds = [env.lb0]
        while not env.done:
            env.step(act(env))
            bounds.append(env.lb)
        assert all(b <= env.t + EPS for b in bounds)
    a, b = F.Env(F.episode("A", "t", 0)), F.Env(F.episode("A", "t", 20))
    assert a.sc.speed != b.sc.speed and a.lb0 == F.Env(F.Scenario("A", "t|0", stream="other")).lb0


def test_sensitivity_setting_is_restored():
    x = F.cost_task(("B", "t", 0, ["SPT"]))
    y = F.cost_task(("B", "t", 0, ["SPT"], ((0.7, 1.4), 2.5)))
    assert x != y and F.SPEED == (0.65, 1.54) and F.REGIMES["B"][0][2] == 3.0
    assert F.cost_task(("B", "t", 0, ["SPT"])) == x


def test_larger_factories():
    """Every constraint and the bound hold in the larger factories used for evaluation, in every regime."""
    for size, kw in F.SIZES.items():
        for g, s in itertools.product(F.REGIMES, range(5)):
            sc = F.episode(g, "test", 20 * s, **kw)
            assert len(sc.jobs) == kw["jobs"] and len(sc.jobs[0]) == kw["ops"] and len(sc.speed) == len(kw["types"])
            env, act = F.Env(sc), F.random_rule(s)
            bounds = [env.lb0]
            while not env.done:
                env.step(act(env))
                bounds.append(env.lb)
            check_schedule(env)
            assert all(b <= env.t + EPS for b in bounds)
            check_schedule(F.run(F.episode(g, "test", 20 * s, **kw), F.weighted_rule(*F.RULES[s * 17])))
    assert F.cost_task(("A", "t", 0, ["SPT"], "5x8")) == F.cost_task(("A", "t", 0, ["SPT"]))


def test_main_set_is_locked():
    try:
        F.episode("A", "main", 0)
    except PermissionError:
        pass
    else:
        assert F.MAIN_OPEN, "the main test set must not be readable before the main runs"


def test_round_changes_every_draw():
    """Episodes of this round share nothing with earlier trial rounds (instance, noise, failures, speeds)."""
    a = F.episode("D", "final", 3)
    old, F.ROUND = F.ROUND, "r1-check"
    try:
        b = F.episode("D", "final", 3)
    finally:
        F.ROUND = old
    assert a.jobs != b.jobs and a.noise != b.noise and a.speed != b.speed
    assert a.cal[0].next_event(0.0) != b.cal[0].next_event(0.0)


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
