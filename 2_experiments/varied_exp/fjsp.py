"""Flexible job-shop simulator with hidden operating regimes (EXPERIMENT_SPEC.md, Section 1).

Times called "nominal" are visible to the agent. Actual times, failure rates and the future are not.

Every machine also has a hidden speed factor, drawn once per stream of STREAM episodes, in every regime.
It is never shown in the graph, so the only way to learn it is to read the history.
"""
import math
import os
import random
from bisect import bisect_right

import numpy as np

INF = math.inf
TYPES = (0, 0, 1, 1, 1)          # 0 = fast machine, 1 = slow machine
JOBS, OPS, NOISE = 5, 8, 0.1
MAX_WAITS = 10
WAIT = None
SPEED = (0.65, 1.54)             # hidden per-machine speed factor, log-uniform, redrawn every stream
STREAM = 20                      # episodes per stream
ROUND = "r2"                     # every random draw depends on it: round r2 shares no episode with earlier trials
MAIN_OPEN = os.environ.get("FJSP_MAIN") == "1"   # the `main` test set is locked until the main runs (Step 6)
SIZES = {                        # larger factories, for evaluation only (agents are trained on the default size)
    "5x8": dict(jobs=5, ops=8, types=(0, 0, 1, 1, 1)),
    "10x8-m10": dict(jobs=10, ops=8, types=(0,) * 4 + (1,) * 6),     # same load as 5x8: one job per machine
    "15x10-m15": dict(jobs=15, ops=10, types=(0,) * 6 + (1,) * 9),   # same load, 150 operations
    "10x8-m7": dict(jobs=10, ops=8, types=(0,) * 3 + (1,) * 4),      # busier: 1.4 jobs per machine
}

# Per machine type (fast, slow): mean time between failures, mean repair time, actual/nominal time
REGIMES = {
    "A": ((1000, 20, 1.0), (1000, 20, 1.0)),
    "B": ((1000, 20, 3.0), (1000, 20, 1.0)),      # 3.0: about twice the largest hidden speed factor
    "C": ((1000, 20, 1.0), (200, 150, 3.0)),       # slow machines 3x slower and unreliable (rare, long repairs)
    "D": ((200, 150, 3.0), (1000, 20, 1.0)),       # fast machines 3x slower and unreliable (mirror of C)
}
AFFECTED = {"A": (), "B": (0,), "C": (1,), "D": (0,)}    # machine types marked in flagged versions


class Calendar:
    """Failures of one machine in wall-clock time. Never depends on the schedule."""

    def __init__(self, rng=None, mtbf=INF, mttr=1.0, fixed=None):
        self.st, self.en, self.rng, self.mtbf, self.mttr = [], [], rng, mtbf, mttr
        self.clock = 0.0
        if fixed is not None:
            self.st, self.en = [a for a, _ in fixed], [b for _, b in fixed]
        elif rng.random() < mttr / (mtbf + mttr):            # stationary start
            self.st.append(0.0)
            self.en.append(self._exp(mttr))
            self.clock = self.en[0]

    def _exp(self, mean):
        return -mean * math.log(1.0 - self.rng.random())

    def _next(self, t):
        """Index of the first failure whose repair ends after t."""
        while self.rng is not None and self.clock <= t:
            s = self.clock + self._exp(self.mtbf)
            self.clock = s + self._exp(self.mttr)
            self.st.append(s)
            self.en.append(self.clock)
        return bisect_right(self.en, t)

    def down(self, t):
        i = self._next(t)
        return i < len(self.st) and self.st[i] <= t

    def next_event(self, t):
        i = self._next(t)
        if i == len(self.st):
            return INF
        return self.st[i] if self.st[i] > t else self.en[i]

    def finish(self, t, work):
        """Completion time of work started at t; a failure pauses it until repaired."""
        while True:
            i = self._next(t)
            if i == len(self.st) or t + work <= self.st[i]:
                return t + work
            work -= max(self.st[i] - t, 0.0)
            t = self.en[i]


def speeds(stream, n):
    """Hidden speed factor of each machine for one stream. The same in every regime. None = all 1."""
    if stream is None:
        return [1.0] * n
    r, lo, hi = random.Random(f"speed|{ROUND}|{stream}"), math.log(SPEED[0]), math.log(SPEED[1])
    return [math.exp(lo + (hi - lo) * r.random()) for _ in range(n)]


class Scenario:
    """One instance plus one draw of everything random. Fully determined by (regime, seed, stream)."""

    def __init__(self, regime, seed, flagged=False, jobs=JOBS, ops=OPS, types=TYPES, stream=None):
        self.regime, self.seed, self.types, self.stream = regime, seed, types, stream
        r = random.Random(f"instance|{ROUND}|{seed}")         # same instance in every regime
        fast = [m for m, x in enumerate(types) if x == 0]
        slow = [m for m, x in enumerate(types) if x == 1]
        pick = lambda xs: xs[int(r.random() * len(xs))]
        self.jobs = []
        for _ in range(jobs):
            job = []
            for _ in range(ops):
                base = 5 + 10 * r.random()
                el = [pick(fast), pick(slow)]
                if r.random() < 0.5:
                    el.append(pick([m for m in range(len(types)) if m not in el]))
                job.append({m: base if types[m] == 0 else base * (1.3 + 0.2 * r.random()) for m in sorted(el)})
            self.jobs.append(job)
        z = random.Random(f"noise|{ROUND}|{seed}")
        self.noise = [[{m: 1 - NOISE * math.log(1 - z.random()) for m in op} for op in job] for job in self.jobs]
        p = REGIMES[regime]
        self.speed = speeds(stream, len(types))
        self.regime_mult = [p[x][2] for x in types]
        self.mult = [a * b for a, b in zip(self.regime_mult, self.speed)]      # actual / nominal, before noise
        self.cal = [Calendar(random.Random(f"fail|{ROUND}|{regime}|{seed}|{m}"), *p[x][:2]) for m, x in enumerate(types)]
        self.flag = [int(flagged and x in AFFECTED[regime]) for x in types]
        # Fastest possible actual/nominal ratio, known in advance (never the stream's actual speeds).
        # Regime factors and noise are >= 1, so this keeps LB a true lower bound.
        self.lb_factor = SPEED[0] if stream is not None else 1.0


def episode(regime, tag, i, flagged=False, **kw):
    """Episode i of a numbered set. Episodes i // STREAM share a stream, hence the machines' hidden speeds."""
    if str(tag).startswith("main") and not MAIN_OPEN:
        raise PermissionError("the `main` test set is reserved for the main runs (set FJSP_MAIN=1 there only)")
    return Scenario(regime, f"{tag}|{i}", flagged, stream=f"{tag}|{i // STREAM}", **kw)


class Env:
    """Event-driven FJSP. Actions: (job, machine) to dispatch that job's next operation, or WAIT."""

    def __init__(self, sc):
        self.sc, self.M, self.J = sc, len(sc.types), len(sc.jobs)
        self.n = [len(j) for j in sc.jobs]
        self.minp = [[min(o.values()) for o in j] for j in sc.jobs]
        self.rem = [sum(x) for x in self.minp]          # shortest nominal time of unstarted operations
        self.t, self.nxt, self.waits, self.wait_guard = 0.0, [0] * self.J, 0, 0
        self.on = [None] * self.J                       # job -> machine it is on
        self.cur = [None] * self.M                      # machine -> (job, op)
        self.est = [0.0] * self.M                       # visible: start + nominal
        self.fin = [INF] * self.M                       # hidden: real finish time
        self.ready = [0.0] * self.J                     # time the job's last operation finished
        self.start = [0.0] * self.J
        self.down = [c.down(0.0) for c in sc.cal]
        self.next_cal = [c.next_event(0.0) for c in sc.cal]
        self.left = sum(self.n)
        self.events, self.schedule = [], []             # (time, machine, kind, ratio)
        self.lb = self.lb0 = self._bound()
        self.auto_advances = 0
        self._to_decision()
        new = self._bound()
        self.pending, self.lb = (self.lb - new) / self.lb0, new

    @property
    def done(self):
        return self.left == 0

    def legal(self):
        return [(j, m) for j in range(self.J) if self.on[j] is None and self.nxt[j] < self.n[j]
                for m in self.sc.jobs[j][self.nxt[j]] if self.cur[m] is None and not self.down[m]]

    def can_wait(self):
        return self.waits < MAX_WAITS and (any(c is not None for c in self.cur) or any(self.down))

    def _bound(self):
        """Lower bound on the final makespan, from visible information only. Every remaining time is scaled by
        the fastest possible ratio (lb_factor), so it holds whatever the hidden speeds are."""
        job, work, f = 0.0, 0.0, self.sc.lb_factor
        for j in range(self.J):
            m = self.on[j]
            if m is not None:
                e = max(self.start[j] + f * (self.est[m] - self.start[j]), self.t)
                work += e - self.t
            elif self.nxt[j] < self.n[j]:
                e = max(self.ready[j], self.t)
            else:
                e = self.ready[j]
            work += f * self.rem[j]
            job = max(job, e + f * self.rem[j])
        return job if self.left == 0 else max(job, self.t + work / self.M)

    def _advance(self):
        t = self.t = min(min(self.fin), min(self.next_cal))
        for m in range(self.M):                         # 1. finished operations
            if self.fin[m] == t:
                j, k = self.cur[m]
                p = self.sc.jobs[j][k][m]
                self.schedule.append((j, k, m, self.start[j], t, p))
                self.events.append((t, m, "finish", self.sc.mult[m] * self.sc.noise[j][k][m]))
                self.cur[m], self.on[j], self.fin[m], self.ready[j] = None, None, INF, t
                self.left -= 1
        for kind, is_down in (("repair", True), ("fail", False)):   # 2. repairs, 3. failures
            for m in range(self.M):
                if self.next_cal[m] == t and self.down[m] == is_down:
                    self.down[m] = not is_down
                    self.events.append((t, m, kind, 0.0))
                    self.next_cal[m] = self.sc.cal[m].next_event(t)

    def _to_decision(self):
        while not self.done and not self.legal():
            self._advance()
            self.auto_advances += 1

    def step(self, action):
        if action is WAIT:
            assert self.can_wait(), "illegal WAIT"
            self.waits += 1
            self.wait_guard += self.waits == MAX_WAITS
            self._advance()
        else:
            j, m = action
            assert (j, m) in self.legal(), f"illegal dispatch {action}"
            k, self.waits = self.nxt[j], 0
            p = self.sc.jobs[j][k][m]
            self.nxt[j] += 1
            self.rem[j] -= self.minp[j][k]
            if self.nxt[j] == self.n[j]:
                self.rem[j] = 0.0
            self.on[j], self.cur[m], self.start[j], self.est[m] = m, (j, k), self.t, self.t + p
            self.fin[m] = self.sc.cal[m].finish(self.t, p * self.sc.mult[m] * self.sc.noise[j][k][m])
            self.events.append((self.t, m, "start", 0.0))
        self._to_decision()
        new = self._bound()
        r, self.pending, self.lb = self.pending + (self.lb - new) / self.lb0, 0.0, new
        return r

    def observe(self):
        """Arrays for the network: operations, machines, operation-machine edges, global, legal pairs."""
        K = self.n[0]
        ops = np.zeros((self.J * K, 8), np.float32)
        edge = np.zeros((self.J * K, self.M, 2), np.float32)
        mach = np.zeros((self.M, 6), np.float32)
        for j in range(self.J):
            for k in range(K):
                i, o = j * K + k, self.sc.jobs[j][k]
                state = 3 if k > self.nxt[j] else 2 if k == self.nxt[j] else \
                    1 if k == self.nxt[j] - 1 and self.on[j] is not None else 0
                ops[i, state] = 1                       # 0 finished, 1 in progress, 2 next, 3 later
                ops[i, 4] = self.minp[j][k] / 10
                ops[i, 5] = (K - k) / K
                ops[i, 6] = self.rem[j] / 100
                ops[i, 7] = (self.t - self.start[j]) / 10 if state == 1 else 0
                for m, p in o.items():
                    edge[i, m] = 1, p / 10
        for m in range(self.M):
            busy = self.cur[m] is not None
            mach[m] = (self.sc.types[m], self.down[m], busy,
                       max(self.est[m] - self.t, 0) / 10 if busy else 0,
                       max(self.t - self.est[m], 0) / 10 if busy else 0, self.sc.flag[m])
        glob = np.array([self.left / (self.J * K), self.waits / MAX_WAITS, (self.lb - self.t) / self.lb0], np.float32)
        mask = np.zeros(self.J * self.M + 1, bool)      # last entry is WAIT
        for j, m in self.legal():
            mask[j * self.M + m] = True
        mask[-1] = self.can_wait()
        nxt = np.array([j * K + min(self.nxt[j], K - 1) for j in range(self.J)], np.int64)
        return ops, mach, edge, glob, mask, nxt


# ---------------------------------------------------------------- scheduling rules

def simple_rule(kind):
    def act(env):
        def key(a):
            j, m = a
            p = env.sc.jobs[j][env.nxt[j]][m]
            return {"FIFO": (env.ready[j], p), "SPT": (p, 0), "MWKR": (-env.rem[j], p)}[kind]
        return min(env.legal(), key=key)
    return act


def weighted_rule(wf, ws, slack, down_est, prio, scale=None):
    """Earliest weighted finish time; may wait for a busy machine that is better by more than `slack`.
    scale: None, "speed" (knows the hidden speeds: an oracle, for reference only), or a list with one
    factor per machine (for example estimated from history)."""
    w = (wf, ws)

    def act(env):
        t, cand, forced = env.t, [], []
        f = env.sc.speed if scale == "speed" else scale
        for j in range(env.J):
            if env.on[j] is not None or env.nxt[j] == env.n[j]:
                continue
            best, now, m_now = INF, INF, -1
            for m, p in env.sc.jobs[j][env.nxt[j]].items():
                idle = env.cur[m] is None
                a = t if idle else max(t, env.est[m])
                if env.down[m]:
                    a += down_est
                s = a + p * w[env.sc.types[m]] * (f[m] if f else 1.0)
                best = min(best, s)
                if idle and not env.down[m] and s < now:
                    now, m_now = s, m
            if m_now >= 0:
                x = (-env.rem[j] if prio == 0 else now, j, m_now)
                forced.append(x)
                if now <= best + slack:
                    cand.append(x)
        if not cand:
            if env.can_wait():
                return WAIT
            cand = forced
        return min(cand)[1:]
    return act


RULES = [(w, 1.0, s, d, p) for w in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.5)
         for s in (0, 5, 15, INF) for d in (0, 15, 30, INF) for p in (0, 1)]


def random_rule(seed):
    r = random.Random(f"policy|{seed}")

    def act(env):
        a = env.legal() + ([WAIT] if env.can_wait() else [])
        return a[int(r.random() * len(a))]
    return act


def run(sc, act):
    env = Env(sc)
    while not env.done:
        env.step(act(env))
    return env


# ---------------------------------------------------------------- jobs for worker processes

def setting(speed=None, b_slowdown=None):
    """Changes the design for a sensitivity analysis; returns the previous values. Used only in worker tasks."""
    old = SPEED, REGIMES["B"]
    globals()["SPEED"] = speed or SPEED
    if b_slowdown:
        REGIMES["B"] = ((1000, 20, b_slowdown), (1000, 20, 1.0))
    return old


def cost_task(a):
    """Normalized makespan (C_max / LB_0) of several rules on episode i of set `tag`.
    A rule is a name ("FIFO", ...), a weighted-rule tuple, or (tuple, "speed") for the oracle.
    An optional fifth item (speed range, B slowdown) runs under another design, for sensitivity analysis."""
    regime, tag, i, rules = a[:4]
    if len(a) > 4 and isinstance(a[4], str):                       # a larger factory (SIZES)
        return _costs(regime, tag, i, rules, **SIZES[a[4]])
    if len(a) > 4:
        old = setting(*a[4])
        try:
            return cost_task(a[:4])
        finally:
            globals()["SPEED"], REGIMES["B"] = old
    return _costs(regime, tag, i, rules)


def _costs(regime, tag, i, rules, **kw):
    out = []
    for r in rules:
        if isinstance(r, str):
            act = simple_rule(r)
        elif len(r) == 2:
            act = weighted_rule(*r[0], scale=r[1])
        else:
            act = weighted_rule(*r)
        env = run(episode(regime, tag, i, **kw), act)
        out.append(env.t / env.lb0)
    return out


def stream_task(a):
    """Adaptive rule reading its own history: 10 unscored episodes in src, then 30 in dst, all in one stream
    (same hidden speeds). It estimates each machine's actual/nominal ratio from its last 100 operations.
    Returns, per scored episode, costs of (adaptive, oracle, fixed): the oracle knows every machine's true
    factor; `fixed` is a weighted-rule tuple that ignores history (for example dst's tuned rule)."""
    src, dst, sid, slack, oracle, fixed = a
    recent, out, M = [], [], len(TYPES)
    for e in range(40):
        g = src if e < 10 else dst
        sc = Scenario(g, f"stream|{sid}|{e}", stream=f"stream|{sid}")
        est = []
        for m in range(M):
            x = [q for k, q in recent[-100 * M:] if k == m][-100:]
            est.append(sum(x) / len(x) if x else 1.0)
        env = run(sc, weighted_rule(1.0, 1.0, slack, 15, 0, scale=est))
        recent += [(m, (f - s) / p) for _, _, m, s, f, p in env.schedule]
        if e >= 10:
            ref = run(Scenario(g, f"stream|{sid}|{e}", stream=f"stream|{sid}"),
                      weighted_rule(1.0, 1.0, *oracle, scale=[x * (1 + NOISE) for x in sc.mult]))
            fx = run(Scenario(g, f"stream|{sid}|{e}", stream=f"stream|{sid}"), weighted_rule(*fixed))
            out.append((env.t / env.lb0, ref.t / ref.lb0, fx.t / fx.lb0))
    return out


def guard_task(a):
    regime, tag, i = a
    env = Env(episode(regime, tag, i))
    n, act = 0, random_rule(f"{tag}|{i}")
    while not env.done:
        env.step(act(env))
        n += 1
    return env.wait_guard, n, env.auto_advances
