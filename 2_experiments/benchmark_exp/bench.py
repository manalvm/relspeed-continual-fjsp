"""Trained agents of the main experiment on published flexible job-shop instances (Brandimarte mk01-mk10). Evaluation only. CPU.

The published file fixes jobs, eligible machines and nominal times. We add what the paper studies, as in our simulator: hidden own machine
speeds, noise, breakdowns, and a hidden slowdown in B. So the instances are not ours, but the slowdown is.

ADAPTATION, FIXED BEFORE THE RUN
  Times:  multiplied by one constant per instance, so that the mean nominal time is 11.9 as in training.
  Types:  the files have no machine types. The 40% of machines (rounded) with the lowest mean of (time / fastest time of the same operation)
          are type "fast", ties by index; the others are "slow". The change follows the type as in the paper:
          standard = fast x3; larger = fast x9, slow x3.
  Length: jobs differ in length. Shorter jobs get leading placeholder operations that are already finished and have no machine.
  Agents: None, Estimate, R, seeds 200-211, after A, after A -> B, after A -> B'. No training on the instances.
  Episodes: 40 per instance and regime (2 draws of the hidden speeds), different draws for every instance.
RULES FIXED BEFORE THE RUN
  Forgetting of a seed = mean over the 10 instances of 100 (cost in A after B / cost in A before B - 1), same episodes.
  Two comparisons None - R (standard, larger): exact sign-flip over 12 seeds, Holm over the two.
  R's advantage carries over if p_Holm < 0.05 and the mean difference is >= 3 points. Reported whatever the outcome.
  Per-instance results, Estimate, cost in B and the Adaptive rule (tuned on our own small factory) are descriptive.
Command line:  python bench.py [--n 40] [--workers 8] [--seeds ...] [--names mk01 ...] [--out bench_raw.json]
"""
import argparse, contextlib, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "overhead_size"))
import size_eval as Z
from size_eval import A, F, RB, X, fast_median, torch

NAMES, TAG, MEAN = [f"mk{i:02d}" for i in range(1, 11)], "bench-final", 11.9
CHANGE = {"standard": (3.0, 1.0), "slower": (9.0, 3.0)}


def parse(text):
    """First line: jobs machines [..]. Then per job: operations, and per operation: k, then k pairs (machine from 0, time)."""
    lines = [x.split() for x in text.strip().splitlines() if x.strip()]
    J, M = int(lines[0][0]), int(lines[0][1])
    jobs = []
    for row in lines[1:J + 1]:
        v, i, job = [int(float(x)) for x in row], 1, []
        for _ in range(v[0]):
            k = v[i]
            op = {v[i + 1 + 2 * a]: float(v[i + 2 + 2 * a]) for a in range(k)}
            assert k >= 1 and len(op) == k and min(op.values()) > 0
            job.append(op)
            i += 1 + 2 * k
        assert i == len(v), "line not fully used"
        jobs.append(job)
    used = {m for job in jobs for op in job for m in op}
    assert len(jobs) == J and used <= set(range(M)), f"machines {sorted(used)} outside 0..{M - 1}"
    return jobs, M


def adapt(jobs, M):
    p = [t for job in jobs for op in job for t in op.values()]
    c = MEAN / (sum(p) / len(p))
    rel = [[op[m] / min(op.values()) for job in jobs for op in job if m in op] for m in range(M)]
    order = sorted(range(M), key=lambda m: (np.mean(rel[m]) if rel[m] else np.inf, m))
    fast = set(order[:round(0.4 * M)])
    return [[{m: t * c for m, t in op.items()} for op in job] for job in jobs], tuple(0 if m in fast else 1 for m in range(M))


class Scenario(X.STANDARD):
    """Same random draws as fjsp.Scenario (speeds, noise, breakdowns), but the jobs come from a file."""
    inst = change = None                                    # set by `world`

    def __init__(self, regime, seed, flagged=False, stream=None):
        assert not flagged and stream is not None and regime in "AB"
        (self.jobs, self.types), self.regime, self.seed, self.stream = self.inst, regime, seed, stream
        z = random.Random(f"noise|{F.ROUND}|{seed}")
        self.noise = [[{m: 1 - F.NOISE * np.log(1 - z.random()) for m in op} for op in job] for job in self.jobs]
        self.regime_mult = [self.change[x] if regime == "B" else 1.0 for x in self.types]
        self.speed = F.speeds(stream, len(self.types))
        self.mult = [a * b for a, b in zip(self.regime_mult, self.speed)]
        self.cal = [F.Calendar(random.Random(f"fail|{F.ROUND}|{regime}|{seed}|{m}"), *F.REGIMES[regime][x][:2]) for m, x in enumerate(self.types)]
        self.flag = [0] * len(self.types)
        self.lb_factor = F.SPEED[0] * min(self.regime_mult)


REAL = F.Env


class Env(REAL):
    """fjsp.Env for jobs of different length: placeholders in front, already finished."""

    def __init__(self, sc):
        K = max(len(j) for j in sc.jobs)
        self.pad = [K - len(j) for j in sc.jobs]
        if any(self.pad):
            sc.jobs = [[{}] * q + j for q, j in zip(self.pad, sc.jobs)]
            sc.noise = [[{}] * q + j for q, j in zip(self.pad, sc.noise)]
        self.sc, self.M, self.J = sc, len(sc.types), len(sc.jobs)
        self.n = [K] * self.J
        self.minp = [[min(o.values(), default=0.0) for o in j] for j in sc.jobs]
        self.rem = [sum(x) for x in self.minp]
        self.t, self.nxt, self.waits, self.wait_guard = 0.0, list(self.pad), 0, 0
        self.on, self.cur = [None] * self.J, [None] * self.M
        self.est, self.fin = [0.0] * self.M, [F.INF] * self.M
        self.ready, self.start = [0.0] * self.J, [0.0] * self.J
        self.down = [c.down(0.0) for c in sc.cal]
        self.next_cal = [c.next_event(0.0) for c in sc.cal]
        self.left = sum(self.n) - sum(self.pad)
        self.events, self.schedule = [], []
        self.lb = self.lb0 = self._bound()
        self.auto_advances = 0
        self._to_decision()
        new = self._bound()
        self.pending, self.lb = (self.lb - new) / self.lb0, new


@contextlib.contextmanager
def world(inst, change):
    old = F.Scenario, F.Env
    F.Scenario, F.Env = type("Scenario", (Scenario,), dict(inst=inst, change=CHANGE[change])), Env
    A._REF.clear()
    try:
        yield
    finally:
        F.Scenario, F.Env = old
        A._REF.clear()


def load_instance(name):
    return adapt(*parse((HERE / "instances" / f"{name}.txt").read_text()))


def task(x):
    torch.set_num_threads(1)
    seed, name, n = x
    inst, out, tag = load_instance(name), {}, f"{TAG}|{name}"
    with fast_median():
        for change, short in (("standard", "std"), ("slower", "slow")):
            with world(inst, change):
                if seed is None:
                    for g in ("A", "B"):
                        if (g, change) != ("A", "slower"):
                            c = []
                            for i in range(n):
                                h = A.stream_reference(g, False, tag, i // F.STREAM)
                                env = F.run(F.episode(g, tag, i), RB.adaptive(Z.RULE, RB.history_ratios(h, len(inst[1]))))
                                c.append(env.t / env.lb0)
                            out[f"rule|{g if g == 'A' else short}"] = float(np.mean(c))
                    continue
                for k in Z.KINDS:
                    if change == "standard":
                        out[f"A_{k}|A"] = float(A.evaluate(Z.load(seed, f"A_{k}"), "A", tag, n, "cpu").mean())
                    net = Z.load(seed, f"B_{short}_{k}")
                    for g in "AB":
                        out[f"B_{short}_{k}|{g}"] = float(A.evaluate(net, g, tag, n, "cpu").mean())
    return dict(seed=seed, name=name, cost=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="*", default=list(range(200, 212)))
    p.add_argument("--names", nargs="*", default=NAMES)
    p.add_argument("--out", default="bench_raw.json")
    a = p.parse_args()
    size = {z: sum(map(len, load_instance(z)[0])) for z in a.names}
    t0, rows = time.time(), []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(task, [(s, z, a.n) for z in sorted(a.names, key=size.get, reverse=True) for s in [None, *a.seeds]]):
            rows.append(r)
            print(r["seed"], r["name"], f"{(time.time() - t0) / 60:.1f} min", flush=True)
            (HERE / a.out).write_text(json.dumps(dict(protocol=__doc__, n=a.n, rows=rows), indent=1))
