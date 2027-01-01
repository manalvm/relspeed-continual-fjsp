"""Training on factories of many shapes, test on published instances that were never trained on.

WHY  Agents trained on ONE small factory (5 jobs x 8 operations, 5 machines) were tested on Brandimarte mk01-mk10 (26 December 2026).
     R forgot less than None on average, but not reliably (p_Holm = 0.28), and every agent scheduled worse than the Adaptive rule.
     Question here: does R's advantage hold when the agents are trained on varied factories?
     This experiment was designed AFTER seeing that result. The ten mk instances are therefore not the test here.

AGENTS  None, Estimate, R: same network size, PPO and history reader as in the paper. Two technical changes, equal for the three:
     factories in one batch can have different shapes (padding that the agent cannot see), and the pooled machine
     embedding averages over machines that can process at least one operation of the instance.
TRAINING FACTORIES (`Varied`)  A stream (10-30 episodes) has fixed machines: 4-15 of them, 40% (rounded) of type "fast" in random
     positions, hidden own speeds log-uniform in [0.65, 1.54], as in the paper. Every episode has new jobs: 4-20 jobs of up
     to 15 operations, at most 120 operations, 1 to M eligible machines, varied spread of times, mean nominal time 11.9.
     Regimes as in the paper: A; standard change B (fast x3); larger change B' (fast x9, slow x3).
SEQUENCE  A, then B or B' starting from the agent of A, without access to A. New seeds 400-411.
TESTS (40 episodes = 2 draws of the hidden speeds per instance and regime; types and scaling by the adapter of the mk test)
     heldout   20 published instances of three other families: Fattahi mfjs01-10, Kacem k1-k4, Dauzere-Peres & Paulli 01a-06a.
               Their sizes were known when the training range was chosen; no agent or rule was run on them before the rules below were fixed.
     varied    400 new episodes of the training distribution (20 streams).
     mk        Brandimarte mk01-mk10, descriptive only (they motivated this experiment).

RULES FIXED BEFORE ANY TRAINING
  Forgetting of a seed = mean over the 20 held-out instances of 100 (cost in A after B / cost in A before B - 1), same episodes.
  Primary: two comparisons None - R (standard, larger); exact two-sided sign-flip over 12 seeds, Holm over the two.
     SHOWN if p_Holm < 0.05 and the mean difference is >= 3 points. Otherwise NOT SHOWN. No seed or instance is removed.
  If None forgets < 3 points on average for a change, that change is called "little to prevent" next to its verdict.
  Scheduling quality: cost of each agent in A before the change against the Adaptive rule (tuned on `varied` validation
     episodes in A). "Competitive" only if the upper end of the 95% interval over seeds is <= +3%.
  Secondary, descriptive: Estimate - R, cost in B and B', per family and per instance, varied, mk.
  Training settings (learning rate, entropy weight) are chosen on a separate pilot, seed 399, in regime A only, by the cost of None
     and R on validation factories (pilot.py). The pilot never trains on B, measures no forgetting and uses no published instance.
  Forgetting is not computed in the notebooks; it is computed once, when all 12 seeds are finished.
Command line:  python varied.py --seed 400 --model A_rel      python varied.py --seed 400 --evaluate      python varied.py --rule
"""
import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

import agent as A
import fjsp as F

HERE = Path(__file__).resolve().parent
SEEDS, MEAN = list(range(400, 412)), 11.9
KINDS = {"none": (None, 0), "est": ("graph", 5), "rel": ("graph", "relative5")}
CHANGE = {"A": (1.0, 1.0), "std": (3.0, 1.0), "slow": (9.0, 3.0)}            # slowdown of (fast, slow) machines
MODELS = {f"A_{k}": ("A", k, None) for k in KINDS} | {f"B_{c}_{k}": (c, k, f"A_{k}") for c in ("std", "slow") for k in KINDS}
EPISODES = {"A": 102400, "std": 51200, "slow": 51200}
MACHINES, JOBS, OPS, TOTAL = (4, 15), (4, 20), (3, 15), (20, 120)
BATCH, LR, ENT, EVAL_EVERY, N_VAL = 256, 1e-3, 0.02, 5120, 100
HELD = [f"mfjs{i:02d}" for i in range(1, 11)] + [f"k{i}" for i in range(1, 5)] + [f"dpp{i:02d}" for i in range(1, 7)]
MK = [f"mk{i:02d}" for i in range(1, 11)]
N_INST, N_VARIED = 40, 400
RULE = (1.2, 1.0, 0, 30, 0)             # Adaptive rule: best of 320 settings on 200 `varied` validation episodes in A (tune_rule.py)


# ------------------------------------------------------------------ published instances (as in benchmark_exp/bench.py)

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
    assert len(jobs) == J and {m for job in jobs for op in job for m in op} <= set(range(M))
    return jobs, M


def scaled(jobs):
    p = [t for job in jobs for op in job for t in op.values()]
    c = MEAN / (sum(p) / len(p))
    return [[{m: t * c for m, t in op.items()} for op in job] for job in jobs]


def adapt(jobs, M):
    """Mean nominal time 11.9; the 40% of machines with the lowest mean relative time are type "fast"."""
    rel = [[op[m] / min(op.values()) for job in jobs for op in job if m in op] for m in range(M)]
    order = sorted(range(M), key=lambda m: (np.mean(rel[m]) if rel[m] else np.inf, m))
    fast = set(order[:round(0.4 * M)])
    return scaled(jobs), tuple(0 if m in fast else 1 for m in range(M))


_FILES = {}


def published(name):
    if name not in _FILES:
        _FILES[name] = adapt(*parse((HERE / "instances" / f"{name}.txt").read_text()))
    return _FILES[name]


# ------------------------------------------------------------------ varied factories

def machines(stream):
    """The machine types of a stream."""
    r = random.Random(f"varied-machines|{stream}")
    M = r.randint(*MACHINES)
    fast = set(r.sample(range(M), round(0.4 * M)))
    return tuple(0 if m in fast else 1 for m in range(M))


def shape(key):
    """Largest jobs x operations of a batch (episodes in it may be smaller)."""
    r = random.Random(f"varied-shape|{key}")
    while True:
        J, K = r.randint(*JOBS), r.randint(*OPS)
        if TOTAL[0] <= J * K <= TOTAL[1]:
            return J, K


def varied_jobs(seed, types, size):
    r = random.Random(f"varied-jobs|{seed}")
    M, (J, K) = len(types), size
    J, K = r.randint(max(JOBS[0], math.ceil(J / 2)), J), r.randint(max(OPS[0], math.ceil(K / 2)), K)
    equal = r.random() < 0.5
    most = min(M, int(math.exp(r.uniform(math.log(2), math.log(M + 1)))))     # largest number of eligible machines
    slow, s_op, s_m = r.uniform(1.0, 1.5), r.uniform(0.2, 0.8), r.uniform(0.0, 0.5)
    jobs = []
    for j in range(J):
        n = K if equal or j == 0 else r.randint(math.ceil(K / 2), K)
        job = []
        for _ in range(n):
            base = math.exp(r.gauss(0, s_op))
            job.append({m: base * (slow if types[m] else 1.0) * math.exp(r.gauss(0, s_m))
                        for m in sorted(r.sample(range(M), r.randint(1, most)))})
        jobs.append(job)
    return scaled(jobs)


class Scenario:
    """One episode. Hidden draws exactly as in fjsp.Scenario. change: "A", "std" or "slow"."""

    def __init__(self, change, seed, stream, jobs, types):
        self.jobs, self.types, self.seed, self.stream = jobs, types, seed, stream
        g = "A" if change == "A" else "B"
        z = random.Random(f"noise|{F.ROUND}|{seed}")
        self.noise = [[{m: 1 - F.NOISE * math.log(1 - z.random()) for m in op} for op in job] for job in jobs]
        self.regime_mult = [CHANGE[change][x] for x in types]
        self.speed = F.speeds(stream, len(types))
        self.mult = [a * b for a, b in zip(self.regime_mult, self.speed)]
        self.cal = [F.Calendar(random.Random(f"fail|{F.ROUND}|{g}|{seed}|{m}"), *F.REGIMES[g][x][:2]) for m, x in enumerate(types)]
        self.flag = [0] * len(types)
        self.lb_factor = F.SPEED[0] * min(self.regime_mult)


def varied(change, seed, stream, size):
    t = machines(stream)
    return Scenario(change, seed, stream, varied_jobs(seed, t, size), t)


def instance(name):
    jobs, types = published(name)
    return lambda change, seed, stream: Scenario(change, seed, stream, jobs, types)


class Env(F.Env):
    """fjsp.Env for jobs of different length: finished placeholders in front of shorter jobs, and empty jobs, up to J x K."""

    def __init__(self, sc, size=(0, 0)):
        self.K_real, self.total = max(map(len, sc.jobs)), sum(map(len, sc.jobs))
        J, K = max(size[0], len(sc.jobs)), max(size[1], self.K_real)
        self.pad = [K - len(j) for j in sc.jobs] + [K] * (J - len(sc.jobs))
        jobs, noise = sc.jobs + [[]] * (J - len(sc.jobs)), sc.noise + [[]] * (J - len(sc.jobs))
        sc.jobs = [[{}] * q + j for q, j in zip(self.pad, jobs)]
        sc.noise = [[{}] * q + j for q, j in zip(self.pad, noise)]
        self.sc, self.M, self.J, self.n = sc, len(sc.types), J, [K] * J
        self.minp = [[min(o.values(), default=0.0) for o in j] for j in sc.jobs]
        self.rem = [sum(x) for x in self.minp]
        self.t, self.nxt, self.waits, self.wait_guard = 0.0, list(self.pad), 0, 0
        self.on, self.cur = [None] * J, [None] * self.M
        self.est, self.fin = [0.0] * self.M, [F.INF] * self.M
        self.ready, self.start = [0.0] * J, [0.0] * J
        self.down = [c.down(0.0) for c in sc.cal]
        self.next_cal = [c.next_event(0.0) for c in sc.cal]
        self.left, self.events, self.schedule = self.total, [], []
        self.lb = self.lb0 = self._bound()
        self.auto_advances = 0
        self._to_decision()
        new = self._bound()
        self.pending, self.lb = (self.lb - new) / self.lb0, new


# ------------------------------------------------------------------ agent

class _Numpy:
    """numpy for agent.py with a faster median (same numbers)."""

    def __getattr__(self, k):
        return getattr(np, k)

    @staticmethod
    def median(x):
        s = sorted(x.tolist())
        k = len(s) // 2
        return s[k] if len(s) % 2 else (s[k - 1] + s[k]) / 2


A.np = _Numpy()


class Viewer(A.Viewer):
    """agent.Viewer, with the two features that would reveal padding computed from the real jobs."""

    def __init__(self, env, history=None, window=0):
        super().__init__(env, history, window)
        self.ops[:, :, 5] = np.arange(self.K, 0, -1, dtype=np.float32) / env.K_real

    def obs(self):
        o, a, g, mask, nxt = super().obs()
        g[0] = self.env.left / self.env.total
        return o, a, g, mask, nxt


class GNN(A.GNN):
    """agent.GNN; placeholder operations (no machine) send nothing to their neighbours, so padding stays invisible."""

    def forward(self, ops, mach, edge):
        B, N = edge.shape[:2]
        el, p = edge[..., 0], edge[..., 1]
        real = el.amax(2, keepdim=True)
        o, m = self.op(ops) * real, self.ma(mach)
        w = el / el.sum(2, keepdim=True).clamp(min=1)
        v = (el * (1 - ops[..., :1])).transpose(1, 2)
        v = v / v.sum(2, keepdim=True).clamp(min=1)
        pm = (w * p).sum(2, keepdim=True)
        for fo, fm, no, nm in zip(self.fo, self.fm, self.no, self.nm):
            q = o.view(B, self.jobs, -1, A.H)
            z = torch.zeros_like(q[:, :, :1])
            prev = torch.cat([z, q[:, :, :-1]], 2).reshape(B, N, A.H)
            nxt = torch.cat([q[:, :, 1:], z], 2).reshape(B, N, A.H)
            o2 = no(o + fo(torch.cat([o, prev, nxt, w @ m, pm], -1))) * real
            m = nm(m + fm(torch.cat([m, v @ o], -1)))
            o = o2
        return o, m


class Agent(A.Agent):
    """agent.Agent; pooled machine embedding = mean over machines that can process an operation of the instance."""

    def __init__(self, where=None, window=0):
        super().__init__(where, window)
        self.gnn.__class__ = GNN                                               # same layers and initial weights

    def forward(self, ops, mach, edge, glob, mask, nxt, hist):
        B, N, M = edge.shape[:3]
        J = nxt.shape[1]
        self.gnn.jobs = J
        o, m = self.gnn(ops, mach, edge)
        used = edge[..., 0].amax(1, keepdim=True).transpose(1, 2)              # [B, M, 1]
        mean_m = (m * used).sum(1) / used.sum(1).clamp(min=1)
        sp = self.last_speed = self.speed(hist)
        left = (1 - ops[..., :1])
        pool = (o * left).sum(1) / left.sum(1).clamp(min=1)
        c = torch.cat([pool, mean_m, hist, glob], -1)
        x = o.gather(1, nxt[..., None].expand(-1, -1, A.H))
        p = edge[..., 1].gather(1, nxt[..., None].expand(-1, -1, M))
        e = torch.cat([x[:, :, None].expand(-1, -1, M, -1), m[:, None].expand(-1, J, -1, -1),
                       torch.cat([pool, mean_m, hist], -1)[:, None, None].expand(-1, J, M, -1),
                       p[..., None], glob[:, None, None].expand(-1, J, M, -1),
                       self.slot[:M][None, None].expand(B, J, -1, -1), sp[:, None, :M, None].expand(-1, J, -1, -1)], -1)
        logits = torch.cat([self.pair(e).reshape(B, -1), self.wait(c)], 1)
        return logits.masked_fill(~mask, -1e9), self.value(c)[:, 0]


def grow(x, M, axis):
    """Adds empty machines up to M along one axis."""
    if x.shape[axis] == M:
        return x
    w = [(0, 0)] * x.ndim
    w[axis] = (0, M - x.shape[axis])
    return np.pad(x, w)


@torch.no_grad()
def play(net, scenarios, histories, dev, greedy, size=None):
    """agent.play for episodes of different shapes. size: common jobs x operations (default: the largest in the batch)."""
    size = size or (max(len(s.jobs) for s in scenarios), max(len(j) for s in scenarios for j in s.jobs))
    envs = [Env(s, size) for s in scenarios]
    views = [Viewer(e, h, net.window) for e, h in zip(envs, histories)]
    n, M = len(envs), max(e.M for e in envs)
    edge_np = np.stack([grow(v.edge, M, 1) for v in views])
    edge = torch.from_numpy(edge_np).to(dev)
    h = net.gru(torch.from_numpy(np.stack(histories)).to(dev))[1][0]
    count, first = np.zeros(n, np.int64), True
    rec = {k: [] for k in ("ep", "ops", "mach", "glob", "mask", "nxt", "act", "logp", "val", "rew", "ev")}
    live = list(range(n))
    while live:
        new = []
        for i in live:
            x = views[i].new_events()
            new.append(np.concatenate([views[i].enc[0], x]) if first else x)
        first = False
        ln = np.array([len(x) for x in new])
        pad = np.zeros((len(live), max(ln.max(), 1), A.EV), np.float32)
        for k, x in enumerate(new):
            pad[k, :len(x)] = x
        idx = torch.as_tensor(live, device=dev)
        out = net.gru(torch.from_numpy(pad).to(dev), h[idx][None].contiguous())[0]
        lt = torch.as_tensor(ln, device=dev)
        hn = out[torch.arange(len(live), device=dev), (lt - 1).clamp(min=0)]
        h[idx] = torch.where((lt > 0)[:, None], hn, h[idx])
        count[live] += ln
        obs = [[], [], [], [], []]
        for i in live:
            o, a, g, mk, nx = views[i].obs()
            if envs[i].M < M:
                a = grow(a, M, 0)
                mk = np.append(grow(mk[:-1].reshape(envs[i].J, envs[i].M), M, 1).ravel(), mk[-1])
            for k, x in enumerate((o, a, g, mk, nx)):
                obs[k].append(x)
        obs = [np.stack(x) for x in obs]
        ops, mach, glob, mask, nxt = (torch.from_numpy(x).to(dev) for x in obs)
        logits, val = net(ops, mach, edge[idx], glob, mask, nxt, h[idx])
        lp = torch.log_softmax(logits, 1)
        act = logits.argmax(1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        logp = lp.gather(1, act[:, None])[:, 0]
        act, logp, val = act.cpu().numpy(), logp.cpu().numpy(), val.cpu().numpy()
        rew = np.empty(len(live), np.float32)
        for k, i in enumerate(live):
            a = int(act[k])
            rew[k] = envs[i].step(F.WAIT if a == envs[i].J * M else divmod(a, M))
        if not greedy:
            for key, x in zip(("ops", "mach", "glob", "mask", "nxt"), obs):
                rec[key].append(x)
            for key, x in (("ep", np.array(live)), ("act", act), ("logp", logp), ("val", val), ("rew", rew), ("ev", A.L + count[live] - 1)):
                rec[key].append(x.copy())
        live = [i for i in live if not envs[i].done]
    return {k: np.concatenate(v) for k, v in rec.items() if v}, envs, views, edge


def reference_history(make, stream, tag, episodes=10):
    """agent.reference_history. Only the last events are kept, so episodes are played from the last one backwards."""
    parts, n = [], 0
    for e in reversed(range(episodes)):
        env = Env(make(f"{tag}|{e}", stream))
        v, act = Viewer(env), F.weighted_rule(*A.REFERENCE)
        while not env.done:
            env.step(act(env))
        parts.insert(0, v.episode_events())
        n += len(parts[0])
        if n >= A.L:
            break
    return A.extend(A.EMPTY, np.concatenate(parts))


_REF = {}


def test_set(which, change, n):
    """Scenarios and reference histories of a test set: `which` is an instance name or a set of varied factories."""
    if which.startswith("varied"):
        sc = [varied(change, f"{which}|{i}", f"{which}|{i // F.STREAM}", shape(f"{which}|{i // F.STREAM}")) for i in range(n)]
        make = lambda seed, stream: varied(change, seed, stream, shape(seed))
    else:
        one = instance(which)
        sc = [one(change, f"held|{which}|{i}", f"held|{which}|{i // F.STREAM}") for i in range(n)]
        make = lambda seed, stream: one(change, seed, stream)
    hs = []
    for i in range(n):
        k = (which, change, sc[i].stream)
        if k not in _REF:
            _REF[k] = reference_history(make, sc[i].stream, f"ref|{sc[i].stream}")
        hs.append(_REF[k])
    return sc, hs


def evaluate(net, which, change, n, dev, batch=200):
    """Cost of every episode, greedy. Varied episodes are played in order of size, to waste little padding."""
    net.eval()
    sc, hs = test_set(which, change, n)
    order = sorted(range(n), key=lambda i: (sum(map(len, sc[i].jobs)), i))
    out = np.zeros(n)
    for a in range(0, n, batch):
        ids = order[a:a + batch]
        out[ids] = A.costs(play(net, [sc[i] for i in ids], [hs[i] for i in ids], dev, True)[1])
    net.train()
    return out


# ------------------------------------------------------------------ the Adaptive rule (as in rule_baseline.py)

def rule_costs(params, which, change, n, window=100):
    sc, hs = test_set(which, change, n)
    out = []
    for s, h in zip(sc, hs):
        ratios = [[] for _ in s.types]
        for row in h[h[:, A.FINISH] == 1]:
            ratios[int(row[:A.SLOTS].argmax())].append(float(np.exp(row[-2])))
        env, est, seen = Env(s), [1.0] * len(s.types), 0
        act = F.weighted_rule(*params, scale=est)
        while not env.done:
            for _, m, kind, r in env.events[seen:]:
                if kind == "finish":
                    ratios[m].append(r)
            seen = len(env.events)
            for m, x in enumerate(ratios):
                x = x[-window:]
                est[m] = sum(x) / len(x) if x else 1.0
            env.step(act(env))
        out.append(env.t / env.lb0)
    return np.array(out)


def rule_set(x):
    w, c, n = x
    return f"{c}|{w}", rule_costs(RULE, w, c, n).tolist()


def rule_all(workers=4, scale=1.0):
    from multiprocessing import Pool
    with Pool(workers) as p:
        return dict(p.imap_unordered(rule_set, [(w, c, max(2, int(n * scale))) for w, n in tests() for c in CHANGE]))


# ------------------------------------------------------------------ training

def train(change, kind, seed, episodes, out, init=None, dev=None, stop_after=None, batch=BATCH, eval_every=EVAL_EVERY, n_val=N_VAL, lr=LR, ent=ENT):
    """agent.train on varied factories. Saves progress and continues from it if the run was interrupted."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1 if dev == "cuda" else 6)
    torch.manual_seed(seed)
    rng = random.Random(f"train|{change}|{seed}")
    net = Agent(*KINDS[kind]).to(dev)
    if init:
        net.load_state_dict(torch.load(init, map_location=dev)["net"])
    opt = torch.optim.Adam(net.parameters(), lr, eps=1e-5)
    log, ep, minutes, ck = [], 0, 0.0, out / "checkpoint.pt"
    st = dict(sid=0, key=[None] * batch, left=[0] * batch, h=[A.EMPTY] * batch, ref=[A.EMPTY] * batch)
    sets = ("A",) if change == "A" else (change, "A")
    val = lambda: {f"val_{c}": float(evaluate(net, "varied-val", c, n_val, dev).mean()) for c in sets}
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        log, ep, minutes, st = c["log"], c["ep"], c["minutes"], c["streams"]
        rng.seed(f"resume|{change}|{seed}|{ep}")
        torch.manual_seed(seed * 10 ** 6 + ep)
        print(f"continuing from episode {ep}", flush=True)
    else:
        log.append(dict(episode=0, minutes=0.0, **val()))
    t0, start_ep = time.time(), ep
    while ep < episodes:
        frac = 1 - ep / episodes
        for g in opt.param_groups:
            g["lr"] = lr * max(frac, 0.05)
        for i in range(batch):
            if st["left"][i] == 0:
                st["sid"] += 1
                st["key"][i] = f"varied-train|{seed}|{change}|{st['sid']}"
                st["left"][i] = rng.randint(*A.TRAIN_STREAM)
                make = lambda s, stream: varied(change, s, stream, shape(s))
                st["ref"][i] = reference_history(make, st["key"][i], f"ref|{st['key'][i]}")
                st["h"][i] = st["ref"][i]                       # a new factory: the old one's history has other machines
        used = [st["ref"][i] if rng.random() < 0.2 else st["h"][i] for i in range(batch)]
        size = shape(f"train|{seed}|{change}|{ep}")
        sc = [varied(change, f"varied-train|{seed}|{change}|{ep + i}", st["key"][i], size) for i in range(batch)]
        d, envs, views, edge = play(net, sc, used, dev, False)
        stats = A.update(net, opt, d, views, used, edge, ent * frac, dev)
        st["h"] = [A.extend(u, v.episode_events()) for u, v in zip(used, views)]
        st["left"] = [x - 1 for x in st["left"]]
        ep += batch
        if ep % eval_every < batch or ep >= episodes:
            now = minutes + (time.time() - t0) / 60
            log.append(dict(episode=ep, minutes=now, train=float(A.costs(envs).mean()), value_loss=float(stats[1]),
                            entropy=float(stats[2]), kl=float(stats[3]), speed_loss=float(stats[4]), **val()))
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), log=log, ep=ep, minutes=now, streams=st), ck.with_suffix(".tmp"))
            ck.with_suffix(".tmp").replace(ck)
            print(" ".join(f"{k} {v:.4g}" for k, v in log[-1].items()), flush=True)
            if stop_after and ep - start_ep >= stop_after:
                return None
    torch.save(dict(net=net.state_dict()), out / "model.pt")
    res = dict(change=change, kind=kind, seed=seed, episodes=ep, minutes=log[-1]["minutes"], log=log)
    (out / "done.json").write_text(json.dumps(res))
    ck.unlink(missing_ok=True)
    return res


def load(d, model, dev):
    net = Agent(*KINDS[MODELS[model][1]]).to(dev)
    net.load_state_dict(torch.load(d / model / "model.pt", map_location=dev)["net"])
    return net


def tests():
    return [(w, N_INST) for w in HELD + MK] + [("varied-test", N_VARIED)]


def evaluations(d, dev=None, scale=1.0):
    """Costs of every agent on every test set, in A and in its own changed regime. Continues if interrupted."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    cache, done = d / "evaluations.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    for w, n in tests():                                    # by test set, so its reference histories are made once
        _REF.clear()
        fresh = False
        for m, (c, _, start) in MODELS.items():
            for g in ("A", c) if start else ("A",):
                if f"{m}|{g}|{w}" not in done:
                    done[f"{m}|{g}|{w}"] = evaluate(load(d, m, dev), w, g, max(2, int(n * scale)), dev)
                    fresh = True
        if fresh:
            np.savez(d / "evaluations_tmp.npz", **done)
            (d / "evaluations_tmp.npz").replace(cache)
    return done


def checks(d):
    """Shows no forgetting: every training complete and finite, every evaluation present, every cost >= 1."""
    bad = []
    for m in MODELS:
        f = d / m / "done.json"
        if not f.exists():
            bad.append(f"{m}: not finished")
        elif not all(math.isfinite(v) for x in json.loads(f.read_text())["log"] for v in x.values()):
            bad.append(f"{m}: NaN or inf in the training log")
    with np.load(d / "evaluations.npz") as z:
        for w, _ in tests():
            for m, (c, _, start) in MODELS.items():
                for g in ("A", c) if start else ("A",):
                    k = f"{m}|{g}|{w}"
                    if k not in z.files:
                        bad.append(f"{k}: missing")
                    elif not np.all(np.isfinite(z[k])) or z[k].min() < 1 - 1e-6:
                        bad.append(f"{k}: invalid")
    return bad


# ------------------------------------------------------------------ the fixed analysis

def ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(v), 6) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(d):
    s = np.array(list(itertools.product((1, -1), repeat=len(d))), np.int8)
    return float(np.mean(np.abs(s @ d) >= abs(d.sum()) - 1e-9))


def analyse(E, rule):
    """E: seed -> {"model|regime|set": costs}. rule: {"regime|set": mean cost}. Refuses an incomplete set of seeds."""
    if sorted(E) != SEEDS:
        raise ValueError(f"not all seeds are finished: no result is computed ({sorted(E)})")
    mean = lambda key: np.array([E[s][key].mean() for s in SEEDS])
    forget = lambda c, k, w: 100 * (mean(f"B_{c}_{k}|A|{w}") / mean(f"A_{k}|A|{w}") - 1)
    sets = dict(heldout=HELD, fattahi=HELD[:10], kacem=HELD[10:14], dauzere=HELD[14:], varied=["varied-test"], mk=MK)
    out = dict(primary={}, competitive={}, forgetting={}, est_minus_R={}, against_rule_before={}, against_rule_B={}, per_instance={})
    for name, ws in sets.items():
        for k in KINDS:
            gap = np.mean([100 * (mean(f"A_{k}|A|{w}") / rule[f"A|{w}"] - 1) for w in ws], 0)
            out["against_rule_before"][f"{name}_{k}"] = ci(gap)
        for c in ("std", "slow"):
            f = {k: np.mean([forget(c, k, w) for w in ws], 0) for k in KINDS}
            for k in KINDS:
                out["forgetting"][f"{name}_{c}_{k}"] = dict(ci=ci(f[k]), median=float(np.median(f[k])), seeds=f[k].round(3).tolist())
                out["against_rule_B"][f"{name}_{c}_{k}"] = ci(np.mean([100 * (mean(f"B_{c}_{k}|{c}|{w}") / rule[f"{c}|{w}"] - 1) for w in ws], 0))
            out["est_minus_R"][f"{name}_{c}"] = ci(f["est"] - f["rel"])
            if name == "heldout":
                d = f["none"] - f["rel"]
                out["primary"][c] = dict(none_minus_R=ci(d), median=float(np.median(d)), better=f"{int((d > 0).sum())}/{len(d)}",
                                         p=sign_flip(d), little_to_prevent=bool(f["none"].mean() < 3))
    for w in HELD + MK:
        out["per_instance"][w] = {f"{c}_{k}": round(float(forget(c, k, w).mean()), 2) for c in ("std", "slow") for k in KINDS}
    top = 0.0
    for i, t in enumerate(sorted(out["primary"].values(), key=lambda t: t["p"])):
        top = max(top, min(1.0, t["p"] * (2 - i)))
        t["p_holm"], t["verdict"] = top, "SHOWN" if top < .05 and t["none_minus_R"][0] >= 3 else "NOT SHOWN"
    out["competitive"] = {k: bool(out["against_rule_before"][f"heldout_{k}"][2] <= 3) for k in KINDS}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int)
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--rule", action="store_true", help="the Adaptive rule on every test set")
    p.add_argument("--out", default="runs")
    p.add_argument("--scale", type=float, default=1.0, help="smoke test: fraction of the episodes")
    p.add_argument("--dev")
    a = p.parse_args()
    d = Path(a.out) / f"seed{a.seed}"
    small = {} if a.scale == 1 else dict(eval_every=256, n_val=20)
    if a.model:
        c, k, start = MODELS[a.model]
        train(c, k, a.seed, max(256, int(EPISODES[c] * a.scale)), d / a.model, start and d / start / "model.pt", a.dev, **small)
    if a.rule:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "rule.json").write_text(json.dumps(rule_all(scale=a.scale)))
        print("rule finished", flush=True)
    if a.evaluate:
        evaluations(d, a.dev, a.scale)
        bad = checks(d)
        (d / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (d / "finished.json").write_text(json.dumps(dict(seed=a.seed, scale=a.scale)))
        print("checks:", "all passed" if not bad else bad, flush=True)
