"""GNN + history reader + PPO for the FJSP simulator (EXPERIMENT_SPEC.md, Sections 1.4, 1.5 and 2).

Machines have hidden speeds that stay fixed for a stream of episodes. Training plays streams of random length
(10-30 episodes); evaluation uses streams of exactly F.STREAM episodes, so evaluation episode i belongs to stream
i // F.STREAM, the same scenarios as the rules in Stage 1.

Command line:  python agent.py --seed 0 --regime A --episodes 51200 --out runs/A_seed0
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import fjsp as F

H = 64                 # embedding size
L = 500                # history length in events
SLOTS = 16             # machine slots (the largest evaluation factory has 15 machines)
KINDS = {"start": 0, "finish": 1, "repair": 2, "fail": 3}
EV = SLOTS + 1 + 5 + 2  # event features
REFERENCE = (1.0, 1.0, F.INF, 0, 1)     # earliest nominal finish, never waits: makes reference histories
TRAIN_STREAM = (10, 30)                 # training streams have a random length in this range
GAMMA, LAM, CLIP, EPOCHS, SCALE = 1.0, 0.95, 0.2, 4, 10.0
AUX = 1.0               # weight of the auxiliary loss: the history reader predicts each machine's speed


# ------------------------------------------------------------------ observations

def _templates(K):
    out = np.zeros((K + 1, 2, K, 4), np.float32)
    for n in range(K + 1):
        for busy in (0, 1):
            for k in range(K):
                s = 3 if k > n else 2 if k == n else 1 if busy and k == n - 1 else 0
                out[n, busy, k, s] = 1
    return out


TEMPLATE = {}


FINISH = SLOTS + 1 + KINDS["finish"]    # column of an encoded event that marks a finished operation


class Viewer:
    """Same numbers as Env.observe(), but fast: everything that never changes is computed once."""

    def __init__(self, env, history=None, window=0):
        """window > 0: two more numbers per machine, computed from `history` and this episode's events:
        the mean log(actual / nominal) of its last `window` finished operations (0 if none is known), and how
        out of date that is: log1p(operations finished elsewhere since its last one) / 5.
        window = "split" or "joined": the true values instead (Stage 6, equal information in two forms).
          split:  the machine's own log speed, and the 0/1 mark on machines slowed by the regime;
          joined: one number, log(own speed * slowdown); the mark stays 0.
        window = "relative5" (Stage 7): the estimate of the last 5 operations minus its median over all machines."""
        self.relative = isinstance(window, str) and window.startswith("relative")
        if self.relative:
            window = int(window[8:])
        truth, window = (window, 0) if isinstance(window, str) else (None, window)
        self.env, J, M, K = env, env.J, env.M, env.n[0]
        self.window, self.ratios, self.when, self.count = window, [[] for _ in range(M)], [0] * M, 0
        if window and history is not None:
            for row in history[history[:, FINISH] == 1]:
                self._finished(int(row[:SLOTS].argmax()), float(row[-2]))
        self.K = K
        TEMPLATE.setdefault(K, _templates(K))
        full = env.observe()
        self.edge = full[1 + 1]
        self.ops = np.zeros((J, K, 8), np.float32)
        self.ops[:, :, 4:6] = full[0].reshape(J, K, 8)[:, :, 4:6]
        self.mach = full[1].copy()
        if window or truth:
            self.mach = np.concatenate([self.mach, np.zeros((M, 2), np.float32)], 1)
        if truth:
            assert truth in ("split", "joined") and not any(env.sc.flag)
            self.mach[:, 6] = np.log(env.sc.speed if truth == "split" else env.sc.mult)
            if truth == "split":
                self.mach[:, 5] = [x > 1 for x in env.sc.regime_mult]
        self.seen, self.last = 0, [0.0] * M
        self.enc = [np.zeros((1, EV), np.float32)]
        self.enc[0][0, SLOTS + 1 + 4] = 1                # episode-boundary token

    def _finished(self, m, log_ratio):
        self.count += 1
        self.when[m] = self.count
        self.ratios[m] = (self.ratios[m] + [log_ratio])[-self.window:]

    def obs(self):
        e, K = self.env, self.K
        T, o = TEMPLATE[K], self.ops
        o[:, :, 7] = 0
        nxt = np.empty(e.J, np.int64)
        for j in range(e.J):
            n, busy = e.nxt[j], e.on[j] is not None
            o[j, :, :4] = T[n, int(busy)]
            o[j, :, 6] = e.rem[j] / 100
            if busy:
                o[j, n - 1, 7] = (e.t - e.start[j]) / 10
            nxt[j] = j * K + min(n, K - 1)
        a = self.mach
        for m in range(e.M):
            busy = e.cur[m] is not None
            d = (e.est[m] - e.t) / 10 if busy else 0.0
            a[m, 1], a[m, 2], a[m, 3], a[m, 4] = e.down[m], busy, max(d, 0.0), max(-d, 0.0)
        if self.window:
            for m, r in enumerate(self.ratios):
                a[m, 6], a[m, 7] = sum(r) / len(r) if r else 0.0, math.log1p(self.count - self.when[m]) / 5
            if self.relative:
                a[:, 6] -= np.median(a[:, 6])
        g = np.array([e.left / (e.J * K), e.waits / F.MAX_WAITS, (e.lb - e.t) / e.lb0], np.float32)
        mask = np.zeros(e.J * e.M + 1, bool)
        for j, m in e.legal():
            mask[j * e.M + m] = True
        mask[-1] = e.can_wait()
        return o.reshape(-1, 8).copy(), a.copy(), g, mask, nxt

    def new_events(self):
        """Encodes events since the last call (the first call includes the boundary token)."""
        ev = self.env.events[self.seen:]
        self.seen += len(ev)
        x = np.zeros((len(ev), EV), np.float32)
        for i, (t, m, kind, ratio) in enumerate(ev):
            x[i, m] = 1
            x[i, SLOTS] = self.env.sc.types[m]
            x[i, SLOTS + 1 + KINDS[kind]] = 1
            x[i, -2] = math.log(ratio) if ratio > 0 else 0.0           # log actual/nominal, finish events only
            x[i, -1] = math.log1p(t - self.last[m]) / 5
            self.last[m] = t
            if self.window and kind == "finish":
                self._finished(m, float(x[i, -2]))
        self.enc.append(x)
        return x

    def episode_events(self):
        self.new_events()
        return np.concatenate(self.enc)


def extend(history, events):
    """Last L events."""
    x = np.concatenate([history, events])[-L:]
    return x if len(x) == L else np.concatenate([np.zeros((L - len(x), EV), np.float32), x])


EMPTY = np.zeros((L, EV), np.float32)


def reference_history(regime, flagged, stream, tag, episodes=10, size=None):
    """History made by the fixed reference rule: `episodes` episodes in `regime`, in the given stream
    (so with that stream's hidden speeds). This is what "regime given" means. size: a key of F.SIZES."""
    h = EMPTY
    kw = F.SIZES[size] if size else {}
    for e in range(episodes):
        env = F.Env(F.Scenario(regime, f"{tag}|{e}", flagged, stream=stream, **kw))
        v, act = Viewer(env), F.weighted_rule(*REFERENCE)
        while not env.done:
            env.step(act(env))
        h = extend(h, v.episode_events())
    return h


_REF = {}


def stream_reference(regime, flagged, tag, k, size=None):
    """Reference history for evaluation stream k of set `tag` (cached)."""
    key = (regime, bool(flagged), tag, k, size)
    if key not in _REF:
        _REF[key] = reference_history(regime, flagged, f"{tag}|{k}", f"ref|{tag}|{k}", size=size)
    return _REF[key]


# ------------------------------------------------------------------ network

def mlp(i, o=H):
    return nn.Sequential(nn.Linear(i, H), nn.ReLU(), nn.Linear(H, o))


class GNN(nn.Module):
    """Reads the factory graph: operations, machines, and which machine can run which operation."""

    def __init__(self, layers=3, machine_features=6):
        super().__init__()
        self.op, self.ma = nn.Linear(8, H), nn.Linear(machine_features, H)
        self.fo = nn.ModuleList(mlp(4 * H + 1) for _ in range(layers))
        self.fm = nn.ModuleList(mlp(2 * H) for _ in range(layers))
        self.no = nn.ModuleList(nn.LayerNorm(H) for _ in range(layers))
        self.nm = nn.ModuleList(nn.LayerNorm(H) for _ in range(layers))

    def forward(self, ops, mach, edge):
        B, N, M = edge.shape[:3]
        J = self.jobs
        o, m = self.op(ops), self.ma(mach)
        el, p = edge[..., 0], edge[..., 1]
        w = el / el.sum(2, keepdim=True).clamp(min=1)
        live = el * (1 - ops[..., :1])                              # machines look at unfinished work only
        v = live.transpose(1, 2)
        v = v / v.sum(2, keepdim=True).clamp(min=1)
        pm = (w * p).sum(2, keepdim=True)
        for fo, fm, no, nm in zip(self.fo, self.fm, self.no, self.nm):
            q = o.view(B, J, -1, H)
            z = torch.zeros_like(q[:, :, :1])
            prev = torch.cat([z, q[:, :, :-1]], 2).reshape(B, N, H)
            nxt = torch.cat([q[:, :, 1:], z], 2).reshape(B, N, H)
            o2 = no(o + fo(torch.cat([o, prev, nxt, w @ m, pm], -1)))
            m = nm(m + fm(torch.cat([m, v @ o], -1)))
            o = o2
        return o, m


class Agent(nn.Module):
    def __init__(self, where=None, window=0):
        """where: who receives the speed estimate of Viewer: None, "graph" (a feature of the machine's node) or
        "head" (the heads only; the graph reader never sees it)."""
        super().__init__()
        assert (where is None) == (window == 0) and where in (None, "graph", "head")
        self.where, self.window = where, window
        x = 2 if where == "head" else 0
        self.gnn = GNN(machine_features=8 if where == "graph" else 6)
        self.gru = nn.GRU(EV, H, batch_first=True)                  # history reader
        self.pair = mlp(5 * H + 5 + SLOTS + x, 1)                       # policy head: one score per (job, machine)
        self.speed = nn.Linear(H, SLOTS)                            # history reader's output: log actual/nominal per machine
        self.wait = mlp(3 * H + 3 + x, 1)
        self.value = mlp(3 * H + 3 + x, 1)
        for head, gain in ((self.pair, 0.01), (self.wait, 0.01), (self.value, 1.0)):
            nn.init.orthogonal_(head[-1].weight, gain)
            nn.init.zeros_(head[-1].bias)
        nn.init.constant_(self.wait[-1].bias, -2.0)                 # start by waiting rarely
        self.register_buffer("slot", torch.eye(SLOTS))              # machine identity, as in the event encoding

    def forward(self, ops, mach, edge, glob, mask, nxt, hist):
        B, N, M = edge.shape[:3]
        J = nxt.shape[1]
        self.gnn.jobs = J
        if self.where == "head":
            mach, est = mach[..., :6], mach[..., 6:]
        o, m = self.gnn(ops, mach, edge)
        sp = self.last_speed = self.speed(hist)
        left = (1 - ops[..., :1])
        pool = (o * left).sum(1) / left.sum(1).clamp(min=1)
        c = torch.cat([pool, m.mean(1), hist, glob] + ([est.mean(1)] if self.where == "head" else []), -1)
        x = o.gather(1, nxt[..., None].expand(-1, -1, H))
        p = edge[..., 1].gather(1, nxt[..., None].expand(-1, -1, M))
        e = torch.cat([x[:, :, None].expand(-1, -1, M, -1), m[:, None].expand(-1, J, -1, -1),
                       torch.cat([pool, m.mean(1), hist], -1)[:, None, None].expand(-1, J, M, -1),
                       p[..., None], glob[:, None, None].expand(-1, J, M, -1),
                       self.slot[:M][None, None].expand(B, J, -1, -1),               # which machine
                       sp[:, None, :M, None].expand(-1, J, -1, -1)]                  # its speed, read from history
                      + ([est[:, None].expand(-1, J, -1, -1)] if self.where == "head" else []), -1)
        logits = torch.cat([self.pair(e).reshape(B, -1), self.wait(c)], 1)
        return logits.masked_fill(~mask, -1e9), self.value(c)[:, 0]

    def freeze(self, gnn=False, history=False):
        for part, off in ((self.gnn, gnn), (self.gru, history), (self.speed, history)):
            for q in part.parameters():
                q.requires_grad_(not off)


# ------------------------------------------------------------------ playing

@torch.no_grad()
def play(net, scenarios, histories, dev, greedy, blind=False, record=None):
    """Plays one episode per scenario, all at once. Returns recorded data and the finished environments.
    blind=True: the history reader never sees an event (diagnostic only).
    record: a list; if given, the written speed column (machine feature 6) of every decision is appended to it."""
    envs = [F.Env(s) for s in scenarios]
    views = [Viewer(e, h, net.window) for e, h in zip(envs, histories)]
    n = len(envs)
    edge = torch.from_numpy(np.stack([v.edge for v in views])).to(dev)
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
        ln = np.array([0 if blind else len(x) for x in new])
        pad = np.zeros((len(live), max(ln.max(), 1), EV), np.float32)
        for k, x in enumerate(new):
            if not blind:
                pad[k, :len(x)] = x
        idx = torch.as_tensor(live, device=dev)
        out = net.gru(torch.from_numpy(pad).to(dev), h[idx][None].contiguous())[0]
        lt = torch.as_tensor(ln, device=dev)
        hn = out[torch.arange(len(live), device=dev), (lt - 1).clamp(min=0)]
        h[idx] = torch.where((lt > 0)[:, None], hn, h[idx])
        count[live] += ln
        obs = [np.stack(x) for x in zip(*(views[i].obs() for i in live))]
        if record is not None:
            record.append(obs[1][:, :, 6].copy())
        ops, mach, glob, mask, nxt = (torch.from_numpy(x).to(dev) for x in obs)
        logits, val = net(ops, mach, edge[idx], glob, mask, nxt, h[idx])
        lp = torch.log_softmax(logits, 1)
        act = logits.argmax(1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        logp = lp.gather(1, act[:, None])[:, 0]
        act, logp, val = act.cpu().numpy(), logp.cpu().numpy(), val.cpu().numpy()
        rew = np.empty(len(live), np.float32)
        for k, i in enumerate(live):
            a, M = int(act[k]), envs[i].M
            rew[k] = envs[i].step(F.WAIT if a == envs[i].J * M else divmod(a, M))
        if not greedy:
            for key, x in zip(("ops", "mach", "glob", "mask", "nxt"), obs):
                rec[key].append(x)
            for key, x in (("ep", np.array(live)), ("act", act), ("logp", logp), ("val", val), ("rew", rew),
                           ("ev", L + count[live] - 1)):
                rec[key].append(x.copy())
        live = [i for i in live if not envs[i].done]
    data = {k: np.concatenate(v) for k, v in rec.items() if v}
    return data, envs, views, edge


def costs(envs):
    return np.array([e.t / e.lb0 for e in envs])


def evaluate(net, regime, tag, n, dev, flagged=False, mode="given", histories=None, size=None):
    """Cost of every episode 0..n-1 of set `tag`, greedy actions. Each episode starts from a stored history:
    mode "given": the reference history of its own stream (true hidden speeds and regime);
    mode "swap":  the reference history of another stream (wrong speeds, same regime);
    mode "empty": no history before the episode;
    mode "blind": no history at all, not even the episode's own events (is the history reader used?).
    `histories` (one per stream) overrides the reference histories. size: a larger factory (F.SIZES)."""
    net.eval()
    S = F.STREAM
    kw = F.SIZES[size] if size else {}
    out = []
    for a in range(0, n, 250):
        ids = list(range(a, min(n, a + 250)))
        sc = [F.episode(regime, tag, i, flagged, **kw) for i in ids]
        if histories is not None:
            hs = [histories[i // S] for i in ids]
        elif mode in ("empty", "blind"):
            hs = [EMPTY] * len(ids)
        else:
            k = (lambda i: i // S) if mode == "given" else (lambda i: (i // S + 1) % max(1, -(-n // S)))
            hs = [stream_reference(regime, flagged, tag, k(i), size) for i in ids]
        out.append(costs(play(net, sc, hs, dev, True, blind=mode == "blind")[1]))
    net.train()
    return np.concatenate(out)


def stream_eval(net, regime, flagged, before, dev, streams=50, warm=10, tag="final"):
    """Own history (Section 2.2). Each stream starts from an empty history, plays `warm` unscored episodes in
    regime `before`, then F.STREAM scored episodes in `regime`, always carrying its own history. The hidden
    speeds are those of the stream throughout. Scored episode e of stream s is evaluation episode
    s * F.STREAM + e of set `tag`. Returns costs [streams, F.STREAM]."""
    net.eval()
    S = F.STREAM
    hist, out = [EMPTY] * streams, np.zeros((streams, S))
    for e in range(warm + S):
        if e < warm:
            sc = [F.Scenario(before, f"warm|{tag}|{s}|{e}", flagged, stream=f"{tag}|{s}") for s in range(streams)]
        else:
            sc = [F.episode(regime, tag, s * S + e - warm, flagged) for s in range(streams)]
        _, envs, views, _ = play(net, sc, hist, dev, True)
        hist = [extend(h, v.episode_events()) for h, v in zip(hist, views)]
        if e >= warm:
            out[:, e - warm] = costs(envs)
    net.train()
    return out


def adaptive_rule_stream(s, regime="A", flagged=False, before="A", warm=10, tag="final", slack=15):
    """The history-reading rule of Stage 1 on stream s, under exactly the protocol of stream_eval (paired
    baseline). It estimates each machine's actual/nominal ratio from its last 100 operations."""
    S, M = F.STREAM, len(F.TYPES)
    out, recent = np.zeros(S), []
    for e in range(warm + S):
        if e < warm:
            sc = F.Scenario(before, f"warm|{tag}|{s}|{e}", flagged, stream=f"{tag}|{s}")
        else:
            sc = F.episode(regime, tag, s * S + e - warm, flagged)
        est = []
        for m in range(M):
            x = [q for k, q in recent if k == m][-100:]
            est.append(sum(x) / len(x) if x else 1.0)
        env = F.run(sc, F.weighted_rule(1.0, 1.0, slack, 15, 0, scale=est))
        recent += [(m, (f - st) / p) for _, _, m, st, f, p in env.schedule]
        if e >= warm:
            out[e - warm] = env.t / env.lb0
    return out


def adaptive_rule_eval(regime, flagged, before, streams=50, warm=10, tag="final", slack=15):
    return np.stack([adaptive_rule_stream(s, regime, flagged, before, warm, tag, slack) for s in range(streams)])


@torch.no_grad()
def probe(net, regime, dev, flagged=False, n_fit=300, n_test=100, ridge=1.0):
    """Linear probe: can the hidden speeds be read from the history embedding? Embeddings of reference histories
    of n_fit + n_test streams; ridge regression to each machine's log speed. Returns R^2 on the test streams."""
    net.eval()
    hs, ys = [], []
    for k in range(n_fit + n_test):
        hs.append(reference_history(regime, flagged, f"probe|{k}", f"ref|probe|{k}"))
        ys.append(np.log(F.speeds(f"probe|{k}", len(F.TYPES))))
    z = torch.cat([net.gru(torch.from_numpy(np.stack(hs[i:i + 100])).to(dev))[1][0] for i in range(0, len(hs), 100)])
    z = np.c_[z.cpu().numpy(), np.ones(len(hs))]
    y = np.array(ys)
    a, b = slice(0, n_fit), slice(n_fit, None)
    w = np.linalg.solve(z[a].T @ z[a] + ridge * np.eye(z.shape[1]), z[a].T @ y[a])
    err = ((z[b] @ w - y[b]) ** 2).sum(0)
    net.train()
    return float(np.mean(1 - err / ((y[b] - y[a].mean(0)) ** 2).sum(0)))



@torch.no_grad()
def regime_probe(net, dev, flagged=False, n_fit=200, n_test=100, ridge=1.0):
    """Linear probe: can the regime (A or B) be read from the history embedding? Reference histories of A and B on
    the same streams (same hidden speeds); ridge regression to the label; accuracy on held-out streams."""
    net.eval()
    hs, ys = [], []
    for k in range(n_fit + n_test):
        for g, y in (("A", 0.0), ("B", 1.0)):
            hs.append(reference_history(g, flagged and g == "B", f"rprobe|{k}", f"ref|rprobe|{g}|{k}"))
            ys.append(y)
    z = torch.cat([net.gru(torch.from_numpy(np.stack(hs[i:i + 100])).to(dev))[1][0] for i in range(0, len(hs), 100)])
    z = np.c_[z.cpu().numpy(), np.ones(len(hs))]
    y = np.array(ys)
    a, b = slice(0, 2 * n_fit), slice(2 * n_fit, None)
    w = np.linalg.solve(z[a].T @ z[a] + ridge * np.eye(z.shape[1]), z[a].T @ y[a])
    net.train()
    return float(((z[b] @ w > 0.5) == (y[b] > 0.5)).mean())

# ------------------------------------------------------------------ learning

def advantages(d, n):
    adv = np.zeros(len(d["rew"]), np.float32)
    order = np.argsort(d["ep"], kind="stable")                      # keeps time order within an episode
    starts = np.searchsorted(d["ep"][order], np.arange(n + 1))
    for e in range(n):
        ix, g, nv = order[starts[e]:starts[e + 1]], 0.0, 0.0
        for i in ix[::-1]:
            delta = SCALE * d["rew"][i] + GAMMA * nv - d["val"][i]
            g = delta + GAMMA * LAM * g
            adv[i], nv = g, d["val"][i]
    return adv


def forward_batch(net, t, seq, edge, eps, rows, dev):
    """Recomputes policy and value for the decisions `rows`, all belonging to episodes `eps`."""
    local = torch.full((len(edge),), -1, device=dev)
    local[eps] = torch.arange(len(eps), device=dev)
    out = net.gru(seq[eps])[0]
    ep = t["ep"][rows]
    hist = out[local[ep], t["ev"][rows]]
    return net(t["ops"][rows], t["mach"][rows], edge[ep], t["glob"][rows], t["mask"][rows], t["nxt"][rows], hist)


def speed_targets(views):
    """Self-supervised targets, observable after each episode: mean log(actual / nominal) of each machine's finished
    operations in that episode (no hidden information is used). Returns targets and a mask [episodes, SLOTS]."""
    y, w = np.zeros((len(views), SLOTS), np.float32), np.zeros((len(views), SLOTS), np.float32)
    for i, v in enumerate(views):
        for m in range(v.env.M):
            r = [math.log(q) for _, mm, kind, q in v.env.events if mm == m and kind == "finish"]
            if r:
                y[i, m], w[i, m] = sum(r) / len(r), 1.0
    return y, w


def update(net, opt, d, views, histories, edge, ent, dev, minibatches=16, target_kl=0.03):
    n = len(views)
    y, w = (torch.from_numpy(x).to(dev) for x in speed_targets(views))
    ev = [v.episode_events() for v in views]
    width = L + max(len(x) for x in ev)
    seq = np.zeros((n, width, EV), np.float32)
    for i, x in enumerate(ev):
        seq[i, :L], seq[i, L:L + len(x)] = histories[i], x
    seq = torch.from_numpy(seq).to(dev)
    adv = advantages(d, n)
    t = {k: torch.from_numpy(v).to(dev) for k, v in d.items()}
    adv = torch.from_numpy(adv).to(dev)
    ret = adv + t["val"]
    stats, stop = [], False
    for _ in range(EPOCHS):
        for eps in torch.randperm(n, device=dev).chunk(minibatches):
            pick = torch.zeros(n, dtype=torch.bool, device=dev)
            pick[eps] = True
            rows = pick[t["ep"]].nonzero()[:, 0]
            logits, val = forward_batch(net, t, seq, edge, eps, rows, dev)
            lp = torch.log_softmax(logits, 1)
            logp = lp.gather(1, t["act"][rows, None])[:, 0]
            ratio = (logp - t["logp"][rows]).exp()
            a = adv[rows]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
            vf = (val - ret[rows]).pow(2).mean()
            entropy = -(lp.exp() * lp.clamp(min=-50)).sum(1).mean()
            ep = t["ep"][rows]
            aux = (((net.last_speed - y[ep]) ** 2) * w[ep]).sum() / w[ep].sum().clamp(min=1)
            opt.zero_grad()
            (pg + 0.5 * vf - ent * entropy + AUX * aux).backward()
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 0.5)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1) - ratio.log()).mean().item()
            stats.append((pg.item(), vf.item(), entropy.item(), kl, aux.item()))
            if kl > target_kl:
                stop = True
                break
        if stop:
            break
    return np.mean(stats, 0)


def train(regime, seed, episodes, out, flagged=False, init=None, freeze_gnn=False, freeze_history=False,
          batch=256, lr=1e-3, eval_every=2560, n_val=200, dev=None, verbose=True, stop_after=None, watch=None,
          where=None, window=0):
    """One stage. Saves progress regularly and continues from it if the run was interrupted.
    watch = (regime, flagged): also records the validation cost in another regime (to see forgetting as it happens)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1 if dev == "cuda" else 6)
    torch.manual_seed(seed)
    np.random.seed(seed)
    regimes = tuple(regime) if isinstance(regime, (tuple, list)) else (regime,)
    regime = "".join(regimes)                                   # joint training: each stream is in one of `regimes`
    shown = tuple(dict.fromkeys(regimes))                       # ("B", "B", "B", "B", "A") = replay: 20% of streams in A
    rng = random.Random(f"train|{regime}|{seed}")
    val = lambda: float(np.mean([evaluate(net, g, "val", n_val, dev, flagged).mean() for g in shown]))
    net = Agent(where, window).to(dev)
    if init:
        net.load_state_dict(torch.load(init, map_location=dev)["net"])
    net.freeze(freeze_gnn, freeze_history)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr, eps=1e-5)
    log, ep, minutes = [], 0, 0.0
    ck = out / "checkpoint.pt"
    st = dict(sid=0, key=[None] * batch, left=[0] * batch, h=[EMPTY] * batch, ref=[EMPTY] * batch, reg=[regimes[0]] * batch)
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        log, ep, minutes, st = c["log"], c["ep"], c["minutes"], c["streams"]
        rng.seed(f"resume|{seed}|{ep}")
        torch.manual_seed(seed * 10 ** 6 + ep)
        print(f"continuing from episode {ep}", flush=True)
    else:
        log.append(dict(episode=0, minutes=0.0, val=val()))
        if watch:
            log[-1]["watch"] = float(evaluate(net, watch[0], "val", n_val, dev, watch[1]).mean())
    t0 = time.time()
    start_ep = ep
    while ep < episodes:
        frac = 1 - ep / episodes
        for g in opt.param_groups:
            g["lr"] = lr * max(frac, 0.05)
        for i in range(batch):                                      # start new streams where needed
            if st["left"][i] == 0:
                st["sid"] += 1
                first = st["key"][i] is None
                st["key"][i] = f"train|{seed}|{regime}|{int(flagged)}|{st['sid']}"
                st["left"][i] = rng.randint(*TRAIN_STREAM)
                if len(regimes) > 1:
                    st["reg"][i] = regimes[int(rng.random() * len(regimes))]
                st["ref"][i] = reference_history(st["reg"][i], flagged, st["key"][i], f"ref-train|{seed}|{st['sid']}")
                if first:
                    st["h"][i] = st["ref"][i]                       # the very first episode starts from a reference
        used = [st["ref"][i] if rng.random() < 0.2 else st["h"][i] for i in range(batch)]   # 20% reference histories
        sc = [F.Scenario(st["reg"][i], f"train|{seed}|{ep + i}", flagged, stream=st["key"][i]) for i in range(batch)]
        d, envs, views, edge = play(net, sc, used, dev, False)
        stats = update(net, opt, d, views, used, edge, 0.02 * frac, dev)
        st["h"] = [extend(u, v.episode_events()) for u, v in zip(used, views)]
        st["left"] = [x - 1 for x in st["left"]]
        ep += batch
        if ep % eval_every < batch or ep >= episodes:
            now = minutes + (time.time() - t0) / 60
            log.append(dict(episode=ep, minutes=now, val=val(),
                            train=float(costs(envs).mean()), value_loss=float(stats[1]), entropy=float(stats[2]), kl=float(stats[3]),
                            speed_loss=float(stats[4])))
            if watch:
                log[-1]["watch"] = float(evaluate(net, watch[0], "val", n_val, dev, watch[1]).mean())
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), log=log, ep=ep, minutes=now, streams=st), ck.with_suffix(".tmp"))
            ck.with_suffix(".tmp").replace(ck)                      # a run stopped while saving keeps the old one
            if verbose:
                x = log[-1]
                print(f"ep {ep:6d}  {now:5.1f} min  val {x['val']:.4f}  train {x['train']:.4f}  "
                      f"entropy {x['entropy']:.3f}  kl {x['kl']:.4f}  speed loss {x['speed_loss']:.4f}"
                      + (f"  {watch[0]} {x['watch']:.4f}" if watch else ""), flush=True)
            if stop_after and ep - start_ep >= stop_after:
                return None
    test = np.concatenate([evaluate(net, g, "final", 1000, dev, flagged) for g in shown])
    torch.save(dict(net=net.state_dict()), out / "model.pt")
    np.savetxt(out / "test_costs.csv", test)
    res = dict(regime=regime, seed=seed, flagged=flagged, episodes=ep, minutes=log[-1]["minutes"],
               test=float(test.mean()), val=log[-1]["val"], log=log)
    (out / "done.json").write_text(json.dumps(res))
    ck.unlink(missing_ok=True)
    return res


N_SIZE = 200                                                    # evaluation episodes per larger factory


def history_checks(model, out, regime="A", flagged=False, dev=None):
    """Does the trained agent use its history? Saved to out/history_checks.npz (continues if interrupted)."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    net = Agent().to(dev)
    net.load_state_dict(torch.load(model, map_location=dev)["net"])
    f = Path(out) / "history_checks.npz"
    done = dict(np.load(f)) if f.exists() else {}
    jobs = {"blind": lambda: evaluate(net, regime, "final", 1000, dev, flagged, "blind"),
            "swap": lambda: evaluate(net, regime, "final", 1000, dev, flagged, "swap"),
            "empty": lambda: evaluate(net, regime, "final", 1000, dev, flagged, "empty"),
            "own": lambda: stream_eval(net, regime, flagged, regime, dev),
            "probe": lambda: np.array([probe(net, regime, dev, flagged)])}
    for z in F.SIZES:                                           # larger factories, never trained on
        if z != "5x8":
            jobs[f"size|{z}"] = lambda z=z: evaluate(net, regime, f"final-{z}", N_SIZE, dev, flagged, size=z)
    for k, fn in jobs.items():
        if k not in done:
            t = time.time()
            done[k] = fn()
            np.savez(f, **done)
            print(f"history check {k}: {done[k].mean():.4f} ({time.time() - t:.0f} s)", flush=True)
    return done


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--regime", default="A")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=51200)
    p.add_argument("--out", default="runs/test")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--checks", action="store_true", help="also run the history checks after training")
    a = p.parse_args()
    r = train(a.regime, a.seed, a.episodes, a.out, lr=a.lr)
    print("TEST COST", round(r["test"], 4), flush=True)
    if a.checks:
        history_checks(Path(a.out) / "model.pt", a.out, a.regime)
