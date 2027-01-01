"""Second problem (PAPER_IDEA.md, section 5f): servers that slow down, an MLP agent, hidden change, A -> B.

5 servers (0, 1 fast type; 2-4 slow type). Jobs arrive one at a time; the agent sends each to a server, which works
through its queue in order (FIFO), so a job's finish time is fixed when it is sent. 60 jobs per episode, 20 episodes
per stream; each stream has hidden own speeds (log-uniform 0.65-1.54) and starts with one unscored warm-up episode
played by the reference rule (least nominal queue), so that the estimate has data.
Nominal time = size x base[server type] x affinity[job type, server type]; actual = nominal x speed x slowdown x noise.
Cost = mean response time / mean response time of the oracle rule (knows true speeds, sends each job where it would
finish first), per episode. Lower is better.
The agent sees: per server the nominal queue (nominal times of unfinished jobs, the job in progress counted in full),
its type, the current job's nominal time on it; the current job (size, type) and the next 3 (size, type, time until
arrival); plus 2 speed columns per server depending on the form (none adds nothing):
  est  mean log(actual / nominal) of the last 5 finished jobs on that server (0 if none), and 0
  rel  est minus its median over the servers, and 0
  (A staleness column, as in the factory, harmed learning here and was dropped before the pilot; see DESIGN_LOG.)
  one  true log(own speed x slowdown), 0           two  true log(own speed), 1 on slowed servers
One and two are identical in A.
Command lines:  python servers.py --seed 500 --model A_rel     python servers.py --seed 500 --evaluate --tag pilot
"""
import argparse
import itertools
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

K, JOBS, STREAM, WIN, NEXT = 5, 60, 20, 5, 3
FAST = np.array([1, 1, 0, 0, 0])
BASE = np.where(FAST == 1, 1.0, 1.6)
AFF = np.array([[1.0, 1.0], [1.5, 0.8]])                  # [job type a/b, server type fast/slow]
SPEED, NOISE, LOAD = (0.65, 1.54), 0.1, 0.8
MEAN_NOM = float(np.mean(BASE * AFF.mean(0)[1 - FAST]))   # mean nominal time of a job of size 1
GAP = MEAN_NOM / (K * LOAD)                                # mean time between arrivals
FORMS = ("none", "est", "rel", "one", "two")
EVAL_STREAMS = 50
H = 128


def rng_for(*key):
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def slowdown(regime, factory, slow):
    if regime == "A":
        return np.ones(K)
    if factory == "standard":
        return np.where(FAST == 1, slow, 1.0)
    if factory == "slower":
        return np.where(FAST == 1, 3.0 * slow, 3.0)
    raise ValueError(factory)


class Episodes:
    """A batch of episodes: episode e of stream s of set `tag`, one row per (stream, e)."""

    def __init__(self, tag, streams, e, regime, factory="standard", slow=3.0):
        B = len(streams)
        self.speed = np.stack([np.exp(rng_for(tag, s, "speed").uniform(*np.log(SPEED), K)) for s in streams])
        self.mult = np.tile(slowdown(regime, factory, slow), (B, 1))
        r = [rng_for(tag, s, e, regime) for s in streams]
        self.arr = np.stack([np.cumsum(g.exponential(GAP, JOBS)) for g in r])
        self.size = np.stack([g.uniform(0.5, 1.5, JOBS) for g in r])
        self.jtype = np.stack([g.integers(0, 2, JOBS) for g in r])
        self.noise = np.stack([g.uniform(1 - NOISE, 1 + NOISE, JOBS) for g in r])
        self.nom = self.size[..., None] * BASE * AFF[self.jtype][..., 1 - FAST]      # (B, J, K)
        self.B = B


class Sim:
    """Plays a batch of episodes. hist: (values (B, K, WIN), counts (B, K)) carried within a stream."""

    def __init__(self, ep, hist):
        self.ep, B = ep, ep.B
        self.free = np.zeros((B, K))
        self.fin = np.full((B, K, JOBS), np.inf)
        self.nomq = np.zeros((B, K, JOBS))
        self.lr = np.zeros((B, K, JOBS))
        self.cnt = np.zeros((B, K), np.int64)
        self.hv, self.hn = hist
        self.resp = np.zeros((B, JOBS))

    def _seen(self, t):
        """Nominal queue, estimate, staleness at time t (B,)."""
        idx = np.arange(JOBS)
        assigned = idx < self.cnt[..., None]
        done = assigned & (self.fin <= t[:, None, None])
        queue = (self.nomq * (assigned & ~done)).sum(-1)
        c = done.sum(-1)                                            # FIFO: finished jobs are a prefix
        allv = np.concatenate([self.hv, self.lr], -1)
        cs = np.concatenate([np.zeros(allv.shape[:2] + (1,)), np.cumsum(allv, -1)], -1)
        end = WIN + c
        start = np.maximum(end - WIN, WIN - self.hn)
        n = end - start
        tot = np.take_along_axis(cs, end[..., None], -1)[..., 0] - np.take_along_axis(cs, start[..., None], -1)[..., 0]
        est = np.where(n > 0, tot / np.maximum(n, 1), 0.0)
        last = np.where(c > 0, np.take_along_axis(self.fin, np.maximum(c - 1, 0)[..., None], -1)[..., 0], 0.0)
        stale = np.where(n > 0, np.minimum(t[:, None] - last, 20.0) / 20.0, 1.0)
        return queue, est, stale

    def obs(self, j, form):
        ep, t = self.ep, self.ep.arr[:, j]
        queue, est, stale = self._seen(t)
        B = ep.B
        nxt = []
        for i in range(1, NEXT + 1):
            ok = j + i < JOBS
            jj = min(j + i, JOBS - 1)
            nxt += [ep.size[:, jj] * ok, ep.jtype[:, jj] * ok, (ep.arr[:, jj] - t) * ok]
        x = [queue / 5, np.tile(FAST, (B, 1)), ep.nom[:, j] / 2, ep.size[:, j:j + 1], ep.jtype[:, j:j + 1],
             np.stack(nxt, 1)]
        if form == "est":                       # the second column is 0: staleness harmed learning here (DESIGN_LOG)
            x += [est, np.zeros((B, K))]
        elif form == "rel":
            x += [est - np.median(est, 1, keepdims=True), np.zeros((B, K))]
        elif form == "one":
            x += [np.log(ep.speed * ep.mult), np.zeros((B, K))]
        elif form == "two":
            x += [np.log(ep.speed), (ep.mult > 1).astype(float)]
        elif form != "none":
            raise ValueError(form)
        return np.concatenate(x, 1).astype(np.float32)

    def step(self, j, a):
        ep, b = self.ep, np.arange(self.ep.B)
        t = ep.arr[:, j]
        nom = ep.nom[b, j, a]
        act = nom * ep.speed[b, a] * ep.mult[b, a] * ep.noise[:, j]
        finish = np.maximum(t, self.free[b, a]) + act
        i = self.cnt[b, a]
        self.free[b, a] = finish
        self.fin[b, a, i], self.nomq[b, a, i], self.lr[b, a, i] = finish, nom, np.log(act / nom)
        self.cnt[b, a] += 1
        self.resp[:, j] = finish - t
        return self.resp[:, j]

    def history(self):
        """The last WIN log-ratios per server, for the next episode of the stream."""
        allv = np.concatenate([self.hv, self.lr], -1)
        end = WIN + self.cnt
        start = np.maximum(end - WIN, WIN - self.hn)
        v = np.stack([np.take_along_axis(allv, np.clip(end - WIN + i, 0, None)[..., None], -1)[..., 0]
                      for i in range(WIN)], -1)
        n = end - start
        keep = np.arange(WIN) >= WIN - n[..., None]
        return np.where(keep, v, 0.0), n


def empty_history(B):
    return np.zeros((B, K, WIN)), np.zeros((B, K), np.int64)


def reference_rule(sim, j):
    t = sim.ep.arr[:, j]
    return np.argmin(sim._seen(t)[0] + sim.ep.nom[:, j], 1)


def oracle_rule(sim, j):
    ep = sim.ep
    t = ep.arr[:, j]
    return np.argmin(np.maximum(t[:, None], sim.free) + ep.nom[:, j] * ep.speed * ep.mult, 1)


def run(ep, hist, rule):
    sim = Sim(ep, hist)
    for j in range(JOBS):
        sim.step(j, rule(sim, j))
    return sim


def oracle_mean(ep):
    return run(ep, empty_history(ep.B), oracle_rule).resp.mean(1)


# ------------------------------------------------------------------ agent

def in_dim(form):
    return 3 * K + 2 + 3 * NEXT + (0 if form == "none" else 2 * K)


class Agent(nn.Module):
    def __init__(self, form):
        super().__init__()
        self.form = form
        self.body = nn.Sequential(nn.Linear(in_dim(form), H), nn.Tanh(), nn.Linear(H, H), nn.Tanh())
        self.pi, self.v = nn.Linear(H, K), nn.Linear(H, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h)[:, 0]


@torch.no_grad()
def play(net, ep, hist, greedy, gen=None, record=None):
    """One episode per row. Returns the sim and the recorded steps (obs, act, logp, val, resp)."""
    sim, rec = Sim(ep, hist), []
    for j in range(JOBS):
        x = sim.obs(j, net.form)
        lg, v = net(torch.from_numpy(x))
        if greedy:
            a = lg.argmax(1)
        else:
            a = torch.multinomial(torch.softmax(lg, 1), 1, generator=gen)[:, 0]
        lp = torch.log_softmax(lg, 1).gather(1, a[:, None])[:, 0]
        r = sim.step(j, a.numpy())
        rec.append((x, a.numpy(), lp.numpy(), v.numpy(), r.copy()))
        if record is not None:
            record.append(x)
    return sim, rec


def warm(tag, streams, regime, factory, slow):
    return run(Episodes(tag, streams, "warm", regime, factory, slow), empty_history(len(streams)), reference_rule).history()


# ------------------------------------------------------------------ training

def train(seed, form, regimes, factory, slow, episodes, out, init=None, batch=256, lr=1e-3, epochs=4, mb=8,
          stop_after=None, verbose=False):
    """PPO. regimes: "A" or "B". Saves progress every 10 updates and continues from it."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    torch.set_num_threads(1)
    key = zlib.crc32(f"{seed}|{out.name}".encode())
    torch.manual_seed(key)
    gen = torch.Generator().manual_seed(key)
    net = Agent(form)
    if init:
        net.load_state_dict(torch.load(init)["net"])
    opt = torch.optim.Adam(net.parameters(), lr, eps=1e-5)
    log, ep_done, upd, hist = [], 0, 0, None
    ck = out / "checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"])
        log, ep_done, upd, hist = c["log"], c["ep"], c["upd"], c["hist"]
        gen.set_state(c["gen"])
    tag = f"train|{seed}|{out.name}"
    t0 = time.time()
    start = ep_done
    while ep_done < episodes:
        frac = 1 - ep_done / episodes
        for g in opt.param_groups:
            g["lr"] = lr * max(frac, 0.05)
        block, e = divmod(ep_done // batch, STREAM)                   # all slots start new streams together
        streams = [f"{block}|{i}" for i in range(batch)]
        if e == 0:
            hist = warm(tag, streams, regimes, factory, slow)
        epi = Episodes(tag, streams, e, regimes, factory, slow)
        norm = oracle_mean(epi)
        sim, rec = play(net, epi, hist, False, gen)
        hist = sim.history()
        x = np.stack([r[0] for r in rec]); a = np.stack([r[1] for r in rec]); lp = np.stack([r[2] for r in rec])
        v = np.stack([r[3] for r in rec]); rew = -np.stack([r[4] for r in rec]) / norm / JOBS     # (J, B)
        adv, last = np.zeros_like(rew), np.zeros(batch)
        for j in reversed(range(JOBS)):
            nv = v[j + 1] if j + 1 < JOBS else 0.0
            last = rew[j] + nv - v[j] + 0.95 * last
            adv[j] = last
        ret = adv + v
        n = JOBS * batch
        X, A_, LP, ADV, RET = (torch.from_numpy(np.ascontiguousarray(z.reshape(n, *z.shape[2:]))).float()
                               for z in (x, a, lp, adv, ret))
        A_ = A_.long()
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.chunk(mb):
                lg, vv = net(X[idx])
                dist = torch.distributions.Categorical(logits=lg)
                ratio = (dist.log_prob(A_[idx]) - LP[idx]).exp()
                pg = -torch.min(ratio * ADV[idx], ratio.clamp(0.8, 1.2) * ADV[idx]).mean()
                loss = pg + 0.5 * ((vv - RET[idx]) ** 2).mean() - 0.02 * frac * dist.entropy().mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        ep_done += batch
        upd += 1
        log.append(dict(episode=ep_done, train=float((sim.resp.mean(1) / norm).mean()), loss=float(loss.item()),
                        minutes=(time.time() - t0) / 60))
        if verbose:
            print(log[-1], flush=True)
        if upd % 10 == 0 or ep_done >= episodes:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), log=log, ep=ep_done, upd=upd,
                            gen=gen.get_state(), hist=hist), ck.with_suffix(".tmp"))
            ck.with_suffix(".tmp").replace(ck)
        if stop_after and ep_done - start >= stop_after:
            return None
    torch.save(dict(net=net.state_dict()), out / "model.pt")
    res = dict(seed=seed, form=form, regime=regimes, factory=factory, slow=slow, episodes=ep_done, log=log)
    (out / "done.json").write_text(json.dumps(res))
    ck.unlink(missing_ok=True)
    return res


# ------------------------------------------------------------------ evaluation

def evaluate(net, regime, factory, slow, tag, streams=EVAL_STREAMS, record=None):
    """Greedy costs on `streams` streams x 20 episodes of set `tag` (one value per episode)."""
    net.eval()
    ss = list(range(streams))
    hist, out = warm(tag, ss, regime, factory, slow), []
    for e in range(STREAM):
        epi = Episodes(tag, ss, e, regime, factory, slow)
        sim = play(net, epi, hist, True, record=record)[0]
        hist = sim.history()
        out.append(sim.resp.mean(1) / oracle_mean(epi))
    return np.stack(out, 1).ravel()


def rule_costs(rule, regime, factory, slow, tag, streams=EVAL_STREAMS):
    ss = list(range(streams))
    hist, out = warm(tag, ss, regime, factory, slow), []
    for e in range(STREAM):
        epi = Episodes(tag, ss, e, regime, factory, slow)
        sim = run(epi, hist, rule)
        hist = sim.history()
        out.append(sim.resp.mean(1) / oracle_mean(epi))
    return np.stack(out, 1).ravel()


def leak_probe(tag, streams=EVAL_STREAMS):
    """How well None's inputs reveal log own speed in A (reference rule playing): R squared of a ridge fit on half
    the streams, tested on the other half. Reported only."""
    ss = list(range(streams))
    xs, ys = [], []
    hist = warm(tag, ss, "A", "standard", 3.0)
    for e in range(4):
        epi = Episodes(tag, ss, e, "A")
        sim, rec = Sim(epi, hist), []
        for j in range(JOBS):
            rec.append(sim.obs(j, "none"))
            sim.step(j, reference_rule(sim, j))
        hist = sim.history()
        xs.append(np.stack(rec, 1))                                  # (S, J, d)
        ys.append(np.repeat(np.log(epi.speed)[:, None], JOBS, 1))
    X, Y = np.concatenate(xs, 1), np.concatenate(ys, 1)
    h = streams // 2
    Xa, Ya = X[:h].reshape(-1, X.shape[-1]), Y[:h].reshape(-1, K)
    Xb, Yb = X[h:].reshape(-1, X.shape[-1]), Y[h:].reshape(-1, K)
    Xa1, Xb1 = np.c_[Xa, np.ones(len(Xa))], np.c_[Xb, np.ones(len(Xb))]
    W = np.linalg.solve(Xa1.T @ Xa1 + 1.0 * np.eye(Xa1.shape[1]), Xa1.T @ Ya)
    res = ((Yb - Xb1 @ W) ** 2).sum(0)
    tot = ((Yb - Yb.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - res / tot))


# ------------------------------------------------------------------ the experiment

MODELS = {   # name -> (factory, form, A agent it continues from)
    "A_none": ("standard", "none", None), "A_est": ("standard", "est", None), "A_rel": ("standard", "rel", None),
    "A_true": ("standard", "two", None),
    "B_std_none": ("standard", "none", "A_none"), "B_std_est": ("standard", "est", "A_est"),
    "B_std_rel": ("standard", "rel", "A_rel"), "B_std_one": ("standard", "one", "A_true"),
    "B_std_two": ("standard", "two", "A_true"),
    "B_slow_none": ("slower", "none", "A_none"), "B_slow_est": ("slower", "est", "A_est"),
    "B_slow_rel": ("slower", "rel", "A_rel"),
}
ARMS = {m[2:]: (f, start, m) for m, (f, _, start) in MODELS.items() if m.startswith("B_")}
CLAIMS = {"S1": ("std_none", "std_rel"), "S2": ("slow_est", "slow_rel"), "S3": ("std_two", "std_one")}
MIN_NONE, MIN_WORSE, MIN_D, MAX_WORSE, COLLAPSE, MIN_SEEDS = 5.0, 3.0, 3.0, 1.0, 50.0, 8


def train_one(seed, model, d, episodes, slow, **k):
    f, form, start = MODELS[model]
    return train(seed, form, model[0], f, slow, episodes, d / model, init=start and d / start / "model.pt", **k)


def evaluations(d, slow, tag, streams=EVAL_STREAMS):
    cache = d / "evaluations.npz"
    done = {}
    if cache.exists():
        with np.load(cache) as z:
            done = dict(z)
    jobs = []
    for arm, (f, a, b) in ARMS.items():
        jobs += [(f"{a}|A", a, "standard", "A"), (f"{b}|A", b, f, "A"), (f"{b}|B", b, f, "B")]
    for key, model, f, g in dict.fromkeys(jobs):
        if key in done:
            continue
        net = Agent(MODELS[model][1])
        net.load_state_dict(torch.load(d / model / "model.pt")["net"])
        done[key] = evaluate(net, g, f, slow, tag, streams)
        np.savez(d / "evaluations_tmp.npz", **done)
        (d / "evaluations_tmp.npz").replace(cache)
    if "probe" not in done:
        done["probe"] = np.array(leak_probe(tag, streams))
        for g, f in (("A", "standard"), ("B", "standard"), ("B", "slower")):
            done[f"oracle_vs_reference|{g}|{f}"] = rule_costs(reference_rule, g, f, slow, tag, streams)
        np.savez(d / "evaluations_tmp.npz", **done)
        (d / "evaluations_tmp.npz").replace(cache)
    return done


def checks(d):
    bad = [f"{m}: not finished" for m in MODELS if not (d / m / "done.json").exists()]
    for m in MODELS:
        f = d / m / "done.json"
        if f.exists() and not all(math.isfinite(x["train"]) and math.isfinite(x["loss"]) for x in json.loads(f.read_text())["log"]):
            bad.append(f"{m}: NaN in training")
    e = d / "evaluations.npz"
    if not e.exists():
        return bad + ["evaluations missing"]
    with np.load(e) as z:
        for k in z.files:
            if not np.all(np.isfinite(z[k])) or (k != "probe" and z[k].min() <= 0):
                bad.append(f"{k}: invalid cost")
    return bad


def seed_row(d):
    with np.load(d / "evaluations.npz") as z:
        e = dict(z)
    m = lambda k: float(e[k].mean())
    r = dict(seed=int(d.name[4:]), probe=float(e["probe"]))
    for arm, (f, a, b) in ARMS.items():
        r[f"A0_{arm}"], r[f"A1_{arm}"], r[f"B1_{arm}"] = m(f"{a}|A"), m(f"{b}|A"), m(f"{b}|B")
        r[f"F_{arm}"] = 100 * (r[f"A1_{arm}"] / r[f"A0_{arm}"] - 1)
    for k in e:
        if k.startswith("oracle_vs_reference"):
            r["reference_" + k.split("|", 1)[1].replace("|", "_")] = m(k)
    return r


def interval(x, level=0.975):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(level, len(x) - 1) * x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else 0.0
    return [round(float(v), 2) for v in (x.mean(), x.mean() - h, x.mean() + h)]


def sign_flip(d):
    d = np.asarray(d, float)
    s = np.array(list(itertools.product((1, -1), repeat=len(d))), np.int8)
    return float(np.mean(np.abs(s @ d) >= abs(d.sum()) - 1e-9))


def holm(p):
    out, run_ = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        run_ = max(run_, min(1.0, (len(p) - i) * p[k]))
        out[k] = run_
    return out


def pilot(rows):
    """The pilot decisions of 5f, by the fixed rules."""
    g = lambda k: np.array([r[k] for r in rows])
    out = dict(seeds=[r["seed"] for r in rows], forgetting={a: interval(g("F_" + a)) for a in ARMS},
               forgetting_median={a: round(float(np.median(g("F_" + a))), 2) for a in ARMS},
               cost_in_B={a: interval(g("B1_" + a)) for a in ARMS},
               cost_in_A_before_B={a: interval(g("A0_" + a)) for a in ARMS},
               leak_probe_R2=interval(g("probe")),
               reference_rule_vs_oracle={k[10:]: interval(g(k)) for k in rows[0] if k.startswith("reference_")})
    out["none_forgets_enough"] = bool(g("F_std_none").mean() >= MIN_NONE)
    out["testable"] = {c: bool(g("F_" + w).mean() >= MIN_WORSE) for c, (w, b) in CLAIMS.items()}
    out["decision"] = ("go to the main run" if out["none_forgets_enough"]
                       else "change once: slowdown 5x, second pilot on seeds 505-509 (or stop if this was that pilot)")
    return out


def analyse(rows, tested):
    from scipy import stats
    n = len(rows)
    g = lambda k: np.array([r[k] for r in rows])
    pct = lambda x, y: 100 * (g(x) / g(y) - 1)
    out = dict(seeds=sorted(r["seed"] for r in rows), n=n, tested=list(tested),
               status="FULL" if n >= 10 else ("PRELIMINARY" if n >= MIN_SEEDS else "TOO FEW SEEDS: reported as a pilot"),
               forgetting={a: interval(g("F_" + a)) for a in ARMS},
               forgetting_median={a: round(float(np.median(g("F_" + a))), 2) for a in ARMS},
               collapses={a: int((g("F_" + a) > COLLAPSE).sum()) for a in ARMS},
               cost_in_B={a: interval(g("B1_" + a)) for a in ARMS},
               cost_in_A_before_B={a: interval(g("A0_" + a)) for a in ARMS}, leak_probe_R2=interval(g("probe")))
    p = {c: sign_flip(g("F_" + CLAIMS[c][0]) - g("F_" + CLAIMS[c][1])) for c in tested}
    ph = holm(p) if p else {}
    out["claims"] = {}
    for c, (w, b) in CLAIMS.items():
        if c not in tested:
            out["claims"][c] = dict(verdict="NOT TESTABLE IN THIS PROBLEM (pilot)")
            continue
        d = g("F_" + w) - g("F_" + b)
        wB = interval(pct("B1_" + b, "B1_" + w), 0.95)[2]
        wA = interval(pct("A0_" + b, "A0_" + w), 0.95)[2]
        ok = dict(p=ph[c] < 0.05, mean=d.mean() >= MIN_D, median=np.median(d) >= MIN_D, B=wB <= MAX_WORSE, A=wA <= MAX_WORSE)
        v = "CONFIRMED" if all(ok.values()) and n >= MIN_SEEDS else ("PARTLY CONFIRMED" if ok["mean"] else "NOT CONFIRMED")
        out["claims"][c] = dict(verdict=v, compared=f"{w} - {b}", D=interval(d), D_median=round(float(np.median(d)), 2),
                                D_trimmed=round(float(stats.trim_mean(d, 0.2)), 2), in_seeds=f"{int((d > 0).sum())}/{n}",
                                p=round(p[c], 4), p_holm=round(ph[c], 4), worse_in_B_upper=wB, worse_in_A_before_B_upper=wA,
                                conditions={k: bool(x) for k, x in ok.items()})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--out", default="runs")
    p.add_argument("--episodes", type=int, default=81920)
    p.add_argument("--slow", type=float, default=3.0)
    p.add_argument("--tag", default="pilot")
    p.add_argument("--streams", type=int, default=EVAL_STREAMS)
    a = p.parse_args()
    d = Path(a.out) / f"seed{a.seed}"
    d.mkdir(parents=True, exist_ok=True)
    if a.model:
        train_one(a.seed, a.model, d, a.episodes, a.slow)
    if a.evaluate:
        evaluations(d, a.slow, a.tag, a.streams)
        bad = checks(d)
        (d / "checks.json").write_text(json.dumps(bad))
        if not bad:
            (d / "finished.json").write_text(json.dumps(dict(seed=a.seed, episodes=a.episodes, slow=a.slow, tag=a.tag)))
        print("checks:", "all passed" if not bad else bad, flush=True)
