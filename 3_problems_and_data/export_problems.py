"""Writes the scheduling problems of the paper to files, with the same code and random seeds that the experiments used.

  python export_problems.py                                            all test and validation sets, and samples of the training problems
  python export_problems.py --train single --seed 200 --regime A       the complete training set of one agent (51,200 problems, about 70 MB)
  python export_problems.py --train varied --seed 400 --regime A --episodes 102400

The training problems were generated while the agents were training and were never stored as files. They depend only on the seed, so this
script produces the same ones. README.md describes the format of a line."""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "2_experiments"
os.environ["FJSP_MAIN"] = "1"                          # opens the main test set (locked until the main experiment was run)
sys.path[:0] = [str(CODE / "varied_exp"), str(CODE / "servers")]
import agent as A                                      # noqa: E402
import fjsp as F                                       # noqa: E402
import varied as V                                     # noqa: E402

r6 = lambda x: round(float(x), 6)


def record(sc, i, types=False, **more):
    out = dict(id=i, stream=sc.stream, **more)
    if types:
        out["machine_type"] = list(sc.types)
    out["own_speed"] = [r6(x) for x in sc.speed]
    out["jobs"] = [[[[m, r6(t)] for m, t in op.items()] for op in job] for job in sc.jobs]
    return out


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    print(f"{path.relative_to(HERE) if path.is_relative_to(HERE) else path}: {n} problems, {path.stat().st_size / 1e6:.1f} MB", flush=True)


def test_set(tag, n, **kw):
    return (record(F.episode("A", tag, i, **kw), i) for i in range(n))       # the jobs and own speeds are the same in every regime


def streams(key, rng, episodes, batch=256):
    """Stream of every training episode, in the order of agent.train and varied.train (uninterrupted run)."""
    sid, now, left = 0, [None] * batch, [0] * batch
    for ep in range(0, episodes, batch):
        for i in range(batch):
            if left[i] == 0:
                sid += 1
                now[i], left[i] = key(sid), rng.randint(*A.TRAIN_STREAM)
        for _ in range(batch):
            rng.random()                                                     # the choice of the history (20% reference histories)
        for i in range(batch):
            left[i] -= 1
            yield ep + i, now[i]


def train_single(seed, regime, episodes):
    for e, s in streams(lambda k: f"train|{seed}|{regime}|0|{k}", random.Random(f"train|{regime}|{seed}"), episodes):
        yield record(F.Scenario(regime, f"train|{seed}|{e}", stream=s), e, seed=seed)


def train_varied(seed, regime, episodes, batch=256):
    for e, s in streams(lambda k: f"varied-train|{seed}|{regime}|{k}", random.Random(f"train|{regime}|{seed}"), episodes):
        size = V.shape(f"train|{seed}|{regime}|{e // batch * batch}")
        yield record(V.varied(regime, f"varied-train|{seed}|{regime}|{e}", s, size), e, True, seed=seed)


def test_varied(tag, n):
    for i in range(n):
        s = f"{tag}|{i // F.STREAM}"
        yield record(V.varied("A", f"{tag}|{i}", s, V.shape(s)), i, True)


def published(names):
    """The published instances as the agents receive them: times scaled to a mean of 11.9, machines given a type (varied.adapt)."""
    for name in names:
        jobs, types = V.published(name)
        yield dict(id=name, machine_type=list(types), jobs=[[[[m, r6(t)] for m, t in op.items()] for op in job] for job in jobs])


def servers(regime, streams_=50):
    import servers as S
    for e in range(S.STREAM):
        ep = S.Episodes("main", range(streams_), e, regime)
        for s in range(streams_):
            yield dict(stream=s, episode=e, own_speed=[r6(x) for x in ep.speed[s]], arrival=[r6(x) for x in ep.arr[s]],
                       size=[r6(x) for x in ep.size[s]], type=ep.jtype[s].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", choices=("single", "varied"))
    p.add_argument("--seed", type=int, default=200)
    p.add_argument("--regime", default="A", help="single: A or B (B, B' and C use the same training problems); varied: A, std (B) or slow (B')")
    p.add_argument("--episodes", type=int, default=51200)
    a = p.parse_args()
    if a.train:
        assert a.regime in dict(single=("A", "B"), varied=("A", "std", "slow"))[a.train], "unknown regime, see --help"
        rows = dict(single=train_single, varied=train_varied)[a.train](a.seed, a.regime, a.episodes)
        write(HERE / "generated" / f"{a.train}_seed{a.seed}_{a.regime}.jsonl", rows)
        sys.exit()
    one, big, var, srv, pub = (HERE / x for x in ("one_factory", "larger_factories", "varied_factories", "servers", "published_instances"))
    write(one / "test_main.jsonl", test_set("main", 1000))
    write(one / "test_replication.jsonl", test_set("stage3", 1000))
    write(one / "test_motivation.jsonl", test_set("repeat", 1000))
    for g in "ABC":
        write(one / f"test_sequence_{g}.jsonl", test_set(f"final-{g}", 500))
    write(one / "validation.jsonl", test_set("val", 200))
    write(one / "rule_tuning.jsonl", test_set("rulesel", 300))
    for g in "AB":
        write(one / f"training_sample_{g}.jsonl", (r for s in range(200, 212) for r in train_single(s, g, 256)))
    for size in ("10x8-m10", "10x8-m7", "15x10-m15"):
        write(big / f"test_{size}.jsonl", test_set("size-final", 200, **F.SIZES[size]))
    write(var / "test.jsonl", test_varied("varied-test", 400))
    write(var / "validation.jsonl", test_varied("varied-val", 400))
    for g in ("A", "std", "slow"):
        write(var / f"training_sample_{g}.jsonl", (r for s in range(400, 412) for r in train_varied(s, g, 256)))
    write(pub / "as_used_by_the_agents.jsonl", published(V.MK + V.HELD))
    for g in "AB":
        write(srv / f"test_{g}.jsonl", servers(g))
