# Scheduling problems used in the paper

All files except the published instances were written by `export_problems.py` with the code and random seeds of the experiments.

| Folder | What it holds | Used for |
|---|---|---|
| `one_factory` | 5 jobs x 8 operations, 5 machines (0, 1 fast type; 2, 3, 4 slow type) | main experiment, its repeat, sequence, causal test, sensitivity |
| `larger_factories` | 10x8 on 10 machines, 10x8 on 7 machines, 15x10 on 15 machines | evaluation without retraining |
| `varied_factories` | shops of many shapes: 4-15 machines, 20-120 operations | training on varied factories |
| `published_instances` | 30 published instances: 10 Brandimarte (mk), 10 Fattahi (mfjs), 4 Kacem (k), 6 Dauzere-Peres and Paulli (dpp) | evaluation only, never training |
| `servers` | server assignment, 60 jobs, 5 servers | the non-graph problem on which the encoding does not help |

## Training problems

The agents are not trained on a fixed data set. Every training episode is a new problem, drawn by the simulator from the seed of the agent: 51,200 per
regime on the single factory, and 102,400 (A) or 51,200 (B, B') on varied factories. They were never stored, and storing all of them would take many gigabytes.
`training_sample_*.jsonl` holds the first 256 problems of each of the 12 seeds. The complete set of any agent can be written with

    python export_problems.py --train single --seed 200 --regime A
    python export_problems.py --train varied --seed 400 --regime A --episodes 102400

On the single factory, the agents trained on B, on B' and on C saw the same problems (file `training_sample_B.jsonl`), and only the slowdown differed. On varied factories
the files are `A`, `std` (B) and `slow` (B'). The replay and joint-training agents mix streams of A and B; their notebooks draw them in the same way with their own keys.

The jobs and the own speeds are exactly those of the runs. Which stream an episode belongs to assumes a training run that was not interrupted.

## Format

One problem per line (JSON). Times are rounded to six decimals.

    id              number of the episode in its set (or name of the published instance)
    stream          episodes with the same stream share the machines' hidden own speeds
    machine_type    0 = fast type, 1 = slow type (only where it is not the default 0, 0, 1, 1, 1)
    own_speed       hidden factor of each machine, never shown to the agent
    jobs            jobs[j][k] = list of [machine, nominal time] for operation k of job j; the operations of a job run in order

The actual duration of an operation is nominal time x own speed x slowdown of the regime x noise. The slowdown is not stored, because the same problems are used in every regime:

| Regime | Fast machines (type 0) | Slow machines (type 1) |
|---|---|---|
| A | 1 | 1 |
| B, standard | 3 | 1 |
| B', larger | 9 | 3 |
| C (one factory) | machines 0, 1, 2: 3 | machines 3, 4: 1 |
| speed-up | 1 | machines 3, 4: 1/3 |
| mixed | machine 0: 3, machine 1: 1 | machines 2, 3: 1, machine 4: 1/3 |

The noise (1 + 0.1 x an exponential variable) and the breakdowns are not stored either. The simulator draws them from the same seeds.

`servers`: arrival time, size and type of each job, and the hidden own speeds of the servers. Regimes A and B have different jobs.

## Published instances

The text files are unchanged copies from https://github.com/SchedulingLab/fjsp-instances (MIT licence, see `published_instances/LICENSE.txt`). First line: number of jobs and
machines. Then one line per job: number of operations, and for each operation the number of eligible machines followed by pairs (machine, time). Machines are numbered from 0.
`as_used_by_the_agents.jsonl` holds the same instances as the agents receive them: times scaled to a mean of 11.9, and the 40% of machines with the lowest relative times marked as the fast type.

Please cite the original papers: Brandimarte (1993), Fattahi et al. (2007), Kacem et al. (2002), Dauzere-Peres and Paulli (1997). The full references are in the paper.
