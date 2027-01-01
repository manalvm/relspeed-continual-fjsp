"""Builds servers_pilot.ipynb and servers_main_part1/2.ipynb (CPU notebooks). Needs nbformat."""
from pathlib import Path

import nbformat as nbf

here = Path(__file__).parent
FILES = ("servers.py", "test_servers.py")
EPISODES = 81920
VERSIONS = {"servers_pilot": ("pilot", list(range(500, 505))),
            "servers_main_part1": ("main", list(range(600, 605))),
            "servers_main_part2": ("main", list(range(605, 610)))}


def build(name, stage, seeds):
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
    shows = ("The pilot decisions are printed at the end (the pilot exists to make them)." if stage == "pilot" else
             "**This notebook prints no forgetting numbers**: only progress and checks. The analysis is done once, on both parts.")
    md(f"""
# Second problem: servers that slow down, MLP agent ({stage}, seeds {seeds[0]}-{seeds[-1]})

Does writing the speed estimate relative to the other servers (R) prevent forgetting in another problem with another
network? Rules: `PAPER_IDEA.md`, section 5f, fixed before running. {shows}

**On Kaggle:** no input, **no GPU needed** (Accelerator: None, CPU). *Save Version -> Save & Run All*, then download
**{name}_results.zip**. If it says NOT FINISHED, add this notebook's output as an input and run again.
""")
    code(f"""
import os, sys, json, time, shutil, subprocess, platform
from pathlib import Path
NAME, STAGE, SEEDS = {name!r}, {stage!r}, {seeds!r}
SLOW = 3.0               # set to 5.0 only if the pilot rule says so (PAPER_IDEA.md 5f)
EPISODES = {EPISODES}
QUICK = False            # True = smoke test (seed 498, very short)
LIMIT_HOURS = 11.0
TAG, STREAMS = STAGE, 50
if QUICK: SEEDS, EPISODES, TAG, STREAMS = [498], 512, 'smoke', 4
ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
OUT = ROOT / f'{{NAME}}_results'; OUT.mkdir(exist_ok=True)
RUNS = OUT / 'runs'; RUNS.mkdir(exist_ok=True); (OUT / 'logs').mkdir(exist_ok=True)
os.chdir(ROOT); sys.path.insert(0, str(ROOT)); T0 = time.time()
INPUT = Path('/kaggle/input')
for old in (INPUT.glob(f'**/{{NAME}}_results/runs/seed*') if INPUT.exists() else []):
    if not (RUNS / old.name).exists(): shutil.copytree(old, RUNS / old.name)
print('seeds continued:', sorted(p.name for p in RUNS.glob('seed*')))
""")
    for f in FILES:
        code(f"%%writefile {f}\n" + (here / f).read_text(encoding="utf8"))
    code("""
r = subprocess.run([sys.executable, 'test_servers.py'], capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:])
assert r.returncode == 0, 'a test failed: do not use the results'
tests = [x for x in r.stdout.splitlines() if ' PASS' in x or ' FAIL' in x]
""")
    code("""
import servers as V
workers = max(1, (os.cpu_count() or 2))
print('CPU workers:', workers)
sd = lambda s: RUNS / f'seed{s}'
trained = lambda s, m: (sd(s) / m / 'done.json').exists()
finished = lambda s: (sd(s) / 'finished.json').exists()
def ready():
    out = []
    for s in SEEDS:
        if finished(s): continue
        out += [(s, m) for m, (_, _, st) in V.MODELS.items() if not trained(s, m) and (st is None or trained(s, st))]
        if all(trained(s, m) for m in V.MODELS): out.append((s, 'evaluate'))
    return out
running, tries, stopped = {}, {}, False
while True:
    if not stopped and time.time() - T0 > LIMIT_HOURS * 3600:
        stopped = True
        for p in running.values(): p.terminate()
        print('time limit reached: progress saved', flush=True)
    if stopped and not running: break
    todo = [] if stopped else [j for j in ready() if j not in running and tries.get(j, 0) < 2]
    if not todo and not running: break
    while todo and len(running) < workers:
        s, m = todo.pop(0)
        cmd = [sys.executable, '-u', 'servers.py', '--seed', str(s), '--out', str(RUNS), '--episodes', str(EPISODES),
               '--slow', str(SLOW), '--tag', TAG, '--streams', str(STREAMS)] + (['--evaluate'] if m == 'evaluate' else ['--model', m])
        running[(s, m)] = subprocess.Popen(cmd, stdout=open(OUT / 'logs' / f'seed{s}_{m}.txt', 'a'), stderr=subprocess.STDOUT)
    time.sleep(1)
    for k in list(running):
        p = running[k]
        if p.poll() is None: continue
        del running[k]
        if stopped: continue
        if p.returncode != 0:
            tries[k] = tries.get(k, 0) + 1
            print(f'seed {k[0]} {k[1]} error (attempt {tries[k]}):', (OUT / 'logs' / f'seed{k[0]}_{k[1]}.txt').read_text()[-1200:], flush=True)
        elif k[1] == 'evaluate':
            print(f'seed {k[0]} finished, checks:', json.loads((sd(k[0]) / 'checks.json').read_text()) or 'all passed',
                  f'| {(time.time() - T0) / 3600:.2f} h', flush=True)
done = [s for s in SEEDS if finished(s)]
print('finished seeds:', done, 'of', SEEDS)
""")
    tail = """
if STAGE == 'pilot' and len(done) == len(SEEDS):
    rows = [V.seed_row(sd(s)) for s in SEEDS]
    summary['pilot'] = V.pilot(rows)
    summary['rows'] = rows
""" if stage == "pilot" else ""
    code(f"""
for f in {FILES!r}: shutil.copy(f, OUT)
summary = dict(name=NAME, stage=STAGE, seeds=SEEDS, slow=SLOW, episodes=EPISODES, quick=QUICK, tag=TAG, finished=done,
               code_tests=f"{{sum(' PASS' in t for t in tests)}}/{{len(tests)}}", python=platform.python_version(),
               hours=round((time.time() - T0) / 3600, 2))
{tail}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=lambda x: x.item()))
shutil.make_archive(str(ROOT / f'{{NAME}}_results'), 'zip', OUT)
print(json.dumps({{k: v for k, v in summary.items() if k != 'rows'}}, indent=1, default=lambda x: x.item()))
if len(done) < len(SEEDS): print('NOT FINISHED: add this output as an input and run again.')
""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "none", "isGpuEnabled": False, "isInternetEnabled": False, "language": "python",
                   "sourceType": "notebook", "dataSources": []}})
    nbf.validate(nb)
    nbf.write(nb, here / f"{name}.ipynb")


for n, (st, s) in VERSIONS.items():
    build(n, st, s)
