"""5g Stage 3: builds stage3_part1-3.ipynb (Kaggle GPU T4 x2). Adapted from main/build_notebook.py. Needs nbformat."""
from pathlib import Path

import nbformat as nbf

here = Path(__file__).parent
read = lambda f: ((here / f) if (here / f).exists() else (here.parent / 'main' / f)).read_text(encoding="utf8")
FILES = ("fjsp.py", "agent.py", "repeats.py", "fixes.py", "stage3.py", "stage3_constants.json", "test_stage3.py")
PARTS = {1: [900, 901, 902, 903], 2: [904, 905, 906], 3: [907, 908, 909]}


def build(part, seeds):
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
    md(f"""
# 5g Stage 3, part {part}: seeds {seeds[0]}-{seeds[-1]} (factory, F2)

F2 (relative expected time until free) in the factory, against None, Estimate, R and F2-abs. Rules: DESIGN_LOG,
"Stage 3 rule LOCKED", 20 December 2026. **Training method: the factory protocol of 5e** (PPO, 51,200 episodes per
stage, B continues from A). **This notebook shows no forgetting numbers**: only progress and automatic checks.
The analysis is done once, on all parts together, after every seed has finished.

**On Kaggle**
1. No input needed. *Accelerator* = **GPU T4 x2**.
2. *Save Version -> Save & Run All*. Download **stage3_part{part}_results.zip** when it finishes.
3. If it says **NOT FINISHED**, add this notebook's output as an input and run it again: it continues where it stopped.
""")
    code(f"""
import os, sys, json, time, shutil, subprocess, platform
from pathlib import Path

PART, SEEDS = {part}, {seeds!r}
QUICK = False            # True = smoke test on seed 492, very short trainings, test set "smoke"
LIMIT_HOURS = 11.0       # stop cleanly before Kaggle's 12-hour limit
EPISODES, TAG, N = 51200, 'stage3', 1000
if QUICK: SEEDS, EPISODES, TAG, N = [492], 512, 'smoke', 40

ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
OUT = ROOT / f'stage3_part{{PART}}_results'; OUT.mkdir(exist_ok=True)
RUNS = OUT / 'runs'; RUNS.mkdir(exist_ok=True)
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
T0 = time.time()
INPUT = Path('/kaggle/input')

def progress(d):
    return (len(list(d.glob('finished.json'))), len(list(d.glob('*/done.json'))), len(list(d.glob('*/checkpoint.pt'))))
saved = {{}}
for old in (INPUT.glob(f'**/stage3_part{{PART}}_results/runs/seed*') if INPUT.exists() else []):
    if old.name not in saved or progress(old) > progress(saved[old.name]): saved[old.name] = old
for name, old in saved.items():
    if not (RUNS / name).exists(): shutil.copytree(old, RUNS / name)
print('seeds continued from an earlier run:', sorted(saved))
""")
    for f in FILES:
        code(f"%%writefile {f}\n" + read(f).rstrip("\n") + "\n")
    md("## 1. Tests")
    code("""
tests = []
for f in ('test_stage3.py',):
    r = subprocess.run([sys.executable, f], capture_output=True, text=True)
    print(r.stdout, r.stderr[-3000:])
    assert r.returncode == 0, f'A test in {f} failed: do not use the results'
    tests += [x for x in r.stdout.splitlines() if ' PASS' in x or ' FAIL' in x]
""")
    md("""
## 2. Training and evaluation
Seed by seed: the lowest unfinished seed goes first, its trainings spread over both GPUs. Progress is saved after every
training step. Only progress and checks are shown.
""")
    code("""
import torch, stage3 as M
gpus = max(torch.cuda.device_count(), 1)
print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
env = dict(os.environ)
seed_dir = lambda s: RUNS / f'seed{s}'
trained = lambda s, m: (seed_dir(s) / m / 'done.json').exists()
finished = lambda s: (seed_dir(s) / 'finished.json').exists()

def ready():
    out = []
    for s in SEEDS:
        if finished(s): continue
        for m, (_, _, start) in M.MODELS.items():
            if not trained(s, m) and (start is None or trained(s, start)): out.append((s, m))
        if all(trained(s, m) for m in M.MODELS): out.append((s, 'evaluate'))
    return out

running, free, tries, stopped = {}, list(range(gpus)), {}, False
while True:
    if not stopped and time.time() - T0 > LIMIT_HOURS * 3600:
        stopped = True
        for p, g in running.values(): p.terminate()
        print('time limit reached: progress saved', flush=True)
    if stopped and not running: break
    todo = [j for j in ready() if j not in running and tries.get(j, 0) < 2] if not stopped else []
    if not todo and not running: break
    while todo and free:
        (s, m), g = todo.pop(0), free.pop(0)
        cmd = [sys.executable, '-u', 'stage3.py', '--seed', str(s), '--out', str(RUNS), '--episodes', str(EPISODES),
               '--tag', TAG, '--n', str(N)] + (['--evaluate'] if m == 'evaluate' else ['--model', m])
        running[(s, m)] = (subprocess.Popen(cmd, env={**env, 'CUDA_VISIBLE_DEVICES': str(g)},
                                            stdout=open(OUT / f'log_seed{s}.txt', 'a'), stderr=subprocess.STDOUT), g)
    time.sleep(2 if QUICK else 15)
    for k in list(running):
        p, g = running[k]
        if p.poll() is None: continue
        p.wait(); del running[k]; free.append(g)
        if stopped: continue
        if p.returncode != 0:
            tries[k] = tries.get(k, 0) + 1
            print(f'seed {k[0]} {k[1]} stopped with an error (attempt {tries[k]}):',
                  (OUT / f'log_seed{k[0]}.txt').read_text()[-1500:], flush=True)
        elif k[1] == 'evaluate':
            bad = json.loads((seed_dir(k[0]) / 'checks.json').read_text())
            print(f'seed {k[0]} finished, checks:', 'all passed' if not bad else bad,
                  f'| {(time.time() - T0) / 3600:.2f} h', flush=True)
        else:
            n = sum(trained(k[0], m) for m in M.MODELS)
            print(f'seed {k[0]}: {k[1]} trained ({n}/{len(M.MODELS)}) | {(time.time() - T0) / 3600:.2f} h', flush=True)
done = [s for s in SEEDS if finished(s)]
print('finished seeds:', done, 'of', SEEDS)
""")
    md("## 3. Save (no forgetting numbers are computed here)")
    code(f"""
for f in {FILES!r}: shutil.copy(f, OUT)
summary = dict(protocol=M.PROTOCOL, part=PART, seeds=SEEDS, quick=QUICK, tag=TAG, episodes=EPISODES, finished=done,
               code_tests=f"{{sum(' PASS' in t for t in tests)}}/{{len(tests)}}", python=platform.python_version(),
               torch=torch.__version__, hours_this_session=round((time.time() - T0) / 3600, 2),
               checks={{s: json.loads((seed_dir(s) / 'checks.json').read_text()) for s in done}})
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
shutil.make_archive(str(ROOT / f'stage3_part{{PART}}_results'), 'zip', OUT)
print(json.dumps(summary, indent=1))
if len(done) < len(SEEDS):
    print(f'\\nNOT FINISHED: {{len(done)}} of {{len(SEEDS)}} seeds. Add this output as an input and run again.')
if QUICK: print('QUICK MODE: smoke test only')
""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False, "language": "python",
                   "sourceType": "notebook", "dataSources": []}})
    nbf.validate(nb)
    nbf.write(nb, here / f"stage3_part{part}.ipynb")


for p, s in PARTS.items():
    build(p, s)
