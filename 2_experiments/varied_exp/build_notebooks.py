"""Builds varied_part1.ipynb ... varied_part6.ipynb (two seeds each)."""
import json
from pathlib import Path
import nbformat as nbf

H = Path(__file__).resolve().parent
FILES = {f: (H.parent / "main" / f).read_text(encoding="utf8") for f in ("fjsp.py", "agent.py")}
FILES |= {f: (H / f).read_text(encoding="utf8") for f in ("varied.py", "test_varied.py")}
INST = {f.name: f.read_text() for f in sorted((H / "instances").glob("*.txt"))}
assert len(INST) == 30


def build(part, seeds):
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
    md(f"""
# Training on varied factories, part {part} of 6: seeds {seeds[0]} and {seeds[1]}

None, Estimate and R are trained from scratch on factories of many shapes and tested on **20 published instances they never saw**
(Fattahi, Kacem, Dauzere-Peres & Paulli). Full protocol and decision rules: the text at the top of `varied.py`, fixed before training.
**This notebook shows no forgetting numbers**, only progress and automatic checks. The analysis is done once, on all six parts together.

**On Kaggle**
1. No input needed. *Accelerator* = **GPU T4 x2**. Internet is not needed.
2. *Save Version -> Save & Run All*. Download **varied_part{part}_results.zip** when it finishes.
3. If the last lines say **NOT FINISHED**, add this notebook's output as an input and run it again: it continues where it stopped.
""")
    code(f"""
import os, sys, json, time, shutil, subprocess, platform
from pathlib import Path

PART, SEEDS = {part}, {seeds!r}
QUICK = False            # True = smoke test (seed 399, one or two updates per training, a few minutes)
LIMIT_HOURS = 11.0       # stop cleanly before Kaggle's 12-hour limit
PER_GPU = 2              # trainings at the same time on one GPU
SCALE = 1.0
if QUICK: SEEDS, SCALE = [399], 0.005

ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
OUT = ROOT / f'varied_part{{PART}}_results'; OUT.mkdir(exist_ok=True)
RUNS = OUT / 'runs'; RUNS.mkdir(exist_ok=True)
(ROOT / 'instances').mkdir(exist_ok=True)
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
T0, INPUT = time.time(), Path('/kaggle/input')

def progress(d):
    return (len(list(d.glob('finished.json'))), len(list(d.glob('*/done.json'))), len(list(d.glob('*/checkpoint.pt'))))
saved = {{}}
for old in (INPUT.glob(f'**/varied_part{{PART}}_results/runs/seed*') if INPUT.exists() else []):
    if old.name not in saved or progress(old) > progress(saved[old.name]): saved[old.name] = old
for name, old in saved.items():
    if not (RUNS / name).exists(): shutil.copytree(old, RUNS / name)
print('seeds continued from an earlier run:', sorted(saved))
""")
    for f, text in FILES.items():
        code(f"%%writefile {f}\n" + text)
    md("## 1. Published instances\nThe 20 held-out instances and Brandimarte mk01-mk10, unchanged, from github.com/SchedulingLab/fjsp-instances (MIT licence).")
    code("INSTANCES = " + json.dumps(INST) + "\nfor f, text in INSTANCES.items(): Path('instances', f).write_text(text)\nprint(len(INSTANCES), 'instances')")
    md("## 2. Tests of the code")
    code("""
r = subprocess.run([sys.executable, 'test_varied.py'], capture_output=True, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
print(r.stdout, r.stderr[-3000:])
assert r.returncode == 0, 'A test failed: do not use the results'
tests = [x for x in r.stdout.splitlines() if ': PASS' in x]
""")
    md("## 3. Training and evaluation\nProgress is saved regularly. Only progress and checks are shown.")
    code("""
import torch, varied as V
gpus = max(torch.cuda.device_count(), 1)
print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert QUICK or torch.cuda.is_available(), 'Turn the GPU on: Accelerator = GPU T4 x2'
seed_dir = lambda s: RUNS / f'seed{s}'
trained = lambda s, m: (seed_dir(s) / m / 'done.json').exists()
finished = lambda s: (seed_dir(s) / 'finished.json').exists()

def ready():
    out = []
    for s in SEEDS:
        if finished(s): continue
        out += [(s, m) for m, (_, _, start) in V.MODELS.items() if not trained(s, m) and (start is None or trained(s, start))]
        if all(trained(s, m) for m in V.MODELS): out.append((s, 'evaluate'))
    out.sort(key=lambda j: j[1][:2] != 'A_')                 # the longer A trainings first
    if not (RUNS / 'rule.json').exists() and all(finished(s) for s in SEEDS): out.append((SEEDS[0], 'rule'))
    return out

running, free, tries, stopped = {}, [g for _ in range(PER_GPU) for g in range(gpus)], {}, False
while True:
    if not stopped and time.time() - T0 > LIMIT_HOURS * 3600:
        stopped = True
        for p, g in running.values(): p.terminate()
        print('time limit reached: progress saved', flush=True)
    todo = [j for j in ready() if j not in running and tries.get(j, 0) < 3] if not stopped else []
    if not todo and not running: break
    while todo and free:
        (s, m), g = todo.pop(0), free.pop(0)
        cmd = [sys.executable, '-u', 'varied.py', '--seed', str(s), '--out', str(RUNS), '--scale', str(SCALE)]
        cmd += [f'--{m}'] if m in ('evaluate', 'rule') else ['--model', m]
        running[(s, m)] = (subprocess.Popen(cmd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)},
                                            stdout=open(OUT / f'log_seed{s}_{m}.txt', 'a'), stderr=subprocess.STDOUT), g)
    time.sleep(2 if QUICK else 10)
    for k in list(running):
        p, g = running[k]
        if p.poll() is None: continue
        del running[k]; free.append(g)
        if stopped: continue
        h = f'| {(time.time() - T0) / 3600:.2f} h'
        if p.returncode != 0:
            tries[k] = tries.get(k, 0) + 1
            print(f'seed {k[0]} {k[1]} stopped with an error (attempt {tries[k]}):', (OUT / f'log_seed{k[0]}_{k[1]}.txt').read_text()[-1500:], flush=True)
        elif k[1] == 'evaluate':
            bad = json.loads((seed_dir(k[0]) / 'checks.json').read_text())
            tries[k] = tries.get(k, 0) + bool(bad)
            print(f'seed {k[0]} evaluated, checks:', 'all passed' if not bad else bad, h, flush=True)
        elif k[1] == 'rule': print('rule evaluated', h, flush=True)
        else: print(f'seed {k[0]}: {k[1]} trained ({sum(trained(k[0], m) for m in V.MODELS)}/{len(V.MODELS)})', h, flush=True)
done = [s for s in SEEDS if finished(s)]
complete = len(done) == len(SEEDS) and (RUNS / 'rule.json').exists()
print('finished seeds:', done, 'of', SEEDS)
""")
    md("## 4. Save (no forgetting numbers are computed here)")
    code(f"""
for f in {list(FILES)!r}: shutil.copy(f, OUT)
summary = dict(part=PART, seeds=SEEDS, quick=QUICK, finished=done, complete=complete, code_tests=f"{{len(tests)}}/6",
               python=platform.python_version(), torch=torch.__version__, hours_this_session=round((time.time() - T0) / 3600, 2))
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
shutil.make_archive(str(ROOT / f'varied_part{{PART}}_results'), 'zip', ROOT, OUT.name)
print(json.dumps(summary, indent=1))
print('\\nFINISHED: download the zip' if complete else '\\nNOT FINISHED: add this output as an input and run again.')
if QUICK: print('QUICK MODE: smoke test only, do not use')
""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False, "language": "python",
                   "sourceType": "notebook", "dataSources": []}})
    nbf.validate(nb)
    nbf.write(nb, H / f"varied_part{part}.ipynb")


def pilot():
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
    md("""
# Pilot: do agents learn to schedule on varied factories?

Run this **before** the six main notebooks. Seed 399, regime A only. It measures no forgetting. Rules: top of `pilot.py`.

1. No input needed. *Accelerator* = **GPU T4 x2**. Internet is not needed.
2. *Save Version -> Save & Run All*. Download **pilot_results.zip**.
3. If it says **NOT FINISHED**, add the output as an input and run again.
""")
    code("""
import os, sys, json, time, shutil, subprocess, platform
from pathlib import Path

QUICK = False            # True = smoke test, a few minutes
LIMIT_HOURS, PER_GPU, SCALE = 11.0, 2, 1.0
if QUICK: SCALE = 0.0025
ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
OUT = ROOT / 'pilot_results'; OUT.mkdir(exist_ok=True)
RUNS = OUT / 'runs'
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
(ROOT / 'instances').mkdir(exist_ok=True)
T0, INPUT = time.time(), Path('/kaggle/input')
if INPUT.exists() and not RUNS.exists():
    old = sorted(INPUT.glob('**/pilot_results/runs'), key=lambda d: len(list(d.glob('**/*.json'))))
    if old: shutil.copytree(old[-1], RUNS); print('continued from an earlier run')
RUNS.mkdir(exist_ok=True)
""")
    for f, text in (FILES | {"pilot.py": (H / "pilot.py").read_text(encoding="utf8")}).items():
        code(f"%%writefile {f}\n" + text)
    md("## 1. Tests of the code (the published instances are used only to check that schedules are valid)")
    code("INSTANCES = " + json.dumps(INST) + "\nfor f, text in INSTANCES.items(): Path('instances', f).write_text(text)")
    code("""
r = subprocess.run([sys.executable, 'test_varied.py'], capture_output=True, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
print(r.stdout, r.stderr[-3000:])
assert r.returncode == 0, 'A test failed: do not use the results'
""")
    md("## 2. Trainings")
    code("""
import torch, pilot as P
gpus = max(torch.cuda.device_count(), 1)
print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert QUICK or torch.cuda.is_available(), 'Turn the GPU on: Accelerator = GPU T4 x2'
running, free, tries, stopped = {}, [g for _ in range(PER_GPU) for g in range(gpus)], {}, False
while True:
    if not stopped and time.time() - T0 > LIMIT_HOURS * 3600:
        stopped = True
        for p, g in running.values(): p.terminate()
    todo = [r for r in P.RUNS + ['rule'] if not (RUNS / f'{r}.json').exists() and r not in running and tries.get(r, 0) < 3] if not stopped else []
    if not todo and not running: break
    while todo and free:
        r, g = todo.pop(0), free.pop(0)
        running[r] = (subprocess.Popen([sys.executable, '-u', 'pilot.py', '--run', r, '--out', str(RUNS), '--scale', str(SCALE)],
                      env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, stdout=open(OUT / f'log_{r}.txt', 'a'), stderr=subprocess.STDOUT), g)
    time.sleep(2 if QUICK else 10)
    for r in list(running):
        p, g = running[r]
        if p.poll() is None: continue
        del running[r]; free.append(g)
        if stopped: continue
        if p.returncode != 0:
            tries[r] = tries.get(r, 0) + 1
            print(r, f'stopped with an error (attempt {tries[r]}):', (OUT / f'log_{r}.txt').read_text()[-1500:], flush=True)
        else: print(r, json.loads((RUNS / f'{r}.json').read_text()), f'| {(time.time() - T0) / 3600:.2f} h', flush=True)
""")
    md("## 3. Result")
    code("""
res = {r: json.loads((RUNS / f'{r}.json').read_text()) for r in P.RUNS + ['rule'] if (RUNS / f'{r}.json').exists()}
complete = len(res) == len(P.RUNS) + 1
summary = dict(quick=QUICK, complete=complete, results=res, hours_this_session=round((time.time() - T0) / 3600, 2),
               python=platform.python_version(), torch=torch.__version__)
if complete: summary['decision'] = P.decide({r: x['cost'] for r, x in res.items()}, res['rule']['cost'])
for f in ('fjsp.py', 'agent.py', 'varied.py', 'test_varied.py', 'pilot.py'): shutil.copy(f, OUT)
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
shutil.make_archive(str(ROOT / 'pilot_results'), 'zip', ROOT, OUT.name)
print(json.dumps(summary, indent=1))
print('\\nFINISHED: download pilot_results.zip' if complete else '\\nNOT FINISHED: add this output as an input and run again.')
""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False, "language": "python",
                   "sourceType": "notebook", "dataSources": []}})
    nbf.validate(nb)
    nbf.write(nb, H / "pilot.ipynb")


pilot()
for i in range(6):
    build(i + 1, [400 + 2 * i, 401 + 2 * i])
print("6 notebooks built")
