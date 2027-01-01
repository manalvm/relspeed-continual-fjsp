"""Builds stability_part1-3.ipynb (Kaggle GPU T4 x2). Needs nbformat."""
import textwrap
from pathlib import Path

import nbformat as nbf

here = Path(__file__).resolve().parent
src = lambda f: ((here / f) if (here / f).exists() else (here.parent / "main" / f)).read_text(encoding="utf8")
FILES = ("fjsp.py", "agent.py", "repeats.py", "fixes.py", "stability_exp.py")
H5E = {"agent.py": "80fb16c0dbcb084646e094fb4fdefd8246e900a9b0e295045865c75503a401de",
       "fjsp.py": "61b836b7dad462d2889508d872c94a457fb31aa23275a92d8e1a6211376d862f",
       "fixes.py": "79533ffcfaf2400b77b968867fa4abda9d30d5b9077aafdb01a599331c750ec3",
       "repeats.py": "fe71bfe981678541b8002d73f8539b9e8b599a06ec6b0577aa7c41b313901c4e"}
PARTS = {1: [200, 201, 202, 203], 2: [204, 205, 206, 207], 3: [208, 209, 210, 211]}


def build(part, seeds):
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))
    md(f"""
    # Stability baselines for None, part {part}: seeds {seeds[0]}-{seeds[-1]}

    The None agent of the main experiment (A_none) continues on B (standard change) with:
    1. a lower learning rate: **3e-4** and **1e-4** (instead of 1e-3);
    2. **L2-SP**: a pull towards the A weights, lambda = **0.03** and **0.3**.
    Forgetting of A and cost in B are measured on the main test set, comparable with the main experiment.

    **On Kaggle**
    1. *Add Input*: the dataset with **5e_checkpoints.zip** (Kaggle may unpack it; both work).
    2. *Accelerator* = **GPU T4 x2**. *Save Version -> Save & Run All*. About 1.5 hours.
    3. Download **stability_part{part}_results.zip**. If it says NOT FINISHED, add this notebook's output as an
       input too and run again.
    """)
    code(f"""
    import os, sys, json, time, shutil, subprocess, zipfile, hashlib, platform
    from pathlib import Path
    PART, SEEDS = {part}, {seeds!r}
    QUICK = False            # True = smoke test: seed {seeds[0]} only, very short trainings
    LIMIT_HOURS = 11.0
    EPISODES, TAG, N = 51200, 'main', 1000
    if QUICK: SEEDS, EPISODES, TAG, N = SEEDS[:1], 256, 'smoke', 16
    ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
    INPUT = Path(os.environ.get('STAB_INPUT', '/kaggle/input'))
    OUT = ROOT / f'stability_part{{PART}}_results'; OUT.mkdir(exist_ok=True)
    RUNS = OUT / 'runs'; RUNS.mkdir(exist_ok=True)
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    T0 = time.time()
    """)
    for f in FILES:
        code(f"%%writefile {f}\n" + src(f).rstrip("\n") + "\n")
    md("## 1. Checks and inputs")
    code(f"""
    H5E = {H5E!r}
    norm = lambda p: hashlib.sha256(Path(p).read_text(encoding='utf8').replace('\\r\\n', '\\n').rstrip().encode()).hexdigest()
    for f, h in H5E.items():
        assert norm(f) == h, f'{{f}} differs from the 5e code'
    print('factory code identical to 5e')
    for old in INPUT.glob(f'**/stability_part{{PART}}_results/runs/seed*') if INPUT.exists() else []:
        if not (RUNS / old.name / 'finished.json').exists():
            shutil.copytree(old, RUNS / old.name, dirs_exist_ok=True)
    NEED = ['A_none/model.pt', 'A_none/done.json']
    zips = [p for p in INPUT.rglob('5e_checkpoints.zip')] if INPUT.exists() else []
    for s in SEEDS:
        for item in NEED:
            t = RUNS / f'seed{{s}}' / item
            if t.exists(): continue
            t.parent.mkdir(parents=True, exist_ok=True)
            if zips:
                with zipfile.ZipFile(zips[0]) as z: t.write_bytes(z.read(f'runs/seed{{s}}/{{item}}'))
            else:
                hit = [p for p in INPUT.rglob(item.split('/')[1]) if p.parent.name == 'A_none' and p.parent.parent.name == f'seed{{s}}']
                assert hit, f'checkpoint seed{{s}}/{{item}} not found: add 5e_checkpoints.zip as input'
                shutil.copy(hit[0], t)
    import torch, stability_exp as M
    for s in SEEDS: M.load(RUNS / f'seed{{s}}', 'A_none', 'cpu')
    print('A_none checkpoints ready for seeds', SEEDS, '|', torch.__version__,
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    """)
    md("## 2. Training and evaluation (progress only)")
    code("""
    gpus = max(torch.cuda.device_count(), 1)
    seed_dir = lambda s: RUNS / f'seed{s}'
    trained = lambda s, m: (seed_dir(s) / m / 'done.json').exists() and (seed_dir(s) / m / 'model.pt').exists()
    finished = lambda s: (seed_dir(s) / 'finished.json').exists()
    def ready():
        out = []
        for s in SEEDS:
            if finished(s): continue
            out += [(s, m) for m in M.MODELS if not trained(s, m)]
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
            cmd = [sys.executable, '-u', 'stability_exp.py', '--seed', str(s), '--out', str(RUNS), '--episodes', str(EPISODES),
                   '--tag', TAG, '--n', str(N)] + (['--evaluate'] if m == 'evaluate' else ['--model', m])
            running[(s, m)] = (subprocess.Popen(cmd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'FJSP_MAIN': '1'},
                                                stdout=open(OUT / f'log_seed{s}.txt', 'a'), stderr=subprocess.STDOUT), g)
        time.sleep(2 if QUICK else 15)
        for k in list(running):
            p, g = running[k]
            if p.poll() is None: continue
            p.wait(); del running[k]; free.append(g)
            if stopped: continue
            if p.returncode != 0:
                tries[k] = tries.get(k, 0) + 1
                print(f'seed {k[0]} {k[1]} error (attempt {tries[k]}):', (OUT / f'log_seed{k[0]}.txt').read_text()[-1500:], flush=True)
            elif k[1] == 'evaluate':
                print(f'seed {k[0]} finished, checks:', json.loads((seed_dir(k[0]) / 'checks.json').read_text()) or 'all passed',
                      f'| {(time.time() - T0) / 3600:.2f} h', flush=True)
            else:
                print(f'seed {k[0]}: {k[1]} trained | {(time.time() - T0) / 3600:.2f} h', flush=True)
    done = [s for s in SEEDS if finished(s)]
    print('finished seeds:', done, 'of', SEEDS)
    """)
    md("## 3. Results of this part and save")
    code("""
    rows = [M.seed_row(seed_dir(s)) for s in done]
    (OUT / 'rows.json').write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r['seed'], 'A0', round(r['A0_none'], 4), ' '.join(f"| {m}: F {r[f'F_{m}']:.2f}% B {r[f'B1_{m}']:.3f}" for m in M.MODELS))
    for s in done:                      # keep the output small: trained weights of the new models only
        for m in M.MODELS: (seed_dir(s) / m / 'checkpoint.pt').unlink(missing_ok=True)
        shutil.rmtree(seed_dir(s) / 'A_none', ignore_errors=True)
    for f in ('fjsp.py', 'agent.py', 'repeats.py', 'fixes.py', 'stability_exp.py'): shutil.copy(f, OUT)
    summary = dict(part=PART, seeds=SEEDS, quick=QUICK, tag=TAG, episodes=EPISODES, finished=done, python=platform.python_version(),
                   torch=torch.__version__, hours=round((time.time() - T0) / 3600, 2),
                   checks={s: json.loads((seed_dir(s) / 'checks.json').read_text()) for s in done})
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    shutil.make_archive(str(ROOT / f'stability_part{PART}_results'), 'zip', OUT)
    print(json.dumps(summary, indent=1))
    if len(done) < len(SEEDS): print('NOT FINISHED: add this output as an input and run again.')
    """)
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False, "language": "python",
                   "sourceType": "notebook", "dataSources": []}})
    nbf.validate(nb)
    nbf.write(nb, here / f"stability_part{part}.ipynb")


for p, s in PARTS.items():
    build(p, s)
print("built")
