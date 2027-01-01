"""Builds four_part{1,2,3}{a,b}.ipynb (Kaggle GPU T4 x2). a: causal + speed-up. b: baselines + hyperparameters. Needs nbformat."""
import textwrap
from pathlib import Path

import nbformat as nbf

here = Path(__file__).resolve().parent
src = lambda f: ((here / f) if (here / f).exists() else (here.parent / "main" / f)).read_text(encoding="utf8")
FILES = ("fjsp.py", "agent.py", "repeats.py", "fixes.py", "four_exp.py")
H5E = {"agent.py": "80fb16c0dbcb084646e094fb4fdefd8246e900a9b0e295045865c75503a401de",
       "fjsp.py": "61b836b7dad462d2889508d872c94a457fb31aa23275a92d8e1a6211376d862f",
       "fixes.py": "79533ffcfaf2400b77b968867fa4abda9d30d5b9077aafdb01a599331c750ec3",
       "repeats.py": "fe71bfe981678541b8002d73f8539b9e8b599a06ec6b0577aa7c41b313901c4e"}
PARTS = {1: [200, 201, 202, 203], 2: [204, 205, 206, 207], 3: [208, 209, 210, 211]}
KINDS = {"a": (["causal", "speedup"], "3.5"), "b": (["baselines", "hyper"], "7")}
TEXT = {"a": """1. **Causal mechanism**: the same constant is added to the speed value of every machine, in the new regime only.
       It says nothing about which machine is slower. Does it create forgetting in R, and does removing the common
       factor from Estimate remove its forgetting?
    2. **Speed-ups**: machines that become three times faster, alone or together with a slowdown.""",
        "b": """1. **Baselines**: EWC (two strengths) and joint training on A and B.
    2. **Hyperparameters of R** (6 seeds, two in each part): window 1, 3, 10, 20; mean instead of median; no recency
       feature; learning rate on B."""}


def build(part, kind, seeds):
    groups, hours = KINDS[kind]
    name = f"four_part{part}{kind}"
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))
    md(f"""
    # Additional experiments, part {part}{kind}: seeds {seeds[0]}-{seeds[-1]}

    {TEXT[kind]}

    The rules for reading the results were fixed before any run (see the top of `four_exp.py`).

    **On Kaggle**
    1. *Add Input*: the dataset with **5e_checkpoints.zip** (Kaggle may unpack it; both work).
    2. *Accelerator* = **GPU T4 x2**. *Save Version -> Save & Run All*. About {hours} hours (estimate).
    3. Download **{name}_results.zip**. If it says NOT FINISHED, add this notebook's output as an input too and
       run again: it continues where it stopped.
    """)
    code(f"""
    import os, sys, json, time, shutil, subprocess, zipfile, hashlib, platform
    from pathlib import Path
    NAME, SEEDS, GROUPS = {name!r}, {seeds!r}, {groups!r}
    QUICK = os.environ.get('FOUR_QUICK') == '1'      # smoke test: first seed only, very short trainings
    LIMIT_HOURS = 11.0
    EPISODES, TAG, N, DECISIONS = 51200, 'main', 1000, 1000
    if QUICK: SEEDS, EPISODES, TAG, N, DECISIONS = SEEDS[:1], 256, 'smoke', 16, 20
    ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
    INPUT = Path(os.environ.get('FOUR_INPUT', '/kaggle/input'))
    OUT = ROOT / f'{{NAME}}_results'; OUT.mkdir(exist_ok=True)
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
    print('factory and agent code identical to the main experiment')
    for old in INPUT.glob(f'**/{{NAME}}_results/runs/seed*') if INPUT.exists() else []:
        if not (RUNS / old.name / 'finished.json').exists():
            shutil.copytree(old, RUNS / old.name, dirs_exist_ok=True)
            print('continuing', old.name)
    START = ['A_none', 'A_est', 'A_rel', 'B_std_none']
    zips = [p for p in INPUT.rglob('5e_checkpoints.zip') if p.is_file()] if INPUT.exists() else []
    for s in SEEDS:
        for m in START:
            for f in ('model.pt', 'done.json'):
                t = RUNS / f'seed{{s}}' / m / f
                if t.exists(): continue
                t.parent.mkdir(parents=True, exist_ok=True)
                if zips:
                    with zipfile.ZipFile(zips[0]) as z: t.write_bytes(z.read(f'runs/seed{{s}}/{{m}}/{{f}}'))
                else:
                    hit = [p for p in INPUT.rglob(f) if p.parent.name == m and p.parent.parent.name == f'seed{{s}}']
                    assert hit, f'checkpoint seed{{s}}/{{m}}/{{f}} not found: add 5e_checkpoints.zip as input'
                    shutil.copy(hit[0], t)
    import torch, four_exp as M
    for s in SEEDS:
        for m in START: M.load(RUNS / f'seed{{s}}', m, 'cpu')
    assert QUICK or torch.cuda.is_available(), 'turn on the GPU: Accelerator = GPU T4 x2'
    print('checkpoints ready for seeds', SEEDS, '|', torch.__version__,
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    """)
    md("## 2. Training and evaluation (progress only)")
    code("""
    slots = list(range(max(torch.cuda.device_count(), 1))) if not QUICK else list(range(int(os.environ.get('FOUR_SLOTS', 1))))
    seed_dir = lambda s: RUNS / f'seed{s}'
    groups = lambda s: [g for g in GROUPS if s in M.seeds_of(g)]
    models = lambda s: [m for g in groups(s) for m in M.GROUPS[g]]
    trained = lambda s, m: (seed_dir(s) / m / 'done.json').exists() and (seed_dir(s) / m / 'model.pt').exists()
    finished = lambda s: (seed_dir(s) / 'finished.json').exists()
    def ready():                                     # a B model waits for its A model
        out = []
        for s in SEEDS:
            if finished(s): continue
            out += [(s, m) for m in models(s) if not trained(s, m) and (M.MODELS[m]['start'] is None or trained(s, M.MODELS[m]['start']))]
            if all(trained(s, m) for m in models(s)): out.append((s, 'evaluate'))
        return out
    print(sum(len(models(s)) for s in SEEDS), 'trainings planned')
    running, free, tries, stopped = {}, slots, {}, False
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
            cmd = [sys.executable, '-u', 'four_exp.py', '--seed', str(s), '--out', str(RUNS), '--episodes', str(EPISODES),
                   '--tag', TAG, '--n', str(N), '--decisions', str(DECISIONS)]
            cmd += ['--evaluate', *groups(s)] if m == 'evaluate' else ['--model', m]
            log = open(OUT / f'log_seed{s}_{m}.txt', 'a')
            running[(s, m)] = (subprocess.Popen(cmd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'FJSP_MAIN': '1'},
                                                stdout=log, stderr=subprocess.STDOUT), g)
        time.sleep(1 if QUICK else 10)
        for k in list(running):
            p, g = running[k]
            if p.poll() is None: continue
            p.wait(); del running[k]; free.append(g)
            if stopped: continue
            hours = f'{(time.time() - T0) / 3600:.2f} h'
            if p.returncode != 0:
                tries[k] = tries.get(k, 0) + 1
                print(f'seed {k[0]} {k[1]} error (attempt {tries[k]}):', (OUT / f'log_seed{k[0]}_{k[1]}.txt').read_text()[-1500:], flush=True)
            elif k[1] == 'evaluate':
                bad = json.loads((seed_dir(k[0]) / 'checks.json').read_text())
                if bad: tries[k] = tries.get(k, 0) + 1
                print(f'seed {k[0]} evaluated, checks:', bad or 'all passed', '|', hours, flush=True)
            else:
                print(f'seed {k[0]}: {k[1]} trained |', hours, flush=True)
    done = [s for s in SEEDS if finished(s)]
    print('finished seeds:', done, 'of', SEEDS)
    """)
    md("## 3. Results of this part and save")
    code("""
    rows = [M.seed_row(seed_dir(s), groups(s)) for s in done]
    (OUT / 'rows.json').write_text(json.dumps(rows, indent=1))
    for r in rows:
        print('seed', r['seed'])
        for m in models(r['seed']):
            f, c = r['forgetting'].get(m), r['cost']
            print(f"  {m:12s} forgetting {'   -  ' if f is None else format(f, '6.2f')} %   cost in A {c[m + '|A']:.3f}"
                  + (f"   in B {c[m + '|B']:.3f}" if m + '|B' in c else ''))
    for s in done:                                   # keep the output small
        for m in models(s): (seed_dir(s) / m / 'checkpoint.pt').unlink(missing_ok=True)
        for m in START: shutil.rmtree(seed_dir(s) / m, ignore_errors=True)
    for f in ('fjsp.py', 'agent.py', 'repeats.py', 'fixes.py', 'four_exp.py'): shutil.copy(f, OUT)
    summary = dict(name=NAME, groups=GROUPS, seeds=SEEDS, quick=QUICK, tag=TAG, episodes=EPISODES, n=N, finished=done,
                   python=platform.python_version(), torch=torch.__version__, hours=round((time.time() - T0) / 3600, 2),
                   checks={s: json.loads((seed_dir(s) / 'checks.json').read_text()) for s in done})
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    shutil.make_archive(str(ROOT / f'{NAME}_results'), 'zip', OUT)
    print(json.dumps(summary, indent=1))
    if len(done) < len(SEEDS): print('NOT FINISHED: add this output as an input and run again.')
    """)
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False, "language": "python",
                   "sourceType": "notebook", "dataSources": []}})
    nbf.validate(nb)
    nbf.write(nb, here / f"{name}.ipynb")


for p, s in PARTS.items():
    for k in KINDS:
        build(p, k, s)
print("built 6 notebooks")
