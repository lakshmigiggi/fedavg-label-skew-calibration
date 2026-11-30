"""Resume the alpha 0.2 part of the confirmatory batch (G-C2) after the 2026-10-17 unexpected shutdown.

Why: run_confirmatory_batch.py has no resume by design (it refuses an alpha whose output root exists). The alpha 0.2 roots
exist, with 9 complete runs and 1 partial run (control seed 132, stopped at round 33 by a Kernel-Power 41 shutdown).
This separate script does NOT modify the driver; it IMPORTS it and reuses its command builder (identical commands),
its sha256 and G-C1 hash-listing functions, and its fixed arguments.

Planned runs (alpha 0.2 only, in this order): control 132, then outage/control for seeds 142, 152, 162  (7 runs).

PREFLIGHT (all must pass, else nothing runs; default is a DRY RUN that prints the plan and changes nothing)
  1. run_fedavg_control_v8.py sha256 equals the driver's frozen value.
  2. Partition npz, partition_info json and schedule json for seeds 132-162 at alpha 0.2 match the G-C1 listing.
  3. The 9 already-finished alpha 0.2 runs (outage 92-132, control 92-122) are complete (summary.json, round_probs.npz,
     history.csv with 60 rounds); they are never touched.
  4. Target folders of the 7 planned runs do not exist, EXCEPT control seed 132, which must be the known partial run
     (no summary.json, fewer than 60 history rows). With --execute it is MOVED (never deleted) to
       results_alpha\\_gc2_incomplete\\control_a0.2_seed_132_shutdown_2026-10-17   (that target must not exist).
  5. The log directory does not exist (created exclusively; one log per run, mode 'x').
RUNTIME: runs sequentially, stops at the first non-zero exit code, never retries, never deletes or overwrites.
A zero exit code is not validation: run the pair verifier (G-C3) afterwards.
"""
import argparse
import csv
import importlib.util
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = '0.2'
PLAN = [('control', 132)] + [(arm, s) for s in (142, 152, 162) for arm in ('outage', 'control')]
DONE = [('outage', s) for s in (92, 102, 112, 122, 132)] + [('control', s) for s in (92, 102, 112, 122)]
PARTIAL = ('control', 132)
QUARANTINE_NAME = 'control_a0.2_seed_132_shutdown_2026-10-17'


def load_driver():
    spec = importlib.util.spec_from_file_location('_gc2_driver', os.path.join(HERE, 'run_confirmatory_batch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def history_rows(seed_dir):
    h = os.path.join(seed_dir, 'standard', 'history.csv')
    if not os.path.exists(h):
        return 0
    with open(h, newline='', encoding='utf-8') as f:
        return sum(1 for _ in csv.DictReader(f))


def complete(seed_dir):
    st = os.path.join(seed_dir, 'standard')
    return (os.path.exists(os.path.join(st, 'summary.json')) and os.path.exists(os.path.join(st, 'round_probs.npz'))
            and history_rows(seed_dir) == 60)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--brfss-dir', required=True)
    ap.add_argument('--gc1-hashes', required=True)
    ap.add_argument('--log-dir', required=True, help='must NOT exist')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args(argv)
    d = load_driver()
    ns = SimpleNamespace(brfss_dir=a.brfss_dir, alphas=[ALPHA], seeds=sorted({s for _, s in PLAN} | {s for _, s in DONE}),
                         arms=['outage', 'control'], python=a.python)
    by_key = {(r['arm'], r['seed']): r for r in d.build(ns)}
    runs = [by_key[k] for k in PLAN]
    problems = []
    run_script = os.path.join(a.brfss_dir, 'run_fedavg_control_v8.py')
    if d.sha256(run_script) != d.RUN_SCRIPT_SHA:
        problems.append(f'{run_script}: sha256 differs from the frozen value')
    gc1 = d.load_gc1(a.gc1_hashes)
    for s in sorted({s for _, s in PLAN}):
        for n in d.names(ALPHA, s):
            p = os.path.join(a.brfss_dir, 'results_alpha_confirm', f'a{ALPHA}', n)
            if not os.path.exists(p):
                problems.append(f'missing {p}')
            elif (f'a{ALPHA}', n) not in gc1 or d.sha256(p).upper() != gc1[(f'a{ALPHA}', n)]:
                problems.append(f'{p}: not matching the G-C1 listing')
    for k in DONE:
        sd = os.path.join(by_key[k]['root'], f'seed_{k[1]}')
        if not complete(sd):
            problems.append(f'expected complete run is not complete: {sd}')
    quarantine_from = os.path.join(by_key[PARTIAL]['root'], f'seed_{PARTIAL[1]}')
    quarantine_dir = os.path.join(a.brfss_dir, 'results_alpha', '_gc2_incomplete')
    quarantine_to = os.path.join(quarantine_dir, QUARANTINE_NAME)
    move_needed = False
    for r in runs:
        sd = os.path.join(r['root'], f'seed_{r["seed"]}')
        if (r['arm'], r['seed']) == PARTIAL and os.path.exists(sd):
            if complete(sd) or os.path.exists(os.path.join(sd, 'standard', 'summary.json')):
                problems.append(f'{sd} looks complete; refusing to move it')
            elif os.path.exists(quarantine_to):
                problems.append(f'quarantine target already exists: {quarantine_to}')
            else:
                move_needed = True
        elif os.path.exists(sd):
            problems.append(f'target folder already exists: {sd}')
        bad = [t for t in r['cmd'] if t in d.FORBIDDEN]
        if bad:
            problems.append(f'forbidden option {bad}')
    if os.path.exists(a.log_dir):
        problems.append(f'log directory already exists: {a.log_dir}')
    print(f'{len(runs)} runs planned (alpha {ALPHA}); preflight problems: {len(problems)}')
    for p in sorted(set(problems)):
        print('  PROBLEM', p)
    if problems:
        return 2
    if move_needed:
        print(f'partial run (history rows {history_rows(quarantine_from)}/60) will be MOVED, not deleted:\n'
              f'  {quarantine_from}\n  -> {quarantine_to}')
    for i, r in enumerate(runs, 1):
        print(f'[{i}/{len(runs)}] {r["arm"]:7s} alpha {ALPHA} seed {r["seed"]}: ' + ' '.join(r['cmd']))
    if not a.execute:
        print('DRY RUN: nothing moved, created or launched.')
        return 0
    os.makedirs(a.log_dir, exist_ok=False)
    if move_needed:
        os.makedirs(quarantine_dir, exist_ok=True)
        shutil.move(quarantine_from, quarantine_to)
        with open(os.path.join(a.log_dir, 'quarantine.log'), 'x', encoding='utf-8') as f:
            f.write(f'MOVED {quarantine_from} -> {quarantine_to}\n')
        print(f'moved partial run to {quarantine_to}', flush=True)
    for i, r in enumerate(runs, 1):
        log = os.path.join(a.log_dir, f'{r["arm"]}_a{ALPHA}_seed{r["seed"]}.log')
        print(f'[{i}/{len(runs)}] launching {r["arm"]} alpha {ALPHA} seed {r["seed"]}', flush=True)
        with open(log, 'x', encoding='utf-8') as f:
            f.write('COMMAND ' + ' '.join(r['cmd']) + '\n')
            f.flush()
            rc = subprocess.call(r['cmd'], stdout=f, stderr=subprocess.STDOUT)
            f.write(f'\nEXIT CODE {rc}\n')
        print(f'    exit code {rc} (log {log})', flush=True)
        if rc != 0:
            print('STOPPED at the first failure; nothing was retried or deleted.')
            return 1
    print('ALL 7 RESUMED RUNS EXITED 0. This is not validation: run the pair verifier (G-C3) next.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
