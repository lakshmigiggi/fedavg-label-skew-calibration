"""Confirmatory batch driver (protocol claude/protocol_confirmatory_v1_2026-10-17.md, gate G-C2).

It does NOT train anything itself: it only builds and (with --execute) launches the 48 calls of the frozen, unchanged
run_fedavg_control_v8.py, one outage run and one control run per alpha x seed, in this order:
    for alpha in alphas: for seed in seeds: outage, then control      (pairs finish together)
DEFAULT IS A DRY RUN: preflight checks + the exact commands are printed; nothing is created or run.
--execute is required to launch, and the researcher's written G-C2 approval is required before it is used.

PREFLIGHT (every check must pass, else nothing runs)
  1. run_fedavg_control_v8.py exists and its sha256 equals the frozen value (67b92509...).
  2. For every alpha x seed: partition npz, partition_info json and schedule json exist and their sha256 equals the G-C1
     listing (--gc1-hashes, the researcher-supplied gc1_hashes_full file). Any difference stops the batch.
  3. Output roots  <brfss>\\results_alpha\\runs_v8_confirm_outage\\a<alpha>  and  ...runs_v8_confirm_control\\a<alpha>  do
     NOT exist (the run script deletes files and overwrites config.json inside a seed folder; it has no overwrite guard).
     Consequence: no resume. If a batch stops midway, the roots exist and a new batch is refused; what to do next is the
     researcher's decision (this driver never deletes, moves or overwrites anything).
  4. The log directory does not exist (created exclusively; every log opened with mode 'x').
RUNTIME: each call is run with the current working directory, relative paths exactly like the existing runs, stops at the
first non-zero exit code, never retries, never passes --force/--legacy-rng/--count-drift-sigma != 0 or any test option.
Exit code of the driver is 0 only if every launched run exited 0. A zero exit code is NOT evidence that a run is valid:
the pair verifier (gate G-C3) decides that.
"""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

RUN_SCRIPT_SHA = '67b9250980fa9a9aebb0a9ebe72b283bde9685d9b6ff23252b88b7a1419a58e9'
ALPHAS = ('0.2', '0.5', '1')
SEEDS = (92, 102, 112, 122, 132, 142, 152, 162)
FIXED_ARGS = ['--mode', 'standard', '--no-test', '--log-corrections', '--heldout-eval', '--save-round-arrays',
              '--rounds', '60', '--local-epochs', '3', '--batch-size', '128', '--lr', '0.001', '--optimizer', 'adam',
              '--freeze-round', '20', '--count-drift-sigma', '0']
FORBIDDEN = ('--force', '--legacy-rng', '--test')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def load_gc1(path):
    out = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line:
            continue
        h, p = line.split('  ', 1)
        parts = PureWindowsPath(p).parts
        out[(parts[-2], parts[-1])] = h.upper()
    return out


def names(alpha, seed):
    return (f'brfss_client_partitions_seed{seed}.npz', f'partition_info_seed{seed}.json',
            f'schedule_seed{seed}_highest_prevalence_k4_r21-40.json')


def build(a):
    brfss = a.brfss_dir
    runs = []
    for al in a.alphas:
        for sd in a.seeds:
            part_n, _, sched_n = names(al, sd)
            part = os.path.join(brfss, 'results_alpha_confirm', f'a{al}', part_n)
            sched = os.path.join(brfss, 'results_alpha_confirm', f'a{al}', sched_n)
            for arm in a.arms:
                root = os.path.join(brfss, 'results_alpha', f'runs_v8_confirm_{arm}', f'a{al}')
                cmd = [a.python, os.path.join(brfss, 'run_fedavg_control_v8.py'), *FIXED_ARGS, '--seed', str(sd),
                       '--partition-file', part, '--out-root', root]
                if arm == 'outage':
                    cmd += ['--schedule-file', sched]
                runs.append({'alpha': al, 'seed': sd, 'arm': arm, 'cmd': cmd, 'root': root})
    return runs


def preflight(a, runs):
    problems = []
    run_script = os.path.join(a.brfss_dir, 'run_fedavg_control_v8.py')
    if not os.path.exists(run_script):
        problems.append(f'missing {run_script}')
    elif sha256(run_script) != a.expect_run_sha:
        problems.append(f'{run_script}: sha256 {sha256(run_script)} != frozen {a.expect_run_sha}')
    gc1 = load_gc1(a.gc1_hashes)
    for al in a.alphas:
        for sd in a.seeds:
            for n in names(al, sd):
                p = os.path.join(a.brfss_dir, 'results_alpha_confirm', f'a{al}', n)
                if not os.path.exists(p):
                    problems.append(f'missing {p}')
                elif (f'a{al}', n) not in gc1:
                    problems.append(f'{p}: not in the G-C1 hash listing')
                elif sha256(p).upper() != gc1[(f'a{al}', n)]:
                    problems.append(f'{p}: sha256 differs from the G-C1 listing')
    for r in runs:
        if os.path.exists(r['root']):
            problems.append(f'output root already exists: {r["root"]} (no overwrite, no resume)')
    for r in runs:
        bad = [t for t in r['cmd'] if t in FORBIDDEN]
        if bad:
            problems.append(f'forbidden option in command: {bad}')
    if os.path.exists(a.log_dir):
        problems.append(f'log directory already exists: {a.log_dir}')
    return sorted(set(problems))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--brfss-dir', required=True, help=r'folder holding run_fedavg_control_v8.py, relative to the cwd (phase2_baseline_validation\brfss_2025)')
    ap.add_argument('--gc1-hashes', required=True, help='gc1_hashes_full_2026-10-17.txt')
    ap.add_argument('--log-dir', required=True, help='must NOT exist; one log per run, created exclusively')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--alphas', nargs='+', default=list(ALPHAS))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--arms', nargs='+', default=['outage', 'control'])
    ap.add_argument('--expect-run-sha', default=RUN_SCRIPT_SHA, help=argparse.SUPPRESS)  # tests only
    ap.add_argument('--execute', action='store_true', help='launch the runs (needs the written G-C2 approval)')
    a = ap.parse_args(argv)
    if not set(a.alphas) <= set(ALPHAS) or not set(a.seeds) <= set(SEEDS) or not set(a.arms) <= {'outage', 'control'}:
        sys.exit(f'only alphas {ALPHAS}, seeds {SEEDS}, arms outage/control are allowed')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.alphas)) != len(a.alphas):
        sys.exit('duplicate alpha or seed')
    runs = build(a)
    problems = preflight(a, runs)
    print(f'{len(runs)} runs planned; preflight problems: {len(problems)}')
    for p in problems:
        print('  PROBLEM', p)
    if problems:
        return 2
    for i, r in enumerate(runs, 1):
        print(f'[{i:02d}/{len(runs)}] {r["arm"]:7s} alpha {r["alpha"]:>3s} seed {r["seed"]:>3d}: ' + ' '.join(r['cmd']))
    if not a.execute:
        print('DRY RUN: nothing created, nothing launched. Add --execute only after written G-C2 approval.')
        return 0
    os.makedirs(a.log_dir, exist_ok=False)
    for i, r in enumerate(runs, 1):
        log = os.path.join(a.log_dir, f'{r["arm"]}_a{r["alpha"]}_seed{r["seed"]}.log')
        print(f'[{i:02d}/{len(runs)}] launching {r["arm"]} alpha {r["alpha"]} seed {r["seed"]}', flush=True)
        with open(log, 'x', encoding='utf-8') as f:
            f.write('COMMAND ' + ' '.join(r['cmd']) + '\n')
            f.flush()
            rc = subprocess.call(r['cmd'], stdout=f, stderr=subprocess.STDOUT)
            f.write(f'\nEXIT CODE {rc}\n')
        print(f'    exit code {rc} (log {log})', flush=True)
        if rc != 0:
            print('STOPPED at the first failure; nothing was retried, deleted or moved. Report this to the researcher.')
            return 1
    print('ALL LAUNCHED RUNS EXITED 0. This is not validation: run the pair verifier (G-C3) next.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
