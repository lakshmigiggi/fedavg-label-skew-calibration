"""Protocol v3 Block C1 batch driver: 3 alphas x 20 seeds = 60 runs of train_C1.py, 4 at a time, 1 torch thread each.

Before launch it refuses unless: the protocol file matches v3_freeze_record.json; every script and input hash equals
results_v3/C1/C1_prelaunch_record.json; the computer is on AC power. While running it keeps the computer awake
(SetThreadExecutionState). For every run it records the SHA-256 of train_C1.py and of that run's inputs (data, E,
model, Dirichlet partition, hold-out file) immediately before and after the run, the AC-power state at start and end,
wall time, exit code and per-run log; all input hashes are also recorded at batch start and end.
Writes run_log.json (refuses to overwrite), logs/a<alpha>_seed<seed>.log and progress.jsonl (no outcome values).
train_C1.py is never called with --smoke-test from here.
--dry-run ROOT (pre-freeze dry run only): every path below the project root is re-based to ROOT, a synthetic copy of
the layout outside results_v3/, and each job runs `dryrun_v3.py fake-train` (writes synthetic logits in train_C1.py's
output format; trains nothing) instead of train_C1.py. All gates, hash records and logs are exercised unchanged.
run_log.json then records dry_run = true, which analyze_C1.py refuses outside its own --dry-run.
"""
import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # .../brfss_2025/v3
BRFSS = HERE.parent
SCAFFOLD = BRFSS.parents[1]
V2 = BRFSS / 'results_v2'
V3 = BRFSS / 'results_v3'
C1 = V3 / 'C1'
FREEZE = BRFSS / 'v3_freeze_record.json'
PRELAUNCH = C1 / 'C1_prelaunch_record.json'
TRAIN = HERE / 'train_C1.py'
STUB = HERE / 'dryrun_v3.py'
GEN = HERE.parent / 'make_alpha_partitions.py'            # always the real, hash-checked generator
V1_SPLIT_REL = Path('results_alpha') / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz'
SEEDS = list(range(302, 493, 10))
ALPHAS = ['0.2', '0.5', '1']
WORKERS = 4
SCRIPTS = ('make_v3_partitions.py', 'train_C1.py', 'run_C1_batch.py', 'recalibrators.py', 'analyze_C1.py',
           'holm_v3.py', 'write_prelaunch_C1.py', 'write_C1_outputs_record.py', 'dryrun_v3.py')
DRY_RUN = False


def rebase(root):
    """Pre-freeze dry run only: point every project-root path at ROOT (outside the project)."""
    global BRFSS, V2, V3, C1, FREEZE, PRELAUNCH, DRY_RUN
    root = Path(root).resolve()
    real = HERE.parent
    if 'results_v3' in root.parts or root == real or real in root.parents:
        raise SystemExit('REFUSED: --dry-run root must be outside the project root')
    BRFSS, V2, V3 = root, root / 'results_v2', root / 'results_v3'
    C1 = V3 / 'C1'
    FREEZE, PRELAUNCH = BRFSS / 'v3_freeze_record.json', C1 / 'C1_prelaunch_record.json'
    DRY_RUN = True
IST = timezone(timedelta(hours=5, minutes=30))
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte), ('BatteryLifePercent', ctypes.c_ubyte),
                ('SystemStatusFlag', ctypes.c_ubyte), ('BatteryLifeTime', ctypes.c_ulong),
                ('BatteryFullLifeTime', ctypes.c_ulong)]


def on_ac_power():
    s = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {1: True, 0: False}.get(s.ACLineStatus)          # 255 = unknown -> None


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def run_input_paths(alpha, seed):
    part = V3 / 'partitions'
    return {'brfss_processed.npz': BRFSS / 'results_validation' / 'brfss_processed.npz',
            'E_2023_processed.npz': V2 / 'data' / 'E_2023_processed.npz', 'model.py': SCAFFOLD / 'src' / 'model.py',
            'partition': part / 'dirichlet' / f'a{float(alpha):g}' / f'brfss_client_partitions_seed{seed}.npz',
            'holdout': part / 'holdout' / f'a{alpha}' / f'holdout_seed{seed}.npz'}


def input_paths():
    d = {'brfss_processed.npz': BRFSS / 'results_validation' / 'brfss_processed.npz',
         'E_2023_processed.npz': V2 / 'data' / 'E_2023_processed.npz', 'model.py': SCAFFOLD / 'src' / 'model.py',
         'make_alpha_partitions.py': GEN,
         'partition_record.json': V3 / 'partitions' / 'partition_record.json',
         'v1_labels_and_split.npz': BRFSS / V1_SPLIT_REL,
         'clarification_log.md': BRFSS / 'clarification_log.md'}
    for a in ALPHAS:
        for s in SEEDS:
            r = run_input_paths(a, s)
            d[f'dirichlet a{a}/seed{s}'] = r['partition']
            d[f'holdout a{a}/seed{s}'] = r['holdout']
            dd = V3 / 'partitions' / 'dirichlet' / f'a{float(a):g}'
            d[f'partition_info a{a}/seed{s}'] = dd / f'partition_info_seed{s}.json'      # kept, hashed, not used
            d[f'schedule a{a}/seed{s}'] = dd / f'schedule_seed{s}_highest_prevalence_k4_r21-40.json'
    return d


def inputs():
    return {k: sha256(p) for k, p in input_paths().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    if ap.parse_args().dry_run is not None:
        rebase(ap.parse_args().dry_run)
    out = C1 / 'run_log.json'
    if out.exists() or (C1 / 'logs').exists() or (C1 / 'runs').exists():
        print('REFUSED: run_log.json, logs/ or runs/ exists'); return 2
    frz = json.loads(FREEZE.read_text(encoding='utf-8'))
    pre = json.loads(PRELAUNCH.read_text(encoding='utf-8'))
    ins = inputs()
    problems = []
    if sha256(BRFSS / frz['protocol_file']) != frz['sha256'] or pre['protocol_sha256'] != frz['sha256']:
        problems.append('protocol file does not match v3_freeze_record.json / pre-launch record')
    problems += [f'{k} differs from pre-launch record' for k in SCRIPTS if pre['scripts'].get(k) != sha256(HERE / k)]
    problems += [f'input {k} differs from pre-launch record' for k, v in ins.items() if pre['inputs'].get(k) != v]
    if set(pre['inputs']) != set(ins):
        problems.append('pre-launch input list differs from the driver input list')
    ac = on_ac_power()
    if ac is not True:
        problems.append(f'not on AC power (ACLineStatus -> {ac}); runs are never started on battery')
    if problems:
        print('REFUSED:', problems); return 3
    C1.mkdir(parents=True, exist_ok=True)
    (C1 / 'logs').mkdir(exist_ok=False)
    awake = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    meta = {'started': now(), 'python': sys.executable, 'workers': WORKERS, 'torch_threads_per_run': 1,
            'keep_awake_SetThreadExecutionState_prev': int(awake), 'keep_awake_set': bool(awake),
            'ac_power_at_start': ac, 'input_sha256': ins, 'driver_sha256': sha256(Path(__file__)),
            'train_script_sha256_at_start': sha256(TRAIN), 'smoke': {'rounds': None, 'jobs': None},
            'smoke_test_flag_used': False, 'dry_run': DRY_RUN}
    print(json.dumps({k: v for k, v in meta.items() if k != 'input_sha256'}, indent=1), flush=True)
    jobs = [(a, s) for s in SEEDS for a in ALPHAS]              # seed-major
    lock = threading.Lock()

    def run_one(job):
        alpha, seed = job
        log = C1 / 'logs' / f'a{alpha}_seed{seed}.log'
        paths = run_input_paths(alpha, seed)
        rec = {'alpha': alpha, 'seed': seed, 'start': now(), 'ac_power_at_start': on_ac_power(),
               'script_sha256_before': sha256(TRAIN), 'inputs_sha256_before': {k: sha256(p) for k, p in paths.items()}}
        cmd = [sys.executable, '-I', str(TRAIN), '--alpha', alpha, '--seed', str(seed), '--threads', '1',
               '--partition-root', str(V3 / 'partitions'), '--out-root', str(C1 / 'runs')]
        if DRY_RUN:                                         # synthetic stand-in for train_C1.py; trains nothing
            cmd = [sys.executable, '-I', str(STUB), 'fake-train', '--alpha', alpha, '--seed', str(seed),
                   '--root', str(BRFSS)]
        t0 = time.perf_counter()
        with open(log, 'x', encoding='utf-8') as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        rec.update({'end': now(), 'wall_seconds': round(time.perf_counter() - t0, 1), 'exit_code': rc,
                    'ac_power_at_end': on_ac_power(), 'script_sha256_after': sha256(TRAIN),
                    'inputs_sha256_after': {k: sha256(p) for k, p in paths.items()}, 'log': str(log.relative_to(C1))})
        rec['script_unchanged'] = rec['script_sha256_before'] == rec['script_sha256_after'] == meta['train_script_sha256_at_start']
        rec['inputs_unchanged'] = rec['inputs_sha256_before'] == rec['inputs_sha256_after']
        with lock:
            with open(C1 / 'progress.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
        print(f"{rec['end']}  a{alpha} seed {seed}: exit {rc}, {rec['wall_seconds']} s, script unchanged="
              f"{rec['script_unchanged']}, inputs unchanged={rec['inputs_unchanged']}, AC={rec['ac_power_at_end']}",
              flush=True)
        return rec

    try:
        with ThreadPoolExecutor(WORKERS) as ex:
            runs = list(ex.map(run_one, jobs))
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    meta.update({'finished': now(), 'runs': runs, 'n_runs': len(runs),
                 'all_exit_zero': all(r['exit_code'] == 0 for r in runs),
                 'all_script_unchanged': all(r['script_unchanged'] for r in runs),
                 'all_run_inputs_unchanged': all(r['inputs_unchanged'] for r in runs),
                 'ac_power_throughout': all(r['ac_power_at_start'] and r['ac_power_at_end'] for r in runs),
                 'input_sha256_at_end': inputs()})
    meta['inputs_unchanged'] = meta['input_sha256'] == meta['input_sha256_at_end'] and meta['all_run_inputs_unchanged']
    out.write_text(json.dumps(meta, indent=1))
    print(f"ALL DONE: n={len(runs)} exit0={meta['all_exit_zero']} script_unchanged={meta['all_script_unchanged']} "
          f"inputs_unchanged={meta['inputs_unchanged']} ac_power_throughout={meta['ac_power_throughout']}", flush=True)
    return 0 if meta['all_exit_zero'] else 1


if __name__ == '__main__':
    sys.exit(main())
