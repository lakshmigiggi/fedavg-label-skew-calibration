"""Protocol v4 Block D2 batch driver: 20 seeds (502..692) of train_D2.py, 4 at a time, 1 torch thread each.

Adapted from v3/run_C1_batch.py (same gates and logs). Before launch it refuses unless: the protocol matches
v4_freeze_record.json; every v4 script and every input hash equals results_v4/D2/D2_prelaunch_record.json; the computer
is on AC power. While running it keeps the computer awake (SetThreadExecutionState). For every run it records the
SHA-256 of train_D2.py and of that run's inputs before and after the run, AC power at start and end, wall time, exit
code and per-run log; all input hashes are also recorded at batch start and end.
Writes run_log.json (refuses to overwrite), logs/seed<seed>.log and progress.jsonl (no outcome values).
train_D2.py is never called with --smoke-test from here.
--dry-run ROOT (pre-freeze dry run only): synthetic project tree outside the project; each job runs
`dryrun_v4.py fake-train` (synthetic logits in train_D2.py's format; trains nothing). run_log.json records dry_run.
"""
import argparse
import ctypes
import importlib.util
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)

SEEDS = list(range(502, 693, 10))
WORKERS = 4
TRAIN = HERE / 'train_D2.py'
STUB = HERE / 'dryrun_v4.py'
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte), ('BatteryLifePercent', ctypes.c_ubyte),
                ('SystemStatusFlag', ctypes.c_ubyte), ('BatteryLifeTime', ctypes.c_ulong),
                ('BatteryFullLifeTime', ctypes.c_ulong)]


def on_ac_power():
    s = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {1: True, 0: False}.get(s.ACLineStatus)


def run_input_paths(P, seed):
    return {'brfss_processed.npz': P['data'], 'E_2023_processed.npz': P['E'], 'model.py': P['model'],
            'partition': P['parts'] / 'covariate_partition.npz',
            'holdout': P['parts'] / 'holdout' / f'holdout_seed{seed}.npz'}


def input_paths(P):
    d = {'brfss_processed.npz': P['data'], 'E_2023_processed.npz': P['E'], 'model.py': P['model'],
         'preprocessor.joblib': P['preprocessor'], 'metadata.json': P['metadata'],
         'partition_record.json': P['parts'] / 'partition_record.json',
         'covariate_partition.npz': P['parts'] / 'covariate_partition.npz',
         'v1_labels_and_split.npz': P['v1_split'], 'clarification_log_v4.md': P['clarif'],
         'check_proposition.py': P['check_prop']}
    for s in SEEDS:
        d[f'holdout seed{s}'] = P['parts'] / 'holdout' / f'holdout_seed{s}.npz'
    return d


def inputs(P):
    return {k: core.sha256(p) for k, p in input_paths(P).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    D2 = P['D2']
    out = D2 / 'run_log.json'
    if out.exists() or (D2 / 'logs').exists() or (D2 / 'runs').exists():
        print('REFUSED: run_log.json, logs/ or runs/ exists'); return 2
    frz = json.loads(P['freeze'].read_text(encoding='utf-8'))
    pre = json.loads((D2 / 'D2_prelaunch_record.json').read_text(encoding='utf-8'))
    ins = inputs(P)
    problems = []
    if core.sha256(P['root'] / frz['protocol_file']) != frz['protocol_sha256'] or pre['protocol_sha256'] != frz['protocol_sha256']:
        problems.append('protocol file does not match v4_freeze_record.json / pre-launch record')
    problems += [f'{k} differs from pre-launch record' for k in core.V4_SCRIPTS if pre['scripts'].get(k) != core.sha256(HERE / k)]
    problems += [f'input {k} differs from pre-launch record' for k, v in ins.items() if pre['inputs'].get(k) != v]
    if set(pre['inputs']) != set(ins):
        problems.append('pre-launch input list differs from the driver input list')
    if bool(pre.get('dry_run')) != P['dry_run'] or bool(frz.get('dry_run')) != P['dry_run']:
        problems.append('dry-run flags of the freeze / pre-launch records do not match this mode')
    ac = on_ac_power()
    if ac is not True:
        problems.append(f'not on AC power (ACLineStatus -> {ac}); runs are never started on battery')
    if problems:
        print('REFUSED:', problems); return 3
    (D2 / 'logs').mkdir(parents=True, exist_ok=False)
    awake = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    meta = {'started': core.now_ist(), 'python': sys.executable, 'workers': WORKERS, 'torch_threads_per_run': 1,
            'keep_awake_SetThreadExecutionState_prev': int(awake), 'keep_awake_set': bool(awake),
            'ac_power_at_start': ac, 'input_sha256': ins, 'driver_sha256': core.sha256(Path(__file__)),
            'train_script_sha256_at_start': core.sha256(TRAIN), 'smoke_test_flag_used': False, 'dry_run': P['dry_run']}
    print(json.dumps({k: v for k, v in meta.items() if k != 'input_sha256'}, indent=1), flush=True)
    lock = threading.Lock()

    def run_one(seed):
        log = D2 / 'logs' / f'seed{seed}.log'
        paths = run_input_paths(P, seed)
        rec = {'seed': seed, 'start': core.now_ist(), 'ac_power_at_start': on_ac_power(),
               'script_sha256_before': core.sha256(TRAIN), 'inputs_sha256_before': {k: core.sha256(p) for k, p in paths.items()}}
        cmd = [sys.executable, '-I', str(TRAIN), '--seed', str(seed), '--threads', '1']
        if P['dry_run']:
            cmd = [sys.executable, '-I', str(STUB), 'fake-train', '--seed', str(seed), '--root', str(P['root'])]
        t0 = time.perf_counter()
        with open(log, 'x', encoding='utf-8') as f:
            rc_ = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        rec.update({'end': core.now_ist(), 'wall_seconds': round(time.perf_counter() - t0, 1), 'exit_code': rc_,
                    'ac_power_at_end': on_ac_power(), 'script_sha256_after': core.sha256(TRAIN),
                    'inputs_sha256_after': {k: core.sha256(p) for k, p in paths.items()}, 'log': str(log.relative_to(D2))})
        rec['script_unchanged'] = rec['script_sha256_before'] == rec['script_sha256_after'] == meta['train_script_sha256_at_start']
        rec['inputs_unchanged'] = rec['inputs_sha256_before'] == rec['inputs_sha256_after']
        with lock:
            with open(D2 / 'progress.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
        print(f"{rec['end']}  seed {seed}: exit {rc_}, {rec['wall_seconds']} s, script unchanged={rec['script_unchanged']}, "
              f"inputs unchanged={rec['inputs_unchanged']}, AC={rec['ac_power_at_end']}", flush=True)
        return rec

    try:
        with ThreadPoolExecutor(WORKERS) as ex:
            runs = list(ex.map(run_one, SEEDS))
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    meta.update({'finished': core.now_ist(), 'runs': runs, 'n_runs': len(runs),
                 'all_exit_zero': all(r['exit_code'] == 0 for r in runs),
                 'all_script_unchanged': all(r['script_unchanged'] for r in runs),
                 'all_run_inputs_unchanged': all(r['inputs_unchanged'] for r in runs),
                 'ac_power_throughout': all(r['ac_power_at_start'] and r['ac_power_at_end'] for r in runs),
                 'input_sha256_at_end': inputs(P)})
    meta['inputs_unchanged'] = meta['input_sha256'] == meta['input_sha256_at_end'] and meta['all_run_inputs_unchanged']
    out.write_text(json.dumps(meta, indent=1))
    print(f"ALL DONE: n={len(runs)} exit0={meta['all_exit_zero']} script_unchanged={meta['all_script_unchanged']} "
          f"inputs_unchanged={meta['inputs_unchanged']} ac_power_throughout={meta['ac_power_throughout']}", flush=True)
    return 0 if meta['all_exit_zero'] else 1


if __name__ == '__main__':
    sys.exit(main())
