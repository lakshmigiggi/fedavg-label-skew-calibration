"""Protocol v2.1 Block B4 batch driver: 24 federated LR runs (3 alpha x 8 seeds) + 8 pooled LR runs = 32 runs of
train_B4.py, 4 at a time, 1 torch thread each.
Before launch: refuses unless protocol_v2.md matches v2_freeze_record.json and every script/input hash (including the 24
B2 Dirichlet partition files) equals B4_prelaunch_record.json. Records the training script hash immediately before and
after every run, wall time, exit code, per-run log; input hashes at start and end. Keeps the computer awake
(SetThreadExecutionState) while running. Writes run_log.json (refuses to overwrite), logs/<job>.log and progress.jsonl
(no outcome values). --smoke-rounds/--smoke-jobs/--work-dir are for the pre-launch dry run only."""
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

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
BRFSS = V2.parent
CBM = Path(r'F:\Research_work2\cbm_v10')
TRAIN = HERE / 'train_B4.py'
SEEDS = [202, 212, 222, 232, 242, 252, 262, 272]
ALPHAS = ['0.2', '0.5', '1']
WORKERS = 4
IST = timezone(timedelta(hours=5, minutes=30))
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def inputs():
    d = {'protocol_v2.md': CBM / 'protocol_v2.md', 'v2_freeze_record.json': CBM / 'v2_freeze_record.json',
         'brfss_processed.npz': BRFSS / 'results_validation' / 'brfss_processed.npz',
         'E_2023_processed.npz': V2 / 'data' / 'E_2023_processed.npz',
         'analyze_B4.py': HERE / 'analyze_B4.py', 'B4_prelaunch_record.json': HERE / 'B4_prelaunch_record.json'}
    for al in ALPHAS:
        for s in SEEDS:
            d[f'partition a{al}/seed{s}'] = V2 / 'partitions' / f'a{al}' / f'brfss_client_partitions_seed{s}.npz'
    return {k: sha256(p) for k, p in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', type=Path, default=HERE)
    ap.add_argument('--smoke-rounds', type=int, default=None)
    ap.add_argument('--smoke-jobs', type=int, default=None)
    a = ap.parse_args()
    wd = a.work_dir
    out = wd / 'run_log.json'
    if out.exists():
        print('REFUSED: run_log.json exists'); return 2
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    pre = json.loads((HERE / 'B4_prelaunch_record.json').read_text())
    ins = inputs()
    problems = []
    if ins['protocol_v2.md'] != frz['sha256']:
        problems.append('protocol_v2.md does not match v2_freeze_record.json')
    for k, v in (('train_B4.py', sha256(TRAIN)), ('analyze_B4.py', ins['analyze_B4.py']),
                 ('run_B4_batch.py', sha256(Path(__file__))), ('brfss_processed.npz', ins['brfss_processed.npz']),
                 ('E_2023_processed.npz', ins['E_2023_processed.npz'])):
        if pre[k] != v:
            problems.append(f'{k} differs from pre-launch record')
    for al in ALPHAS:
        for s in SEEDS:
            if pre['partitions'][f'a{al}/seed{s}'] != ins[f'partition a{al}/seed{s}']:
                problems.append(f'partition a{al}/seed{s} differs from pre-launch record')
    if problems:
        print('REFUSED:', problems); return 3
    (wd / 'logs').mkdir(parents=True, exist_ok=False)
    awake = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    meta = {'started': now(), 'python': sys.executable, 'workers': WORKERS, 'torch_threads_per_run': 1,
            'keep_awake_SetThreadExecutionState_prev': int(awake), 'input_sha256': ins,
            'driver_sha256': sha256(Path(__file__)), 'train_script_sha256_at_start': sha256(TRAIN),
            'smoke': {'rounds': a.smoke_rounds, 'jobs': a.smoke_jobs}}
    print(json.dumps({k: v for k, v in meta.items() if k != 'input_sha256'}, indent=1), flush=True)
    jobs = []
    for s in SEEDS:                                   # seed-major: pooled, then the three alphas
        jobs.append(('pooled', None, s))
        jobs += [('fed', al, s) for al in ALPHAS]
    jobs = jobs[:a.smoke_jobs]
    lock = threading.Lock()

    def run_one(job):
        mode, al, seed = job
        name = f'pooled_seed{seed}' if mode == 'pooled' else f'fed_a{al}_seed{seed}'
        log = wd / 'logs' / f'{name}.log'
        rec = {'mode': mode, 'alpha': al, 'seed': seed, 'script_sha256_before': sha256(TRAIN), 'start': now()}
        cmd = [sys.executable, '-I', str(TRAIN), '--mode', mode, '--seed', str(seed), '--threads', '1',
               '--out-root', str(wd / 'runs')]
        if mode == 'fed':
            cmd += ['--alpha', al]
        if a.smoke_rounds:
            cmd += ['--rounds', str(a.smoke_rounds)]
        t0 = time.perf_counter()
        with open(log, 'x', encoding='utf-8') as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        rec.update({'end': now(), 'wall_seconds': round(time.perf_counter() - t0, 1), 'exit_code': rc,
                    'script_sha256_after': sha256(TRAIN), 'log': str(log.relative_to(wd))})
        rec['script_unchanged'] = rec['script_sha256_before'] == rec['script_sha256_after']
        with lock:
            with open(wd / 'progress.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
        print(f"{rec['end']}  {name}: exit {rc}, {rec['wall_seconds']} s, script unchanged={rec['script_unchanged']}",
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
                 'input_sha256_at_end': inputs()})
    meta['inputs_unchanged'] = meta['input_sha256'] == meta['input_sha256_at_end']
    out.write_text(json.dumps(meta, indent=1))
    print(f"ALL DONE: n={len(runs)} exit0={meta['all_exit_zero']} script_unchanged={meta['all_script_unchanged']} "
          f"inputs_unchanged={meta['inputs_unchanged']}", flush=True)
    return 0 if meta['all_exit_zero'] else 1


if __name__ == '__main__':
    sys.exit(main())
