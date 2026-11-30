"""Addendum A3 batch driver: 2 arms x 8 seeds = 16 runs of train_centralized_A3.py (1 torch thread each, fixed).
Records input SHA-256s once, and the training script's SHA-256 immediately before and after every run, wall time,
exit code and the stdout/stderr log path. Writes run_log.json (refuses to overwrite) and logs/<arm>_seed<seed>.log."""
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
SCAFFOLD = BRFSS.parents[1]
TRAIN = HERE / 'train_centralized_A3.py'
SEEDS = [92, 102, 112, 122, 132, 142, 152, 162]
ARMS = ['C1', 'C2']
WORKERS = 4
IST = timezone(timedelta(hours=5, minutes=30))
INPUTS = {
    'addendum_A3_centralized_baseline.md': Path(r'F:\Research_work2\cbm_v10\addendum_A3_centralized_baseline.md'),
    'src/model.py': SCAFFOLD / 'src' / 'model.py',
    'results_validation/brfss_processed.npz': BRFSS / 'results_validation' / 'brfss_processed.npz',
    'results_validation/preprocessor.joblib': BRFSS / 'results_validation' / 'preprocessor.joblib',
    'results_validation/metadata.json': BRFSS / 'results_validation' / 'metadata.json',
    'labels_and_split.npz (runs_v8_confirm_control/a0.2/seed_92/standard)':
        BRFSS / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz',
    'run_fedavg_control_v8.py (reference, not executed)': BRFSS / 'run_fedavg_control_v8.py',
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def run_one(arm, seed):
    log = HERE / 'logs' / f'{arm}_seed{seed}.log'
    rec = {'arm': arm, 'seed': seed, 'script_sha256_before': sha256(TRAIN), 'start': now()}
    t0 = time.perf_counter()
    with open(log, 'x', encoding='utf-8') as f:
        rc = subprocess.call([sys.executable, '-I', str(TRAIN), '--arm', arm, '--seed', str(seed), '--threads', '1'],
                             stdout=f, stderr=subprocess.STDOUT)
    rec.update({'end': now(), 'wall_seconds': round(time.perf_counter() - t0, 1), 'exit_code': rc,
                'script_sha256_after': sha256(TRAIN), 'log': str(log.relative_to(HERE))})
    rec['script_unchanged'] = rec['script_sha256_before'] == rec['script_sha256_after']
    print(f"{rec['end']}  {arm} seed {seed}: exit {rc}, {rec['wall_seconds']} s, script unchanged={rec['script_unchanged']}",
          flush=True)
    return rec


def main():
    out = HERE / 'run_log.json'
    if out.exists():
        print('REFUSED: run_log.json exists'); return 2
    (HERE / 'logs').mkdir(exist_ok=False)
    meta = {'started': now(), 'python': sys.executable, 'workers': WORKERS, 'torch_threads_per_run': 1,
            'input_sha256': {k: sha256(p) for k, p in INPUTS.items()},
            'driver_sha256': sha256(Path(__file__)), 'train_script_sha256_at_start': sha256(TRAIN)}
    print(json.dumps(meta, indent=1), flush=True)
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    with ThreadPoolExecutor(WORKERS) as ex:
        runs = list(ex.map(lambda j: run_one(*j), jobs))
    meta.update({'finished': now(), 'runs': runs,
                 'all_exit_zero': all(r['exit_code'] == 0 for r in runs),
                 'all_script_unchanged': all(r['script_unchanged'] for r in runs),
                 'input_sha256_at_end': {k: sha256(p) for k, p in INPUTS.items()}})
    meta['inputs_unchanged'] = meta['input_sha256'] == meta['input_sha256_at_end']
    out.write_text(json.dumps(meta, indent=1))
    print(f"ALL DONE: exit0={meta['all_exit_zero']} script_unchanged={meta['all_script_unchanged']} "
          f"inputs_unchanged={meta['inputs_unchanged']}", flush=True)
    return 0 if meta['all_exit_zero'] else 1


if __name__ == '__main__':
    sys.exit(main())
