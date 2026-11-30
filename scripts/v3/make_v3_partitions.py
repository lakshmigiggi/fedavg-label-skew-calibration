"""Protocol v3, Section 3: Dirichlet client partitions (v1 procedure, unchanged) + per-client 90/10 stratified hold-out.

Step 1 - Dirichlet partitions. The v1 generator brfss_2025/make_alpha_partitions.py is run UNCHANGED as a subprocess
  (its SHA-256 must equal the value recorded before v2, 1a681d3d...ab799) for every (alpha, seed):
      make_alpha_partitions.py --alpha <a> --seeds <s> --out-dir <out>/dirichlet
  It reads y_train only and writes <out>/dirichlet/a<a>/brfss_client_partitions_seed<s>.npz plus its usual
  partition_info_seed<s>.json and outage-schedule JSON; protocol v3.1 Section 3: these are kept and hashed in the
  record, and never used (v3 has no outage).
Step 2 - Calibration hold-out, per cell (alpha, seed), one generator per cell:
      rng = Generator(PCG64(SeedSequence([HOLDOUT_DOMAIN, ALPHA_CODE[alpha], seed])))
  For each client c = 0..9 in order, and within it each class y = 0 then y = 1: the client's rows of that class (in
  partition-file order) are permuted once with rng; the first round_half_up(0.10 * n_cy) form the calibration set,
  the first round_half_up(0.05 * n_cy) form CAL5 and the first round_half_up(0.01 * n_cy) form CAL1 (so CAL1 is in CAL5
  is in CAL10). The training portion is the client's remaining rows, in partition-file order.
  Writes <out>/holdout/a<a>/holdout_seed<s>.npz with client_<c>_train_indices, client_<c>_cal_indices,
  client_<c>_cal5_indices, client_<c>_cal1_indices (indices into the training split; each calibration array sorted
  ascending).
Record: <out>/partition_record.json - per cell: generator hash, hold-out seed key, file SHA-256s, and for every client
  its size and positives in total / training portion / calibration set / CAL5 / CAL1.
Reads training labels (y_train) only. Never the validation or test split. Refuses to overwrite anything.
--dry-run ROOT (pre-freeze dry run only): ROOT is a synthetic copy of the project-root layout outside results_v3/;
  the data file is ROOT/results_validation/brfss_processed.npz and the default output ROOT/results_v3/partitions.
  The generator is always the real, hash-checked make_alpha_partitions.py.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                 # .../brfss_2025/v3
BRFSS = HERE.parent
GEN = BRFSS / 'make_alpha_partitions.py'
GEN_SHA256 = '1a681d3d6f19067b44646d305569d8b5bf1910e30456224d431a6aced53ab799'   # B2_prelaunch_record.json
DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
SEEDS = list(range(302, 493, 10))                      # protocol v3 Section 3 (20 seeds)
ALPHAS = ['0.2', '0.5', '1']
ALPHA_CODE = {'0.2': 2, '0.5': 5, '1': 10}
HOLDOUT_DOMAIN = 3_000_090                             # fixed constant for the v3 hold-out generator key
FRACTIONS = {'cal': 0.10, 'cal5': 0.05, 'cal1': 0.01}
N_CLIENTS = 10
IST = timezone(timedelta(hours=5, minutes=30))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def round_half_up(x):
    return int(np.floor(x + 0.5))


def holdout_split(client_indices, y, alpha, seed):
    """Returns ([train_c], [cal_c], [cal5_c], [cal1_c]) for the clients of one cell. Pure function of its inputs."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([HOLDOUT_DOMAIN, ALPHA_CODE[alpha], seed])))
    out = {'train': [], 'cal': [], 'cal5': [], 'cal1': []}
    for idx in client_indices:
        idx = np.asarray(idx, dtype=np.int64)
        sel = {k: [] for k in FRACTIONS}
        for cls in (0, 1):
            rows = idx[y[idx] == cls]
            perm = rng.permutation(rows)
            for k, f in FRACTIONS.items():
                sel[k].append(perm[:round_half_up(f * len(rows))])
        cal = np.sort(np.concatenate(sel['cal']))
        out['cal'].append(cal)
        out['cal5'].append(np.sort(np.concatenate(sel['cal5'])))
        out['cal1'].append(np.sort(np.concatenate(sel['cal1'])))
        out['train'].append(idx[~np.isin(idx, cal)])
    return out['train'], out['cal'], out['cal5'], out['cal1']


def check_cell(clients, split, y, n_train):
    tr, cal, c5, c1 = split
    for c in range(N_CLIENTS):
        full = np.sort(clients[c])
        assert np.array_equal(np.sort(np.concatenate([tr[c], cal[c]])), full), 'train + cal != client'
        assert len(np.intersect1d(tr[c], cal[c])) == 0, 'train and cal overlap'
        assert np.isin(c5[c], cal[c]).all() and np.isin(c1[c], c5[c]).all(), 'subsets not nested'
        assert int(y[tr[c]].sum()) > 0, f'client {c}: no positive left in training portion'
    allrows = np.concatenate(tr + cal)
    assert np.array_equal(np.sort(allrows), np.arange(n_train)), 'cell does not cover the training split exactly'


def generator_side_files(dirichlet_dir, alpha, seed):
    """The extra files the unchanged generator writes for one cell (kept, hashed, not used)."""
    d = dirichlet_dir / f'a{float(alpha):g}'
    return {'partition_info': d / f'partition_info_seed{seed}.json',
            'schedule': d / f'schedule_seed{seed}_highest_prevalence_k4_r21-40.json'}


def main():
    global DATA_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=None, help='default: <root>/results_v3/partitions')
    ap.add_argument('--alphas', nargs='+', default=ALPHAS, choices=ALPHAS)
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    root = BRFSS
    if a.dry_run is not None:
        root = a.dry_run.resolve()
        if 'results_v3' in root.parts or root == BRFSS or BRFSS in root.parents:
            print('REFUSED: --dry-run root must be outside the project root'); return 2
        DATA_FILE = root / 'results_validation' / 'brfss_processed.npz'
    out = a.out_dir or (root / 'results_v3' / 'partitions')
    rec_file = out / 'partition_record.json'
    if rec_file.exists() or (out / 'holdout').exists() or (out / 'dirichlet').exists():
        print(f'REFUSED: {out} already holds v3 partitions'); return 2
    gsha = sha256(GEN)
    if gsha != GEN_SHA256:
        print(f'REFUSED: make_alpha_partitions.py SHA-256 {gsha} differs from the recorded {GEN_SHA256}'); return 3
    with np.load(DATA_FILE, allow_pickle=False) as d:
        y = d['y_train'].astype(np.int64).reshape(-1)
    n_train = len(y)
    rec = {'protocol': 'v3', 'dry_run': a.dry_run is not None, 'written_IST': None, 'script': Path(__file__).name, 'script_sha256': sha256(Path(__file__)),
           'generator': str(GEN), 'generator_sha256': gsha, 'data_file': str(DATA_FILE), 'data_sha256': sha256(DATA_FILE),
           'reads': 'y_train only', 'holdout_rule': {'domain': HOLDOUT_DOMAIN, 'alpha_code': ALPHA_CODE,
                                                     'fractions': FRACTIONS, 'rounding': 'floor(x + 0.5) per client and class',
                                                     'key': 'SeedSequence([domain, alpha_code, seed])'},
           'cells': {}}
    for al in a.alphas:
        for s in a.seeds:
            cmd = [sys.executable, '-I', str(GEN), '--alpha', al, '--seeds', str(s), '--out-dir', str(out / 'dirichlet'),
                   '--data-dir', str(DATA_FILE.parent)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout, r.stderr); return 4
            pfile = out / 'dirichlet' / f'a{float(al):g}' / f'brfss_client_partitions_seed{s}.npz'
            with np.load(pfile, allow_pickle=False) as d:
                clients = [d[f'client_{i}_indices'].copy() for i in range(N_CLIENTS)]
            split = holdout_split(clients, y, al, s)
            check_cell(clients, split, y, n_train)
            tr, cal, c5, c1 = split
            hdir = out / 'holdout' / f'a{al}'
            hdir.mkdir(parents=True, exist_ok=True)
            hfile = hdir / f'holdout_seed{s}.npz'
            if hfile.exists():
                print(f'REFUSED: {hfile} exists'); return 2
            arrays = {}
            for c in range(N_CLIENTS):
                arrays[f'client_{c}_train_indices'] = tr[c]
                arrays[f'client_{c}_cal_indices'] = cal[c]
                arrays[f'client_{c}_cal5_indices'] = c5[c]
                arrays[f'client_{c}_cal1_indices'] = c1[c]
            np.savez_compressed(hfile, **arrays)
            cl = []
            for c in range(N_CLIENTS):
                cl.append({'client': c, 'n': int(len(clients[c])), 'pos': int(y[clients[c]].sum()),
                           **{f'{k}_n': int(len(v[c])) for k, v in (('train', tr), ('cal', cal), ('cal5', c5), ('cal1', c1))},
                           **{f'{k}_pos': int(y[v[c]].sum()) for k, v in (('train', tr), ('cal', cal), ('cal5', c5), ('cal1', c1))}})
            side = generator_side_files(out / 'dirichlet', al, s)
            if not all(p.exists() for p in side.values()):
                print(f'FAILED: generator side files missing for a{al} seed {s}'); return 4
            rec['cells'][f'a{al}/seed{s}'] = {
                'alpha': al, 'seed': s, 'holdout_seed_key': [HOLDOUT_DOMAIN, ALPHA_CODE[al], s],
                'dirichlet_file': str(pfile.relative_to(out)), 'dirichlet_sha256': sha256(pfile),
                **{f'{k}_file': str(p.relative_to(out)) for k, p in side.items()},
                **{f'{k}_sha256': sha256(p) for k, p in side.items()},
                'schedule_used': False,
                'holdout_file': str(hfile.relative_to(out)), 'holdout_sha256': sha256(hfile),
                'generator_stdout': r.stdout.strip(), 'clients': cl,
                'totals': {k: int(sum(x[f'{k}_n'] for x in cl)) for k in ('train', 'cal', 'cal5', 'cal1')}}
            t = rec['cells'][f'a{al}/seed{s}']['totals']
            print(f'a{al} seed {s}: train {t["train"]}, cal {t["cal"]}, cal5 {t["cal5"]}, cal1 {t["cal1"]}', flush=True)
    rec['written_IST'] = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')
    rec_file.write_text(json.dumps(rec, indent=1))
    print(f'record: {rec_file}  sha256={sha256(rec_file)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
