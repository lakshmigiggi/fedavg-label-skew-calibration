"""Protocol v4 Section 4, Block D2: covariate clients and the v3 90/10 calibration hold-out. Run once, after the freeze
and before any D2 run.

Clients (no outcome used to define them): client = 2 * age5 + bmi2, i.e. ten clients = five age groups x BMI below /
at-or-above the training-split median (subgroups_v4.py; protocol v4.1 Section 4, clarifications 1-2: imputed BMI equals
the median and falls in the upper half). Ages and BMI are decoded from X_train with the saved preprocessor parameters.

Hold-out: the v3 rule (v3/make_v3_partitions.holdout_split, copied unchanged): per client and class, rows permuted once
with rng = Generator(PCG64(SeedSequence([3000090, COV_CODE, seed]))), the first round_half_up(10% / 5% / 1%) form the
calibration set / CAL5 / CAL1 (nested), the training portion keeps partition order. One hold-out per D2 seed, key
SeedSequence([3000090, 40, seed]) (protocol v4.1 Section 4; clarification 4).

Record (results_v4/partitions/partition_record.json), written BEFORE any training, counts only: the decoder
parameters and group rules; for each client its size, positives and prevalence; for each seed's hold-out the training-
portion / calibration counts, g_a(All), tau (size-weighted SD of client log-odds prevalence, Corollary A.3) and the
implied LA shift delta_LA = -g_a(All); the same three quantities for the whole clients (before the hold-out).
Reads X_train and y_train only (never the validation or test split). Refuses to overwrite.
--dry-run ROOT: synthetic project tree outside the project root."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import importlib.util
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)
sg = core.load_module('subgroups_v4')
rc = core.rc

SEEDS = list(range(502, 693, 10))                     # protocol v4 Section 6 (20 seeds)
HOLDOUT_DOMAIN = 3_000_090                            # v3 hold-out key domain
COV_CODE = 40                                         # key code for the covariate partition (clarification 4)
FRACTIONS = {'cal': 0.10, 'cal5': 0.05, 'cal1': 0.01}
N_CLIENTS = 10


def round_half_up(x):
    return int(np.floor(x + 0.5))


def holdout_split(client_indices, y, seed, code=COV_CODE):
    """v3/make_v3_partitions.holdout_split with the key code as a parameter (logic unchanged)."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([HOLDOUT_DOMAIN, code, seed])))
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
        assert np.array_equal(np.sort(np.concatenate([tr[c], cal[c]])), np.sort(clients[c])), 'train + cal != client'
        assert len(np.intersect1d(tr[c], cal[c])) == 0, 'train and cal overlap'
        assert np.isin(c5[c], cal[c]).all() and np.isin(c1[c], c5[c]).all(), 'subsets not nested'
        assert int(y[tr[c]].sum()) > 0, f'client {c}: no positive left in training portion'
    assert np.array_equal(np.sort(np.concatenate(tr + cal)), np.arange(n_train)), 'cell does not cover the split'


def tau(n, pos):
    """Size-weighted SD of client log-odds prevalence (p clipped as for g_a)."""
    n = np.asarray(n, np.float64)
    p = np.clip(np.asarray(pos, np.float64) / n, rc.CLIP, 1 - rc.CLIP)
    lo = np.log(p / (1 - p))
    w = n / n.sum()
    m = float((w * lo).sum())
    return float(np.sqrt((w * (lo - m) ** 2).sum()))


def shift_summary(n, pos):
    return {'g_a_All': rc.g_a_all(n, pos), 'tau': tau(n, pos), 'delta_LA': rc.la_delta(n, pos),
            'pi_All': rc.pi_all(n, pos)}


def build_clients(dec, X_train):
    rules = sg.training_rules(dec, X_train)
    lab = sg.labels(dec, X_train, rules)['client']
    clients = [np.flatnonzero(lab == c).astype(np.int64) for c in range(N_CLIENTS)]
    return rules, clients


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    out = P['parts']
    rec_file = out / 'partition_record.json'
    if rec_file.exists() or (out / 'holdout').exists() or (out / 'covariate_partition.npz').exists():
        print(f'REFUSED: {out} already holds v4 partitions'); return 2
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'make_v4_covariate_partition.py', gate)
    dec = sg.Decoder(P['preprocessor'], P['metadata'])
    with np.load(P['data'], allow_pickle=False) as d:            # training split only
        X_train = d['X_train']
        y = d['y_train'].astype(np.int64).reshape(-1)
    n_train = len(y)
    rules, clients = build_clients(dec, X_train)
    gate(all(len(c) > 0 for c in clients) and sum(len(c) for c in clients) == n_train,
         f'ten covariate clients cover the training split ({n_train:,} rows), none empty')
    out.mkdir(parents=True)
    pfile = out / 'covariate_partition.npz'
    np.savez_compressed(pfile, **{f'client_{c}_indices': clients[c] for c in range(N_CLIENTS)})
    n_full = [len(c) for c in clients]
    pos_full = [int(y[c].sum()) for c in clients]
    rec = {'protocol': 'v4', 'block': 'D2', 'dry_run': P['dry_run'], 'written_IST': None,
           'script': 'make_v4_covariate_partition.py', 'script_sha256': me, 'protocol_sha256': frz['protocol_sha256'],
           'data_file': str(P['data']), 'data_sha256': core.sha256(P['data']),
           'preprocessor_sha256': core.sha256(P['preprocessor']), 'metadata_sha256': core.sha256(P['metadata']),
           'clarification_log_sha256': core.sha256(P['clarif']),
           'reads': 'X_train (age, BMI decoded) and y_train (hold-out stratification and the counts below) only',
           'decoder': dec.params, 'rules': rules,
           'client_definition': 'client = 2 * age5 + bmi2 (age5 group 0..4; bmi2 0 = below median, 1 = at or above)',
           'holdout_rule': {'domain': HOLDOUT_DOMAIN, 'code': COV_CODE, 'fractions': FRACTIONS,
                            'rounding': 'floor(x + 0.5) per client and class', 'key': 'SeedSequence([domain, code, seed])',
                            'per_seed': True},
           'partition_file': pfile.name, 'partition_sha256': core.sha256(pfile),
           'clients': [{'client': c, 'age5_range': rules['age5'][c // 2], 'bmi2': c % 2, 'n': n_full[c],
                        'pos': pos_full[c], 'prevalence': pos_full[c] / n_full[c]} for c in range(N_CLIENTS)],
           'whole_clients': shift_summary(n_full, pos_full), 'seeds': {}}
    (out / 'holdout').mkdir()
    for s in SEEDS:
        split = holdout_split(clients, y, s)
        check_cell(clients, split, y, n_train)
        tr, cal, c5, c1 = split
        hfile = out / 'holdout' / f'holdout_seed{s}.npz'
        arrays = {}
        for c in range(N_CLIENTS):
            arrays[f'client_{c}_train_indices'] = tr[c]
            arrays[f'client_{c}_cal_indices'] = cal[c]
            arrays[f'client_{c}_cal5_indices'] = c5[c]
            arrays[f'client_{c}_cal1_indices'] = c1[c]
        np.savez_compressed(hfile, **arrays)
        cl = [{'client': c, **{f'{k}_n': int(len(v[c])) for k, v in (('train', tr), ('cal', cal), ('cal5', c5), ('cal1', c1))},
               **{f'{k}_pos': int(y[v[c]].sum()) for k, v in (('train', tr), ('cal', cal), ('cal5', c5), ('cal1', c1))}}
              for c in range(N_CLIENTS)]
        rec['seeds'][str(s)] = {'holdout_seed_key': [HOLDOUT_DOMAIN, COV_CODE, s], 'holdout_file': f'holdout/{hfile.name}',
                                'holdout_sha256': core.sha256(hfile), 'clients': cl,
                                **shift_summary([x['train_n'] for x in cl], [x['train_pos'] for x in cl])}
        print(f'seed {s}: g_a(All) {rec["seeds"][str(s)]["g_a_All"]:+.4f}, tau {rec["seeds"][str(s)]["tau"]:.4f}', flush=True)
    rec['written_IST'] = core.now_ist()
    rec['checks'] = gate.checks
    rec_file.write_text(json.dumps(rec, indent=1))
    print('clients (n, prevalence):', [(x['n'], round(x['prevalence'], 4)) for x in rec['clients']])
    print('whole clients:', rec['whole_clients'])
    print(f'record: {rec_file}  sha256={core.sha256(rec_file)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
