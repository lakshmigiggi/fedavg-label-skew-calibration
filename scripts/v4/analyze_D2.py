"""Protocol v4 Block D2 analysis (Section 5). Written and hashed before any D2 run; executed ONCE, after all 20 runs
exit 0.

Corrections: all eight v3 methods (RAW, LA, FIR, FPS, FTS, MMT, FIR-5, FIR-1), fitted at every round r = 41..60 exactly
as v3 (core_v4.fit_round = v3 code; LA and MMT's target from training-portion counts; FIR/FPS/FTS on calibration sets).
Hypotheses (seed = unit, n = 20; per-run quantities averaged over rounds 41..60; primary set EVAL, sensitivity E):
  H7  Q_c = mean_r (|C_LA(r)| - |C_RAW(r)|).  Success: mean Q_c > 0, t-interval lower limit > 0, Holm p <= 0.05.
  H8  M_c = mean_r (|C_LA(r)| - |C_MMT(r)|).  Success: mean M_c > 0, t-interval lower limit > 0, Holm p <= 0.05.
  Exact two-sided sign-flip tests over 2^20; t-based 95% intervals; unadjusted here, Holm in holm_v4.py.
  Failed fits (as v3.1): H7 uses no fitted recalibrator; if MMT fails in any round of any run, H8 is not evaluable,
  counts as not met, and enters Holm with p = 1. Descriptives: failed fit -> NaN for that method and run, excluded,
  count reported. No re-fitting.
Descriptive (EVAL and E): RAW offset and interval; delta_req / delta_LA per run (delta_req = mean over rounds of the
  shift that brings the mean prediction to the set's prevalence); offsets, |offsets|, ECE, Brier, calibration slope,
  net benefit at 0.10/0.20/0.30 (and 0.05-0.40), top-decile offset, AUROC (checked against RAW) for all eight methods;
  per client: offset after RAW, LA and MMT on the evaluation rows of that client's covariate cell (age5 x bmi2 decoded
  from the features with the partition record's rules; protocol v4.1 Section 5, clarification 6).
Refuses unless the freeze, pre-launch and run_log gates pass. Refuses if analysis/ exists. Reads run outputs, y_train,
y_val (EVAL selection), E labels, X_val / X_E features (client cells only). Never the test split. Fits nothing on E/EVAL.
--dry-run ROOT (pre-freeze dry run only)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)
sg = core.load_module('subgroups_v4')
rc = core.rc

SEEDS = list(range(502, 693, 10))
N_CLIENTS = 10
METHODS = core.METHODS
FITTED = core.FITTED


def hypotheses(Qc, Mc, n_mmt_failed_fits=0, n_mmt_failed_runs=0):
    """H7 and H8 from seed values (n = 20). Unadjusted p; Holm in holm_v4.py."""
    h7 = core.describe(Qc, with_p=True)
    h7['unadjusted_criteria'] = {'mean_gt_0': bool(h7['mean'] > 0), 't_lo_gt_0': bool(h7['t_lo'] > 0)}
    fails = {'n_failed_MMT_fits': int(n_mmt_failed_fits), 'n_runs_with_failed_MMT': int(n_mmt_failed_runs)}
    if n_mmt_failed_fits > 0:
        h8 = {'evaluable': False, 'status': 'not evaluable (treated as not met)', **fails, 'signflip_p': None,
              'unadjusted_criteria': None}
        return h7, h8
    h8 = {'evaluable': True, **fails, **core.describe(Mc, with_p=True)}
    h8['unadjusted_criteria'] = {'mean_gt_0': bool(h8['mean'] > 0), 't_lo_gt_0': bool(h8['t_lo'] > 0)}
    return h7, h8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    D2 = P['D2']
    OUT = D2 / 'analysis'
    if OUT.exists():
        print('REFUSED: analysis/ exists (the D2 analysis is executed once)'); return 2
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'analyze_D2.py', gate)
    pre = json.loads((D2 / 'D2_prelaunch_record.json').read_text(encoding='utf-8'))
    gate(pre['scripts']['analyze_D2.py'] == me and pre['protocol_sha256'] == frz['protocol_sha256']
         and bool(pre.get('dry_run')) == P['dry_run'], 'pre-launch record: same analysis script, protocol and mode')
    log = json.loads((D2 / 'run_log.json').read_text(encoding='utf-8'))
    gate(log['n_runs'] == 20 and sorted(r['seed'] for r in log['runs']) == SEEDS, 'run_log: 20 runs, every seed once')
    gate(log['all_exit_zero'] and all(r['exit_code'] == 0 for r in log['runs']), 'run_log: all 20 runs exit code 0')
    gate(log['all_script_unchanged'] and log['inputs_unchanged'] and all(r['inputs_unchanged'] for r in log['runs']),
         'run_log: training script and inputs unchanged before/after every run and across the batch')
    gate(log['train_script_sha256_at_start'] == pre['scripts']['train_D2.py']
         and log['driver_sha256'] == pre['scripts']['run_D2_batch.py'], 'run_log: train and driver hashes = pre-launch')
    gate(not log.get('smoke_test_flag_used', False) and log['input_sha256'] == pre['inputs']
         and bool(log.get('dry_run')) == P['dry_run'], 'run_log: no smoke test; batch inputs = pre-launch; mode agrees')

    with np.load(P['data'], allow_pickle=False) as d:
        y_val = d['y_val'].astype(np.float64).reshape(-1)
        y_train = d['y_train'].astype(np.float64).reshape(-1)
        X_val = d['X_val']
    with np.load(P['E'], allow_pickle=False) as d:
        y_E = d['y_E'].astype(np.float64).reshape(-1)
        X_E = d['X_E']
    ev = core.ev_index(y_val)
    with np.load(P['v1_split'], allow_pickle=False) as z:
        gate(np.array_equal(z['ev_idx'], ev), 'EVAL half re-derived (rng 20251014) equals protocol-v1 ev_idx')
    prec = json.loads((P['parts'] / 'partition_record.json').read_text())
    dec = sg.Decoder(P['preprocessor'], P['metadata'])
    gate(dec.params == prec['decoder'], 'decoder parameters equal the partition record')
    cells = {'EVAL': sg.labels(dec, X_val[ev], prec['rules'])['client'], 'E': sg.labels(dec, X_E, prec['rules'])['client']}
    eval_sets = {'EVAL': y_val[ev], 'E': y_E}
    groups = {k: (cells[k], list(range(N_CLIENTS))) for k in eval_sets}
    del X_val, X_E

    runs = {}
    for s in SEEDS:
        tag = f'seed {s}'
        rd = D2 / 'runs' / f'seed_{s}'
        cfg = json.loads((rd / 'config.json').read_text())
        cell = prec['seeds'][str(s)]
        gate(not cfg['smoke_test'] and cfg['rounds'] == 60 and cfg['saved_rounds'] == [41, 60] and cfg['torch_threads'] == 1
             and not cfg['test_data_loaded'] and cfg['inputs_unchanged'] and cfg['sha256_start'] == cfg['sha256_end']
             and bool(cfg.get('dry_run_stub', False)) == P['dry_run'],
             f'{tag}: full run, 1 thread, no test, inputs unchanged, {"dry-run stub" if P["dry_run"] else "real training"} output')
        gate(cfg['sha256_start']['train_D2.py'] == pre['scripts']['train_D2.py']
             and cfg['sha256_start']['brfss_processed.npz'] == pre['inputs']['brfss_processed.npz']
             and cfg['sha256_start']['E_2023_processed.npz'] == pre['inputs']['E_2023_processed.npz']
             and cfg['sha256_start']['model.py'] == pre['inputs']['model.py']
             and cfg['sha256_start']['partition'] == prec['partition_sha256'] == pre['inputs']['covariate_partition.npz']
             and cfg['sha256_start']['holdout'] == cell['holdout_sha256'] == pre['inputs'][f'holdout seed{s}'],
             f'{tag}: script, data, E, model, partition and hold-out hashes equal the records')
        with np.load(P['parts'] / cell['holdout_file'], allow_pickle=False) as h:
            tr = [h[f'client_{c}_train_indices'] for c in range(N_CLIENTS)]
            cal = [h[f'client_{c}_cal_indices'] for c in range(N_CLIENTS)]
            c5 = [h[f'client_{c}_cal5_indices'] for c in range(N_CLIENTS)]
            c1 = [h[f'client_{c}_cal1_indices'] for c in range(N_CLIENTS)]
        sub_pos = {'cal5': [np.searchsorted(cal[c], c5[c]) for c in range(N_CLIENTS)],
                   'cal1': [np.searchsorted(cal[c], c1[c]) for c in range(N_CLIENTS)]}
        gate(all(np.array_equal(cal[c][sub_pos[k][c]], (c5 if k == 'cal5' else c1)[c])
                 for k in sub_pos for c in range(N_CLIENTS)), f'{tag}: CAL5 and CAL1 located inside the calibration sets')
        train_n = [len(t) for t in tr]
        train_pos = [int(y_train[t].sum()) for t in tr]
        gate(train_n == cfg['train_portion_sizes'] and train_pos == cfg['train_portion_positives']
             and train_n == [x['train_n'] for x in cell['clients']], f'{tag}: training-portion counts reproduce')
        with np.load(rd / 'round_logits.npz', allow_pickle=False) as z:
            L = {'cal': z['logits_cal'], 'train': z['logits_train'], 'E': z['logits_E'], 'EVAL': z['logits_val'][:, ev],
                 'cal_offsets': z['cal_offsets'], 'train_offsets': z['train_offsets']}
            rounds, cal_index, train_index = z['rounds'], z['cal_index'], z['train_index']
        gate(np.array_equal(rounds, np.arange(41, 61)) and L['cal'].shape == (20, len(cal_index))
             and L['train'].shape == (20, len(train_index)) and L['E'].shape == (20, len(y_E))
             and L['EVAL'].shape == (20, len(ev)) and all(np.isfinite(L[k]).all() for k in ('cal', 'train', 'E', 'EVAL'))
             and np.array_equal(cal_index, np.concatenate(cal)) and np.array_equal(train_index, np.concatenate(tr)),
             f'{tag}: rounds 41-60 of finite logits on calibration sets, training portions, E and EVAL')
        runs[s] = core.analyze_run(L, y_train[cal_index], sub_pos, train_n, train_pos, eval_sets, groups=groups)
        for r in runs[s]['per_round']:
            for sname in eval_sets:
                for m in METHODS:
                    d = r['metrics'][sname][m]
                    r['metrics'][sname][m] = (None if d is None else {k: v for k, v in d.items() if k != 'nb'}
                                              | {f'nb_{t:.2f}': d['nb'][t] for t in core.NB_REPORT})
        print(f'{tag}: analysed', flush=True)
        del L
    write_outputs(P, runs, eval_sets, me, frz, gate, y_train, prec)
    return 0


def write_outputs(P, runs, eval_sets, me, frz, gate, y_train, prec):
    OUT = P['D2'] / 'analysis'
    fail_fits = {m: int(sum(r['n_failed_rounds'][m] for r in runs.values())) for m in FITTED}
    fail_runs = {m: int(sum(r['n_failed_rounds'][m] > 0 for r in runs.values())) for m in FITTED}
    sv = lambda sname, key: np.array([runs[s]['window'][sname][key] for s in SEEDS])
    H = {k: hypotheses(sv(k, ('LA-RAW', 'paired')), sv(k, ('LA-MMT', 'paired')), fail_fits['MMT'], fail_runs['MMT'])
         for k in eval_sets}
    keys = [(m, met) for m in METHODS for met in ('offset', 'abs_offset', 'ece', 'brier', 'cal_slope', 'top_decile_offset', 'auroc')]
    keys += [(m, f'nb_{t:.2f}') for m in METHODS for t in core.THRESHOLDS]
    keys += [(m, 'max_abs_auroc_diff_vs_RAW') for m in core.AUROC_CHECKED]
    keys += [('LA-RAW', 'paired'), ('LA-MMT', 'paired'), ('LA-FIR', 'paired'), ('RAW', 'delta_req'),
             ('RAW', 'delta_req_over_delta_LA')]
    keys += [(m, f'group_offset_{c}') for m in ('RAW', 'LA', 'MMT') for c in range(N_CLIENTS)]
    rows = []
    for sname in eval_sets:
        for key in keys:
            v = sv(sname, key)
            rows.append({'set': sname, 'method': key[0], 'quantity': key[1], 'role': 'descriptive',
                         'n_runs_failed_fit': int((~np.isfinite(v)).sum()), **core.describe(v, exclude_nonfinite=True)})
    run_rows = []
    for s, r in runs.items():
        row = {'seed': s, 'g_a_all_train': r['g_a'], 'delta_LA': r['delta_LA'], 'pi_All_train': r['pi_All_train'],
               **{f'delta_{k}_mean': r[f'delta_{k}'] for k in ('FIR', 'FIR-5', 'FIR-1', 'MMT')},
               **{f'n_failed_rounds_{m}': r['n_failed_rounds'][m] for m in FITTED}}
        for sname in eval_sets:
            row[f'{sname}_Qc'] = r['window'][sname][('LA-RAW', 'paired')]
            row[f'{sname}_Mc'] = r['window'][sname][('LA-MMT', 'paired')]
            row[f'{sname}_delta_req'] = r['window'][sname][('RAW', 'delta_req')]
            row[f'{sname}_delta_req_over_delta_LA'] = r['window'][sname][('RAW', 'delta_req_over_delta_LA')]
            for m in METHODS:
                row[f'{sname}_offset_{m}'] = r['window'][sname][(m, 'offset')]
        run_rows.append(row)
    per_client = []
    for sname, y in eval_sets.items():
        for c in range(N_CLIENTS):
            for m in ('RAW', 'LA', 'MMT'):
                v = sv(sname, (m, f'group_offset_{c}'))
                per_client.append({'set': sname, 'client': c, 'method': m, **core.describe(v, exclude_nonfinite=True)})
    OUT.mkdir(parents=True)
    flds = ['set', 'method', 'quantity', 'role', 'n_runs_failed_fit', 'n', 'n_excluded', 'mean', 'sd', 't_lo', 't_hi',
            'n_neg', 'n_pos', 'min', 'max', 'signflip_p', 'note']
    core.write_csv(OUT / 'D2_results.csv', rows, flds)
    core.write_csv(OUT / 'D2_per_run.csv', run_rows)
    core.write_csv(OUT / 'D2_per_client_offsets.csv', per_client,
                   ['set', 'client', 'method', 'n', 'n_excluded', 'mean', 'sd', 't_lo', 't_hi', 'n_neg', 'n_pos', 'min', 'max', 'note'])
    import csv
    with open(OUT / 'D2_per_round.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        mets = ['offset', 'ece', 'brier', 'cal_slope', 'top_decile_offset', 'auroc'] + [f'nb_{t:.2f}' for t in core.NB_REPORT]
        w.writerow(['seed', 'set', 'round', 'method'] + mets + ['delta_req'])
        for s, r in runs.items():
            for i, pr in enumerate(r['per_round']):
                for sname in eval_sets:
                    for m in METHODS:
                        d = pr['metrics'][sname][m]
                        w.writerow([s, sname, 41 + i, m] + ([repr(float(d[k])) for k in mets] if d else ['nan'] * len(mets))
                                   + [repr(pr['delta_req'][sname])])
    with open(OUT / 'D2_fits_per_round.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'round', 'method', 'parameters_or_failure'])
        for s, r in runs.items():
            for i, fit in enumerate(r['fits']):
                for m, v in fit.items():
                    if m != 'round_index':
                        w.writerow([s, 41 + i, m, json.dumps(v)])
    res = {'script': 'analyze_D2.py', 'script_sha256': me, 'core_sha256': core.sha256(HERE / 'core_v4.py'),
           'recalibrators_sha256': core.sha256(HERE / 'recalibrators.py'), 'run_at': core.now_ist(),
           'protocol_file': frz['protocol_file'], 'protocol_sha256': frz['protocol_sha256'], 'dry_run': P['dry_run'],
           'checks_passed': gate.n_pass, 'checks': gate.checks,
           'H7_primary_EVAL': H['EVAL'][0], 'H8_primary_EVAL': H['EVAL'][1],
           'sensitivity_E': {'H7': H['E'][0], 'H8': H['E'][1]},
           'note': 'p values are unadjusted; success requires Holm-adjusted p <= 0.05 (holm_v4.py).',
           'failed_fits': {'rule': 'v4 Section 5 / v3.1: MMT failure in any run -> H8 not evaluable (not met; p = 1 in Holm); '
                                   'descriptives exclude failed fits (count reported); no re-fitting',
                           'n_failed_round_fits_by_method': fail_fits, 'n_runs_with_a_failed_fit_by_method': fail_runs},
           'partition_whole_clients': prec['whole_clients'],
           'correlations': {f'delta_req vs delta_LA, {k} (20 runs)': core.pearson(sv(k, ('RAW', 'delta_req')),
                                                                                   [runs[s]['delta_LA'] for s in SEEDS])
                            for k in eval_sets},
           'prevalence': {'training_2025_all_rows': float(y_train.mean()),
                          **{k: float(v.mean()) for k, v in eval_sets.items()}}}
    (OUT / 'D2_H7_H8_and_decision.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != 'checks'}, indent=1))


if __name__ == '__main__':
    sys.exit(main())
