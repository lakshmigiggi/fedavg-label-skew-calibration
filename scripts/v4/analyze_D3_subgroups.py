"""Protocol v4 Section 7, Block D3: subgroup calibration in the saved v3 C1 predictions (descriptive; no training).

Data: results_v3/C1/runs/a<alpha>/seed_<seed>/round_logits.npz (60 runs, rounds 41-60; read only), the v3 hold-out
files (training-portion counts for LA and MMT's target; calibration sets for FIR), y_train, y_val (EVAL = v1 rule,
rng 20251014), E labels, and the subgroup variables decoded from the features of the same rows (row order of
logits_val = X_val, logits_E = X_E; train_C1.py predicts in file order):
  sex (SEXVAR 1 male / 2 female); age band 18-44 / 45-64 / 65-80+; income in three groups (training-split rule,
  subgroups_v4; real data: codes 1-6 '<$50k', code 7 '$50-75k or missing', codes 8-11 '>=$75k'; clarification 3).
  Race / ethnicity are not in the processed features.
Methods RAW, LA, FIR, MMT: the shift each method fitted globally in that round (exactly as v3: core_v4.fit_round),
applied unchanged within subgroups.
Per subgroup, set (EVAL, E), method and round: offset = mean sigmoid(z_m) - mean y; calibration intercept a = MLE of
a in logit P(y) = z_m + a (logistic recalibration with the method's logit as offset; Newton on the score, |mean
sigmoid(z_m + a) - mean y| < 1e-10, at most 50 steps, else NaN and counted); subgroup size and prevalence.
Run value = mean over rounds 41-60; seed value = mean over alpha (v3 convention; clarification 7); seed means with
t-based 95% intervals (n = 20); also per alpha. Descriptive only; no tests.
Gates: own hash = v4 freeze record; v3 run_log complete (60 runs, exit 0, unchanged); each v3 hold-out, the data and E
files equal the v3 pre-launch record. Every logit file read is hashed into the output. Refuses if output/ exists.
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

V3_SEEDS = list(range(302, 493, 10))
ALPHAS = ['0.2', '0.5', '1']
METHODS = ['RAW', 'LA', 'FIR', 'MMT']
VARIABLES = ('sex', 'age3', 'income3')
N_CLIENTS = 10


def cal_intercept(z, y, tol=1e-10, max_it=50):
    """MLE intercept a of logit P(y) = z + a (Newton on sum sigmoid(z + a) - sum y). Returns (a, ok)."""
    z = np.asarray(z, np.float64)
    ybar = float(np.mean(y))
    if not 0 < ybar < 1:
        return float('nan'), False
    a = 0.0
    for _ in range(max_it):
        p = rc.sigmoid(z + a)
        f = p.mean() - ybar
        if abs(f) < tol:
            return a, True
        h = (p * (1 - p)).mean()
        if h <= 0:
            break
        a -= f / h
        if not np.isfinite(a):
            break
    return float('nan'), False


def subgroup_round(z, y, lab, spec):
    out = {}
    for var, (labels, ids) in lab.items():
        for g in ids:
            m = labels == g
            for meth in METHODS:
                zm = core.transform(z[m], spec[meth])
                if zm is None:
                    out[(var, g, meth)] = (float('nan'), float('nan'), False)
                    continue
                a, ok = cal_intercept(zm, y[m])
                out[(var, g, meth)] = (float(rc.sigmoid(zm).mean() - y[m].mean()), a, ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    OUT = P['D3'] / 'output'
    if OUT.exists():
        print('REFUSED: results_v4/D3/output exists (D3 is run once)'); return 2
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'analyze_D3_subgroups.py', gate)
    C1 = P['v3_C1']
    log = json.loads((C1 / 'run_log.json').read_text(encoding='utf-8'))
    pre3 = json.loads((C1 / 'C1_prelaunch_record.json').read_text(encoding='utf-8'))
    gate(log['n_runs'] == 60 and log['all_exit_zero'] and log['all_script_unchanged'] and log['inputs_unchanged']
         and bool(log.get('dry_run', False)) == P['dry_run'],
         'v3 run_log: 60 runs complete, exit 0, scripts and inputs unchanged; mode agrees')
    gate(core.sha256(P['data']) == pre3['inputs']['brfss_processed.npz'] and core.sha256(P['E']) == pre3['inputs']['E_2023_processed.npz'],
         'data and E files equal the v3 pre-launch record')
    dec = sg.Decoder(P['preprocessor'], P['metadata'])
    with np.load(P['data'], allow_pickle=False) as d:
        y_val = d['y_val'].astype(np.float64).reshape(-1)
        y_train = d['y_train'].astype(np.float64).reshape(-1)
        X_val, X_train = d['X_val'], d['X_train']
    with np.load(P['E'], allow_pickle=False) as d:
        y_E = d['y_E'].astype(np.float64).reshape(-1)
        X_E = d['X_E']
    ev = core.ev_index(y_val)
    with np.load(P['v1_split'], allow_pickle=False) as z:
        gate(np.array_equal(z['ev_idx'], ev), 'EVAL half re-derived (rng 20251014) equals protocol-v1 ev_idx')
    rules = sg.training_rules(dec, X_train)
    labs = {'EVAL': sg.labels(dec, X_val[ev], rules), 'E': sg.labels(dec, X_E, rules)}
    del X_val, X_E, X_train
    lab = {s: {v: (labs[s][v], sorted(np.unique(labs[s][v]).tolist())) for v in VARIABLES} for s in labs}
    ys = {'EVAL': y_val[ev], 'E': y_E}
    sizes = {s: {f'{v}={g}': {'n': int((labs[s][v] == g).sum()), 'prevalence': float(ys[s][labs[s][v] == g].mean())}
                 for v in VARIABLES for g in lab[s][v][1]} for s in ys}
    run_vals, logit_hashes, n_intercept_fail, n_fit_fail = {}, {}, 0, {m: 0 for m in ('FIR', 'MMT')}
    for al in ALPHAS:
        for s in V3_SEEDS:
            tag = f'a{al} s{s}'
            hold = P['v3_parts'] / 'holdout' / f'a{al}' / f'holdout_seed{s}.npz'
            gate(core.sha256(hold) == pre3['inputs'][f'holdout a{al}/seed{s}'], f'{tag}: v3 hold-out equals the v3 pre-launch record')
            with np.load(hold, allow_pickle=False) as h:
                tr = [h[f'client_{c}_train_indices'] for c in range(N_CLIENTS)]
                cal = [h[f'client_{c}_cal_indices'] for c in range(N_CLIENTS)]
                c5 = [h[f'client_{c}_cal5_indices'] for c in range(N_CLIENTS)]
                c1 = [h[f'client_{c}_cal1_indices'] for c in range(N_CLIENTS)]
            sub_pos = {'cal5': [np.searchsorted(cal[c], c5[c]) for c in range(N_CLIENTS)],
                       'cal1': [np.searchsorted(cal[c], c1[c]) for c in range(N_CLIENTS)]}
            lf = C1 / 'runs' / f'a{al}' / f'seed_{s}' / 'round_logits.npz'
            logit_hashes[tag] = core.sha256(lf)
            with np.load(lf, allow_pickle=False) as z:
                Lc, Lt, LE, LV = z['logits_cal'], z['logits_train'], z['logits_E'], z['logits_val'][:, ev]
                co, to, ci = z['cal_offsets'], z['train_offsets'], z['cal_index']
            gate(np.array_equal(ci, np.concatenate(cal)) and LE.shape[1] == len(y_E) and LV.shape[1] == len(ev),
                 f'{tag}: logits align with the hold-out, E and EVAL')
            train_n, train_pos = [len(t) for t in tr], [int(y_train[t].sum()) for t in tr]
            d_la, target = rc.la_delta(train_n, train_pos), rc.pi_all(train_n, train_pos)
            acc = {}
            for i in range(Lc.shape[0]):
                spec, _ = core.fit_round(Lc[i].astype(np.float64), y_train[ci], co, sub_pos, Lt[i].astype(np.float64), to,
                                         d_la, target, methods=('FIR', 'MMT'))
                for m in ('FIR', 'MMT'):
                    n_fit_fail[m] += spec[m][0] == 'fail'
                for sname, Z in (('EVAL', LV), ('E', LE)):
                    for k, (off, ai, ok) in subgroup_round(Z[i].astype(np.float64), ys[sname], lab[sname], spec).items():
                        n_intercept_fail += (not ok) and np.isfinite(off)
                        acc.setdefault((sname,) + k, []).append((off, ai))
            run_vals[(al, s)] = {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs])))
                                 for k, vs in acc.items()}
            print(f'{tag}: analysed', flush=True)
    names = sg.group_labels(rules)
    rows = []
    keys = sorted(next(iter(run_vals.values())))
    for key in keys:
        for qi, qname in ((0, 'offset'), (1, 'cal_intercept')):
            for gname, als in (('mean over alpha', ALPHAS),) + tuple((f'alpha={x}', [x]) for x in ALPHAS):
                v = np.array([np.mean([run_vals[(x, s)][key][qi] for x in als]) for s in V3_SEEDS])
                sname, var, g, meth = key
                rows.append({'set': sname, 'variable': var, 'group': g, 'group_label': names[var][g], 'method': meth,
                             'quantity': qname,
                             'alpha_group': gname, 'subgroup_n': sizes[sname][f'{var}={g}']['n'],
                             'subgroup_prevalence': sizes[sname][f'{var}={g}']['prevalence'],
                             **core.describe(v, exclude_nonfinite=True)})
    OUT.mkdir(parents=True)
    core.write_csv(OUT / 'D3_subgroups.csv', rows)
    core.write_csv(OUT / 'D3_per_run.csv', [{'alpha': x, 'seed': s, 'set': k[0], 'variable': k[1], 'group': k[2],
                                             'method': k[3], 'offset': v[0], 'cal_intercept': v[1]}
                                            for (x, s), d in run_vals.items() for k, v in d.items()])
    res = {'script': 'analyze_D3_subgroups.py', 'script_sha256': me, 'run_at': core.now_ist(), 'dry_run': P['dry_run'],
           'protocol_sha256': frz['protocol_sha256'], 'checks_passed': gate.n_pass, 'checks': gate.checks,
           'rules': rules, 'group_labels': names, 'decoder': dec.params, 'subgroup_sizes': sizes,
           'n_failed_global_fits': n_fit_fail, 'n_failed_intercept_fits': int(n_intercept_fail),
           'v3_logit_files_sha256': logit_hashes,
           'note': 'descriptive only; global shifts applied unchanged within subgroups; no test'}
    (OUT / 'D3_summary.json').write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ('checks', 'v3_logit_files_sha256')}, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
