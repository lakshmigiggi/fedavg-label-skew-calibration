"""Protocol v2.1, Block B4 analysis (H4 and the B4 descriptives). Run ONCE.

Definitions (protocol Sections 2, 4, 5; clarifications C1-C6 in deviation_log.md, logged before any output existed):
  offset C(r) = mean_i sigmoid(z_i(r)) - mean_i y_i (float64, unclipped) on E (BRFSS 2023, all 418,492) or on the v1
  EVAL half (17,128). Windows W1 r1-20, W2 r21-40, W3 r41-60, ALL r1-60 (pooled round r = end of epoch 3r).
  Unit = seed (n = 8). Exact two-sided sign-flip test (2^8) and t-based 95% interval, verbatim from analyze_B1/B3.py.
  H4 (C5): on E, per seed: [mean over alpha in {0.2, 0.5, 1} of the federated LR offset, mean over rounds 1-20] -
  [pooled LR offset, mean over rounds 1-20]; met = mean < 0 and sign-flip p <= 0.05. UNADJUSTED; 'pending Holm'.
  Counts-only (training labels + partition files): g_a(All) per (alpha, seed), p_k clipped to [1e-6, 1 - 1e-6];
  delta_j = -g_a(All); LA adds delta_j to every logit of that federated run.
  delta_req: constant added to the per-sample mean logits of rounds 1-20 that makes the mean predicted probability equal
  the set's prevalence (bisection on [-5, 5], |error| < 1e-8); ratio delta_req / delta_j per federated run where
  |delta_j| >= 0.02; pooled delta_req without a ratio (g_a = 0 for one client).
  Pearson r between g_a(All) and the federated rounds 1-20 offset across the 24 cells: POST HOC (C6).
Gates: own hash, protocol, pre-launch inputs, partition hashes equal B2_prelaunch_record.json, B4 run_log (32 runs, exit
0, script and inputs unchanged), per-run config hashes/flags/hyperparameters/client counts, shapes/finite logits,
g_a(All) equals B2's per-run value for every cell. Refuses if analysis/ exists.
"""
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone, timedelta
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
BR = V2.parent
CBM = Path(r'F:\Research_work2\cbm_v10')
OUT = HERE / 'analysis'
IST = timezone(timedelta(hours=5, minutes=30))
SEEDS = (202, 212, 222, 232, 242, 252, 262, 272)
ALPHAS = ('0.2', '0.5', '1')
T975 = {7: 2.364624252}
WIN = {'W1_r1-20': (1, 20), 'W2_r21-40': (21, 40), 'W3_r41-60': (41, 60), 'ALL_r1-60': (1, 60)}
EPS = 1e-6
CHECKS = []


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def check(cond, msg):
    CHECKS.append(msg)
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond:
        raise SystemExit(f'GATE FAILED: {msg}')


def exact_signflip_p(x):  # verbatim from g1a_lib.py / analyze_B1.py
    x = np.asarray(x, float)
    n = len(x)
    if not 1 <= n <= 20:
        raise ValueError('exact sign-flip needs 1..20 values')
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    perm = np.abs((signs * x).mean(axis=1))
    return float((perm >= abs(x.mean()) - 1e-15).mean())


def t_interval(x):  # verbatim from g1a_lib.py / analyze_B1.py (T975 restricted to n = 8)
    x = np.asarray(x, float)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return m, sd, m - h, m + h


def describe(x, with_p=False):
    x = np.asarray(x, float)
    m, sd, lo, hi = t_interval(x)
    d = {'n': len(x), 'mean': m, 'sd': sd, 't_lo': lo, 't_hi': hi, 'n_neg': int((x < 0).sum()),
         'n_pos': int((x > 0).sum()), 'min': float(x.min()), 'max': float(x.max())}
    d['signflip_p'] = exact_signflip_p(x) if with_p else ''
    return d


def describe_any(x):  # summary for n != 8 (no t-interval, no test)
    x = np.asarray(x, float)
    return {'n': len(x), 'mean': float(x.mean()), 'sd': float(x.std(ddof=1)), 't_lo': '', 't_hi': '',
            'n_neg': int((x < 0).sum()), 'n_pos': int((x > 0).sum()), 'min': float(x.min()), 'max': float(x.max()),
            'signflip_p': ''}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def delta_req(zbar, target):  # verbatim from analyze_B3.py
    """Bisection on [-5, 5]: constant d with mean sigmoid(zbar + d) = target, to |error| < 1e-8."""
    f = lambda d: float(sigmoid(zbar + d).mean()) - target
    lo, hi = -5.0, 5.0
    if not (f(lo) < 0 < f(hi)):
        return float('nan')
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-8:
            return mid
        lo, hi = (mid, hi) if fm < 0 else (lo, mid)
    return float('nan')


def g_a_all(n, pos):  # as analyze_B2.g_a_all / analyze_B3.counts_quantities
    n = np.asarray(n, float)
    p = np.clip(np.asarray(pos, float) / n, EPS, 1 - EPS)
    N = n.sum()
    pi = float((n * p).sum() / N)
    m = float(((n / N) * np.log(p / (1 - p))).sum())
    return m - float(np.log(pi / (1 - pi)))


def self_test():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    assert abs(exact_signflip_p(x) - 2 / 256) < 1e-15
    assert exact_signflip_p(np.array([1, -1, 1, -1, 1, -1, 1, -1.0])) == 1.0
    m, sd, lo, hi = t_interval(x)
    assert lo < m < hi and abs((hi - m) - 2.364624252 * sd / math.sqrt(8)) < 1e-15
    z = np.linspace(-3, 1, 1001)
    d = delta_req(z, 0.2)
    assert abs(sigmoid(z + d).mean() - 0.2) < 1e-8
    assert abs(g_a_all([100, 100], [50, 50])) < 1e-15                      # equal prevalences -> g_a = 0
    assert abs(g_a_all([100, 300], [10, 150]) - (0.25 * math.log(1 / 9) - math.log(0.4 / 0.6))) < 1e-12
    print('self-test PASS', flush=True)


def fed_dir(al, s):
    return HERE / 'runs' / 'fed' / f'a{al}' / f'seed_{s}'


def pooled_dir(s):
    return HERE / 'runs' / 'pooled' / f'seed_{s}'


def prelaunch_inputs():
    """Inputs that exist before launch; hashed into B4_prelaunch_record.json and re-checked here."""
    d = {'protocol_v2.md': CBM / 'protocol_v2.md', 'v2_freeze_record.json': CBM / 'v2_freeze_record.json',
         'brfss_processed.npz': BR / 'results_validation' / 'brfss_processed.npz',
         'E_2023_processed.npz': V2 / 'data' / 'E_2023_processed.npz',
         'v1_labels_and_split.npz': BR / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.5' / 'seed_92'
         / 'standard' / 'labels_and_split.npz',
         'B2_prelaunch_record.json': V2 / 'B2' / 'B2_prelaunch_record.json',
         'B2_per_run.csv': V2 / 'B2' / 'analysis' / 'B2_per_run.csv'}
    for al in ALPHAS:
        for s in SEEDS:
            d[f'partition a{al}/seed{s}'] = V2 / 'partitions' / f'a{al}' / f'brfss_client_partitions_seed{s}.npz'
    return d


def main():
    if OUT.exists():
        print('REFUSED: analysis/ already exists (B4 analysis is run once).')
        return 2
    self_test()
    run_at = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')
    pre = json.loads((HERE / 'B4_prelaunch_record.json').read_text())
    own = sha256(Path(__file__))
    check(own == pre['analyze_B4.py'], f'analysis script unchanged since pre-launch record ({own[:12]})')
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    check(sha256(CBM / 'protocol_v2.md') == frz['sha256'], 'protocol_v2.md matches v2_freeze_record.json')
    paths = prelaunch_inputs()
    bad = [k for k, v in paths.items() if sha256(v) != pre['inputs'][k]]
    check(set(paths) == set(pre['inputs']) and not bad,
          f'all {len(paths)} pre-launch inputs unchanged' + (f' (differ: {bad[:5]})' if bad else ''))
    b2 = json.loads(paths['B2_prelaunch_record.json'].read_text())
    check(all(b2['partitions'][f'a{al}/seed{s}'] == pre['inputs'][f'partition a{al}/seed{s}'] for al in ALPHAS
              for s in SEEDS), '24 Dirichlet partitions identical to those hashed before B2 (B2_prelaunch_record.json)')
    rl = json.loads((HERE / 'run_log.json').read_text())
    check(len(rl['runs']) == 32 and all(r['exit_code'] == 0 for r in rl['runs'])
          and rl['smoke'] == {'rounds': None, 'jobs': None}, 'B4 run_log: 32 full runs, all exit code 0')
    check(rl['all_script_unchanged'] and rl['inputs_unchanged'] and rl['train_script_sha256_at_start'] ==
          pre['train_B4.py'] and rl['driver_sha256'] == pre['run_B4_batch.py'],
          'B4 run_log: training script, driver and inputs unchanged')
    exp_jobs = {('pooled', None, s) for s in SEEDS} | {('fed', al, s) for al in ALPHAS for s in SEEDS}
    check({(r['mode'], r['alpha'], r['seed']) for r in rl['runs']} == exp_jobs, 'B4: 24 federated (3 alpha x 8) + 8 pooled')

    with np.load(paths['v1_labels_and_split.npz']) as z:
        y_val = z['y_val'].astype(np.int64); ev_idx = z['ev_idx'].copy()
    with np.load(paths['brfss_processed.npz']) as z:
        y_train = z['y_train'].astype(np.int64)            # training labels only, for counts
    with np.load(paths['E_2023_processed.npz']) as z:
        y_E = z['y_E'].astype(np.int64)
    check(len(y_val) == 34254 and len(ev_idx) == 17128 and len(y_E) == 418492 and int(y_E.sum()) == 59786
          and len(y_train) == 239777, 'labels: validation 34,254, EVAL half 17,128, E n = 418,492 with 59,786 positive')
    ys = {'E': y_E, 'EVAL': y_val[ev_idx]}
    with open(paths['B2_per_run.csv'], newline='', encoding='utf-8') as f:
        b2ga = {(r['alpha'], int(r['seed'])): float(r['g_a_all']) for r in csv.DictReader(f)}

    ga = {}
    for al in ALPHAS:
        for s in SEEDS:
            with np.load(paths[f'partition a{al}/seed{s}']) as q:
                parts = [q[f'client_{i}_indices'].copy() for i in range(10)]
            ga[(al, s)] = (g_a_all([len(p) for p in parts], [int(y_train[p].sum()) for p in parts]),
                           [len(p) for p in parts], [int(y_train[p].sum()) for p in parts])
    check(all(abs(ga[c][0] - b2ga[c]) <= 1e-12 for c in ga) and len(b2ga) == 24,
          'g_a(All) for all 24 cells reproduces B2_per_run.csv to 1e-12')

    common = lambda cfg: (cfg['script_sha256'] == pre['train_B4.py'] and cfg['data_sha256'] == pre['brfss_processed.npz']
                          and cfg['E_sha256'] == pre['E_2023_processed.npz'] and cfg['test_data_loaded'] is False
                          and cfg['E_labels_loaded'] is False and cfg['torch_threads'] == 1
                          and cfg['n_parameters'] == 39 and cfg['args']['lr'] == 0.01
                          and cfg['args']['batch_size'] == 128 and cfg['args']['rounds'] == 60)
    per_round, series, dreq = [], {}, []

    def process(key, rd, delta):
        with np.load(rd / 'round_logits.npz') as z:
            rr, zv, ze = z['rounds'], z['logits_val'], z['logits_E']
        check(np.array_equal(rr, np.arange(1, 61)) and zv.shape == (60, 34254) and ze.shape == (60, 418492)
              and np.isfinite(zv).all() and np.isfinite(ze).all(), f'{key}: 60 rounds of finite logits on EVAL and E')
        for st, Z in (('E', ze), ('EVAL', np.ascontiguousarray(zv[:, ev_idx]))):
            y = ys[st]
            off = np.empty(60); offla = np.empty(60); auc = np.empty(60)
            for i in range(60):
                zi = Z[i].astype(np.float64)
                off[i] = sigmoid(zi).mean() - y.mean()
                offla[i] = sigmoid(zi + delta).mean() - y.mean() if delta is not None else np.nan
                auc[i] = roc_auc_score(y, zi)
                per_round.append([*key, i + 1, st, off[i], offla[i], auc[i]])
            series[(*key, st)] = {'offset': off, 'offset_LA': offla, 'auroc': auc}
            dreq.append([*key, st, delta_req(Z[:20].astype(np.float64).mean(axis=0), float(y.mean()))])
        print(f'computed {key}', flush=True)

    for s in SEEDS:
        rd = pooled_dir(s)
        cfg = json.loads((rd / 'config.json').read_text())
        check(common(cfg) and cfg['mode'] == 'pooled' and cfg['args']['seed'] == s and cfg['epochs'] == 180
              and cfg['args']['epochs_per_round'] == 3 and cfg['optimizer_inits'] == 1 and cfg['n_train'] == 239777,
              f'pooled s{s}: hashes, LR 39 params, Adam lr 0.01 continuous (1 init), batch 128, 180 epochs = 60 rounds, '
              f'test and E labels not loaded, 1 thread')
        process(('pooled', '', s), rd, None)
    for al in ALPHAS:
        for s in SEEDS:
            rd = fed_dir(al, s)
            cfg = json.loads((rd / 'config.json').read_text())
            check(common(cfg) and cfg['mode'] == 'fed' and cfg['args']['alpha'] == al and cfg['args']['seed'] == s
                  and cfg['args']['local_epochs'] == 3 and cfg['partition_sha256'] == pre['inputs'][f'partition a{al}/seed{s}']
                  and cfg['client_sizes'] == ga[(al, s)][1] and cfg['client_positives'] == ga[(al, s)][2],
                  f'fed a{al} s{s}: hashes, partition and client counts, LR 39 params, Adam lr 0.01, E=3, batch 128, '
                  f'60 rounds, test and E labels not loaded, 1 thread')
            process(('fed', al, s), rd, -ga[(al, s)][0])
    check(len(dreq) == 64 and all(np.isfinite(r[4]) for r in dreq), 'delta_req found by bisection for every run and set')

    def wv(mode, al, st, win, k='offset'):
        lo, hi = WIN[win]
        return np.array([float(series[(mode, al, s, st)][k][lo - 1:hi].mean()) for s in SEEDS])

    def fed_avg(st, win, k='offset'):
        return np.mean([wv('fed', al, st, win, k) for al in ALPHAS], axis=0)

    pooled = lambda st, win, k='offset': wv('pooled', '', st, win, k)

    per_seed = []
    for st in ('E', 'EVAL'):
        for win in WIN:
            for k in ('offset', 'auroc'):
                per_seed += [['pooled', '', st, win, k, s, v] for s, v in zip(SEEDS, pooled(st, win, k))]
                per_seed += [['fed (mean over alpha)', '', st, win, k, s, v] for s, v in zip(SEEDS, fed_avg(st, win, k))]
                per_seed += [['fed - pooled (mean over alpha)', '', st, win, k, s, v]
                             for s, v in zip(SEEDS, fed_avg(st, win, k) - pooled(st, win, k))]
                for al in ALPHAS:
                    per_seed += [['fed', al, st, win, k, s, v] for s, v in zip(SEEDS, wv('fed', al, st, win, k))]
            for al in ALPHAS:
                per_seed += [['fed', al, st, win, 'offset_LA', s, v] for s, v in zip(SEEDS, wv('fed', al, st, win, 'offset_LA'))]

    results = []

    def add(role, label, alpha, st, win, k, x, with_p, n8=True):
        d = describe(x, with_p) if n8 else describe_any(x)
        results.append({'role': role, 'quantity': label, 'alpha': alpha, 'set': st, 'window': win, 'metric': k, **d})
        return d

    h4 = add('H4', 'fed (mean over alpha) - pooled', 'mean', 'E', 'W1_r1-20', 'offset',
             fed_avg('E', 'W1_r1-20') - pooled('E', 'W1_r1-20'), True)
    h4_met = bool(h4['mean'] < 0 and h4['signflip_p'] <= 0.05)
    for st in ('E', 'EVAL'):
        for win in WIN:
            for k in ('offset', 'auroc'):
                add('descriptive', 'pooled', '', st, win, k, pooled(st, win, k), k == 'offset')
                add('descriptive', 'fed (mean over alpha)', 'mean', st, win, k, fed_avg(st, win, k), k == 'offset')
                add('descriptive (contrast)', 'fed (mean over alpha) - pooled', 'mean', st, win, k,
                    fed_avg(st, win, k) - pooled(st, win, k), True)
                for al in ALPHAS:
                    add('descriptive', 'fed', al, st, win, k, wv('fed', al, st, win, k), k == 'offset')
                    add('descriptive (contrast)', 'fed - pooled', al, st, win, k,
                        wv('fed', al, st, win, k) - pooled(st, win, k), True)
            add('descriptive (LA)', 'fed offset_LA (mean over alpha)', 'mean', st, win, 'offset_LA',
                fed_avg(st, win, 'offset_LA'), True)
            add('descriptive (LA)', 'fed |C_LA| - |C_raw| (mean over alpha)', 'mean', st, win, 'abs_offset_change',
                np.mean([np.abs(wv('fed', al, st, win, 'offset_LA')) - np.abs(wv('fed', al, st, win))
                         for al in ALPHAS], axis=0), True)
            for al in ALPHAS:
                add('descriptive (LA)', 'fed offset_LA', al, st, win, 'offset_LA', wv('fed', al, st, win, 'offset_LA'), True)
                add('descriptive (LA)', 'fed |C_LA| - |C_raw|', al, st, win, 'abs_offset_change',
                    np.abs(wv('fed', al, st, win, 'offset_LA')) - np.abs(wv('fed', al, st, win)), True)
        dr = {(r[0], r[1], r[2]): r[4] for r in dreq if r[3] == st}
        add('descriptive (delta_req)', 'pooled delta_req (mean logits r1-20)', '', st, 'W1_r1-20', 'delta_req',
            np.array([dr[('pooled', '', s)] for s in SEEDS]), False)
        for al in ALPHAS:
            add('descriptive (delta_req)', 'fed delta_req (mean logits r1-20)', al, st, 'W1_r1-20', 'delta_req',
                np.array([dr[('fed', al, s)] for s in SEEDS]), False)
            rat = [dr[('fed', al, s)] / -ga[(al, s)][0] for s in SEEDS if abs(ga[(al, s)][0]) >= 0.02]
            if len(rat) == 8:
                add('descriptive (delta_req)', 'fed delta_req / delta_j', al, st, 'W1_r1-20', 'ratio', np.array(rat), False)
            elif rat:
                add('descriptive (delta_req)', 'fed delta_req / delta_j (cells with |delta_j| >= 0.02)', al, st,
                    'W1_r1-20', 'ratio', np.array(rat), False, n8=False)
        rat_all = [dr[('fed', al, s)] / -ga[(al, s)][0] for al in ALPHAS for s in SEEDS if abs(ga[(al, s)][0]) >= 0.02]
        add('descriptive (delta_req)', 'fed delta_req / delta_j (all cells with |delta_j| >= 0.02)', 'all', st,
            'W1_r1-20', 'ratio', np.array(rat_all), False, n8=False)

    cells, corr = [], {}
    for al in ALPHAS:
        for s in SEEDS:
            row = {'alpha': al, 'seed': s, 'g_a_All': ga[(al, s)][0], 'delta_j': -ga[(al, s)][0]}
            for st in ('E', 'EVAL'):
                for win in WIN:
                    lo, hi = WIN[win]
                    row[f'{st}_fed_offset_{win}'] = float(series[('fed', al, s, st)]['offset'][lo - 1:hi].mean())
                    row[f'{st}_fed_offset_LA_{win}'] = float(series[('fed', al, s, st)]['offset_LA'][lo - 1:hi].mean())
                row[f'{st}_pooled_offset_W1_r1-20'] = float(series[('pooled', '', s, st)]['offset'][:20].mean())
                row[f'{st}_fed_minus_pooled_W1_r1-20'] = row[f'{st}_fed_offset_W1_r1-20'] - row[f'{st}_pooled_offset_W1_r1-20']
                row[f'{st}_fed_auroc_W1_r1-20'] = float(series[('fed', al, s, st)]['auroc'][:20].mean())
                d = [r[4] for r in dreq if r[:4] == ['fed', al, s, st]][0]
                row[f'{st}_delta_req'] = d
                row[f'{st}_ratio'] = d / row['delta_j'] if abs(row['delta_j']) >= 0.02 else ''
            cells.append(row)
    for st in ('E', 'EVAL'):
        g = np.array([c['g_a_All'] for c in cells]); o = np.array([c[f'{st}_fed_offset_W1_r1-20'] for c in cells])
        corr[st] = {'label': 'POST HOC (C6): Pearson r, g_a(All) vs federated LR offset rounds 1-20, 24 cells',
                    'r': float(np.corrcoef(g, o)[0, 1]), 'n': 24}
    ga_summary = {al: describe_any([ga[(al, s)][0] for s in SEEDS]) for al in ALPHAS}

    decision = {'H4_status': ('met' if h4_met else 'not met') + ' (pending Holm)', 'H4_met_unadjusted': h4_met,
                'section7_row_pending_Holm': 'H4 met' if h4_met else 'H4 not met (no Section 7 row; reported as such)',
                'section7_consequence': 'The offset is not specific to the MLP.' if h4_met else '',
                'note': 'p values unadjusted; Holm across H1a, H1b, H3, H4 is applied by holm_v2.py (C7).'}

    OUT.mkdir(parents=False, exist_ok=False)

    def wcsv(fn, header, rows):
        with open(OUT / fn, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header)
            for r in rows:
                w.writerow([repr(float(x)) if isinstance(x, (float, np.floating)) else
                            (int(x) if isinstance(x, np.integer) else x) for x in r])

    wcsv('B4_per_round.csv', ['mode', 'alpha', 'seed', 'round', 'set', 'offset', 'offset_LA', 'auroc'], per_round)
    wcsv('B4_per_seed.csv', ['quantity', 'alpha', 'set', 'window', 'metric', 'seed', 'value'], per_seed)
    wcsv('B4_delta_req.csv', ['mode', 'alpha', 'seed', 'set', 'delta_req'], dreq)
    ck = list(cells[0])
    wcsv('B4_cells.csv', ck, [[c[k] for k in ck] for c in cells])
    keys = list(results[0])
    wcsv('B4_results.csv', keys, [[r[k] for k in keys] for r in results])
    rec = {'script': 'analyze_B4.py', 'script_sha256': own, 'run_at': run_at, 'protocol_sha256': frz['sha256'],
           'checks_passed': len(CHECKS), 'H4': h4, 'decision': decision,
           'g_a_All_by_alpha': ga_summary, 'correlation_post_hoc': corr,
           'prevalence': {'E': float(y_E.mean()), 'EVAL': float(ys['EVAL'].mean())}}
    (OUT / 'B4_H4_and_decision.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    for r in results:
        if r['metric'] in ('offset', 'abs_offset_change', 'delta_req', 'ratio') or r['role'] == 'H4':
            p = r['signflip_p']
            lo = f"{r['t_lo']:+.5f}" if r['t_lo'] != '' else '      -'
            hi = f"{r['t_hi']:+.5f}" if r['t_hi'] != '' else '      -'
            print(f"{r['role'][:22]:22s} {r['set']:4s} {r['window']:10s} a={r['alpha']:4s} {r['quantity'][:40]:40s} "
                  f"{r['metric'][:17]:17s} mean={r['mean']:+.5f} [{lo}, {hi}] neg/pos={r['n_neg']}/{r['n_pos']} p={p}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
