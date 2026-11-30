"""Addendum A3 analysis (cbm_v10/addendum_A3_centralized_baseline.md, Sections 5 and 6). Read-only on all inputs.

Windows: W1 = r 1-20, W2 = r 21-40, W3 = r 41-60 (Section 4). Seed value of the federated control = mean over
alpha in {0.2, 0.5, 1} of the per-cell window mean (as protocol v1 / gr12). Federated per-round values come from
gr12_absolute_calibration_2026-11-01/out/per_cell_round_series.csv (citl_control, auroc_control); gate: their seed-averaged
window means must reproduce absolute_citl_auroc_summary.csv per_seed values (max |diff| <= 1e-12).
Centralized values: results_centralized_A3/runs/<arm>/seed_<s>/round_series.csv ('offset' = protocol-v1 clipped path).

PRIMARY: Delta_s = fed control offset W1 (avg over alpha) - C1 offset W1; mean, t-based 95% CI, exact two-sided sign-flip
         p by enumeration of all 2^8 sign assignments (n = 8).
SECONDARY (descriptive, no p-values): C1 absolute offset (mean, t-CI, sign counts); the same contrasts for C2 and for
         W2, W3; per-alpha federated - C1; AUROC differences. C2 - C1 is computed for decision rule 4.
DECISION RULES (Section 6) are applied to the W1 seed means.
t_interval and exact_signflip_p are copied verbatim from g1a_lib.py (protocol-v1 analysis library).
Writes only into results_centralized_A3/analysis/ (must not exist).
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

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
GR12 = BRFSS / 'gr12_absolute_calibration_2026-11-01' / 'out'
SERIES = GR12 / 'per_cell_round_series.csv'
ABSSUM = GR12 / 'absolute_citl_auroc_summary.csv'
RUNS = HERE / 'runs'
RUN_LOG = HERE / 'run_log.json'
OUT = HERE / 'analysis'
SEEDS = [92, 102, 112, 122, 132, 142, 152, 162]
ALPHAS = ['0.2', '0.5', '1']
WIN = {'W1_r1-20': (1, 20), 'W2_r21-40': (21, 40), 'W3_r41-60': (41, 60)}
GR12_WIN = {'PRE': (1, 20), 'OUT': (21, 40), 'ER': (41, 50), 'LR': (51, 60)}
T975 = {7: 2.364624252}
IST = timezone(timedelta(hours=5, minutes=30))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def exact_signflip_p(x):  # verbatim from g1a_lib.py
    x = np.asarray(x, float)
    n = len(x)
    if not 1 <= n <= 20:
        raise ValueError('exact sign-flip needs 1..20 values')
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    perm = np.abs((signs * x).mean(axis=1))
    return float((perm >= abs(x.mean()) - 1e-15).mean())


def t_interval(x):  # verbatim from g1a_lib.py (T975 restricted to n = 8)
    x = np.asarray(x, float)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return m, sd, m - h, m + h


def wmean(series, lo, hi):
    return float(np.mean(np.asarray(series, float)[lo - 1:hi]))


def describe(x, with_p=False):
    x = np.asarray(x, float)
    m, sd, lo, hi = t_interval(x)
    d = {'n': len(x), 'mean': m, 'sd': sd, 't_lo': lo, 't_hi': hi, 'n_neg': int((x < 0).sum()), 'n_pos': int((x > 0).sum()),
         'min': float(x.min()), 'max': float(x.max())}
    d['signflip_p'] = exact_signflip_p(x) if with_p else ''
    return d


def self_test():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    assert abs(exact_signflip_p(x) - 2 / 256) < 1e-15            # all same sign -> minimum attainable p
    assert exact_signflip_p(np.array([1, -1, 1, -1, 1, -1, 1, -1.0])) == 1.0
    m, sd, lo, hi = t_interval(x)
    assert lo < m < hi and abs((hi - m) - 2.364624252 * sd / math.sqrt(8)) < 1e-15
    s = np.arange(1, 61, dtype=float)
    assert wmean(s, 1, 20) == 10.5 and wmean(s, 21, 40) == 30.5 and wmean(s, 41, 60) == 50.5


def decide(c1_w1, delta, c2_minus_c1_w1):
    row1 = abs(c1_w1) <= 0.01 and delta['mean'] < 0 and delta['t_hi'] < 0
    row2 = c1_w1 <= -0.03
    main_row = ('Row 1: C1 |offset| <= 0.01 and Delta < 0 with CI excluding 0 -> under-prediction specific to federated '
                'training; Section 2 prediction supported; add as confirmatory-for-A3 result in Section 4.1') if row1 else \
               ('Row 2: C1 offset <= -0.03 -> under-prediction largely not federated-specific; reframe (lead with outage '
                'effect; baseline offset as general training property; weaken logit-averaging account)') if row2 else \
               'Row 3: Otherwise -> report as partial: federated training adds to a smaller baseline offset'
    row4 = abs(c2_minus_c1_w1) > 0.01
    return {'row1': bool(row1), 'row2': bool(row2), 'row3': bool(not row1 and not row2), 'row4_C2_differs_by_gt_0.01': bool(row4),
            'applies': main_row + ('; PLUS Row 4: optimiser re-initialisation contributes, report alongside' if row4 else
                                   '; Row 4 does not apply (|C2 - C1| <= 0.01)')}


def main():
    if OUT.exists():
        print(f'REFUSED: {OUT} exists'); return 2
    self_test()
    checks = []

    def chk(cond, msg):
        checks.append(('PASS' if cond else 'FAIL', msg))
        if not cond:
            raise AssertionError(msg)

    # ---- centralized runs ----
    log = json.loads(RUN_LOG.read_text())
    chk(log['all_exit_zero'] and log['all_script_unchanged'] and log['inputs_unchanged'],
        'run_log: all 16 runs exit 0, training script unchanged before/after every run, inputs unchanged')
    by_run = {(r['arm'], r['seed']): r for r in log['runs']}
    cen, cen_auc, inputs = {}, {}, {}
    for arm in ('C1', 'C2'):
        for s in SEEDS:
            d = RUNS / arm / f'seed_{s}'
            cfg = json.loads((d / 'config.json').read_text())
            rows = list(csv.DictReader(open(d / 'round_series.csv', newline='', encoding='utf-8')))
            inputs[str((d / 'round_series.csv').relative_to(HERE))] = sha256(d / 'round_series.csv')
            chk(cfg['test_data_loaded'] is False and cfg['n_train'] == 239777 and cfg['torch_threads'] == 1,
                f'{arm} s{s}: test not loaded, n_train 239777, 1 thread')
            chk(cfg['script_sha256'] == by_run[(arm, s)]['script_sha256_before'] == by_run[(arm, s)]['script_sha256_after'],
                f'{arm} s{s}: config script hash equals run_log before/after hash')
            chk([int(r['round']) for r in rows] == list(range(1, 61)) and [int(r['epoch']) for r in rows] == list(range(3, 181, 3)),
                f'{arm} s{s}: 60 rounds at epochs 3,6,...,180')
            chk(cfg['optimizer_inits'] == (1 if arm == 'C1' else 60), f'{arm} s{s}: optimizer inits = {cfg["optimizer_inits"]}')
            cen[(arm, s)] = np.array([float(r['offset']) for r in rows])
            cen_auc[(arm, s)] = np.array([float(r['auroc']) for r in rows])
            unc = np.array([float(r['offset_unclipped']) for r in rows])
            chk(np.max(np.abs(unc - cen[(arm, s)])) < 1e-9, f'{arm} s{s}: clipped vs unclipped offset |diff| < 1e-9')
            prev = {float(r['eval_prevalence']) for r in rows}
            chk(prev == {0.15133115366651098}, f'{arm} s{s}: EVAL prevalence = protocol-v1 value')
    for s in SEEDS:
        chk(cen[('C1', s)][0] == cen[('C2', s)][0] and cen_auc[('C1', s)][0] == cen_auc[('C2', s)][0],
            f'seed {s}: C1 and C2 identical at r = 1 (no reset before epoch 4)')

    # ---- federated control ----
    inputs['gr12/per_cell_round_series.csv'] = sha256(SERIES)
    inputs['gr12/absolute_citl_auroc_summary.csv'] = sha256(ABSSUM)
    fed, fed_auc = {}, {}
    for r in csv.DictReader(open(SERIES, newline='', encoding='utf-8')):
        k = (r['alpha'], int(r['seed']))
        fed.setdefault(k, {})[int(r['round'])] = float(r['citl_control'])
        fed_auc.setdefault(k, {})[int(r['round'])] = float(r['auroc_control'])
    fed = {k: np.array([v[t] for t in range(1, 61)]) for k, v in fed.items()}
    fed_auc = {k: np.array([v[t] for t in range(1, 61)]) for k, v in fed_auc.items()}
    chk(set(fed) == {(a, s) for a in ALPHAS for s in SEEDS}, 'federated series: 24 cells x 60 rounds')
    ref = {}
    for r in csv.DictReader(open(ABSSUM, newline='', encoding='utf-8')):
        if r['quantity'] in ('abs_citl_control', 'auroc_control') and r['scope'] == 'seed_avg' and r['window'] in GR12_WIN:
            ref[(r['quantity'], r['window'])] = {int(k): float(v.replace('np.float64(', '').rstrip(')'))
                                                 for k, v in (kv.split(':', 1) for kv in r['per_seed'].split(';'))}
    worst = 0.0
    for (q, w), per in ref.items():
        src = fed if q == 'abs_citl_control' else fed_auc
        for s in SEEDS:
            v = np.mean([wmean(src[(a, s)], *GR12_WIN[w]) for a in ALPHAS])
            worst = max(worst, abs(v - per[s]))
    chk(len(ref) == 8 and worst <= 1e-12,
        f'federated per-round series reproduce absolute_citl_auroc_summary.csv per_seed (8 rows; max |diff| {worst:.2e})')

    # ---- seed values ----
    def fed_seed(src, w, alpha=None):
        lo, hi = WIN[w]
        als = ALPHAS if alpha is None else [alpha]
        return np.array([np.mean([wmean(src[(a, s)], lo, hi) for a in als]) for s in SEEDS])

    def cen_seed(src, arm, w):
        lo, hi = WIN[w]
        return np.array([wmean(src[(arm, s)], lo, hi) for s in SEEDS])

    results, perseed = [], []

    def add(name, kind, w, x, with_p=False, role='secondary'):
        d = describe(x, with_p)
        results.append({'quantity': name, 'metric': kind, 'window': w, 'role': role, **d})
        perseed.append({'quantity': name, 'metric': kind, 'window': w, **{f's{s}': repr(float(v)) for s, v in zip(SEEDS, x)}})
        return d

    out = {}
    for w in WIN:
        add('federated control offset (avg over alpha)', 'offset', w, fed_seed(fed, w), role='context')
        for arm in ('C1', 'C2'):
            add(f'{arm} absolute offset', 'offset', w, cen_seed(cen, arm, w))
        for arm in ('C1', 'C2'):
            prim = (arm == 'C1' and w == 'W1_r1-20')
            out[(arm, w)] = add(f'Delta = federated - {arm}', 'offset', w, fed_seed(fed, w) - cen_seed(cen, arm, w),
                                with_p=prim, role='PRIMARY' if prim else 'secondary')
        for a in ALPHAS:
            add(f'per-alpha federated(alpha={a}) - C1', 'offset', w, fed_seed(fed, w, a) - cen_seed(cen, 'C1', w))
        out[('C2-C1', w)] = add('C2 - C1 (decision rule 4)', 'offset', w, cen_seed(cen, 'C2', w) - cen_seed(cen, 'C1', w),
                                role='decision rule 4')
        add('federated control AUROC (avg over alpha)', 'auroc', w, fed_seed(fed_auc, w), role='context')
        for arm in ('C1', 'C2'):
            add(f'{arm} AUROC', 'auroc', w, cen_seed(cen_auc, arm, w), role='context')
            add(f'AUROC difference federated - {arm}', 'auroc', w, fed_seed(fed_auc, w) - cen_seed(cen_auc, arm, w))

    c1w1 = describe(cen_seed(cen, 'C1', 'W1_r1-20'))
    prim = out[('C1', 'W1_r1-20')]
    dec = decide(c1w1['mean'], prim, out[('C2-C1', 'W1_r1-20')]['mean'])
    dec['inputs_to_rules'] = {'C1_offset_W1_mean': c1w1['mean'], 'C1_offset_W1_t_CI': [c1w1['t_lo'], c1w1['t_hi']],
                              'C1_seeds_with_abs_offset_le_0.01': int((np.abs(cen_seed(cen, 'C1', 'W1_r1-20')) <= 0.01).sum()),
                              'Delta_mean': prim['mean'], 'Delta_t_CI': [prim['t_lo'], prim['t_hi']],
                              'Delta_signflip_p': prim['signflip_p'],
                              'C2_minus_C1_W1_mean': out[('C2-C1', 'W1_r1-20')]['mean'],
                              'C2_minus_C1_W2_mean': out[('C2-C1', 'W2_r21-40')]['mean'],
                              'C2_minus_C1_W3_mean': out[('C2-C1', 'W3_r41-60')]['mean']}
    dec['statistic_used'] = 'seed means (n = 8) over window r 1-20, as in the primary analysis'

    OUT.mkdir()
    for fn, rows in (('A3_results.csv', results), ('A3_per_seed.csv', perseed)):
        with open(OUT / fn, 'x', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    prov = {'script': 'analyze_A3.py', 'script_sha256': sha256(Path(__file__)),
            'run_at': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), 'numpy': np.__version__,
            'addendum_sha256': sha256(Path(r'F:\Research_work2\cbm_v10\addendum_A3_centralized_baseline.md')),
            'inputs_sha256': inputs, 'checks': checks, 'primary': prim, 'decision': dec}
    with open(OUT / 'A3_primary_and_decision.json', 'x', encoding='utf-8') as f:
        json.dump(prov, f, indent=1)

    print(f'checks: {sum(c[0] == "PASS" for c in checks)} PASS, {sum(c[0] == "FAIL" for c in checks)} FAIL')
    for c in checks:
        if 'seed' not in c[1] and ' s' not in c[1][:6]:
            print(' ', *c)
    print(f"\n{'quantity':46s} {'metric':6s} {'window':10s} {'mean':>10s} {'t_lo':>10s} {'t_hi':>10s} neg/pos  p")
    for r in results:
        print(f"{r['quantity']:46s} {r['metric']:6s} {r['window']:10s} {r['mean']:+10.5f} {r['t_lo']:+10.5f} {r['t_hi']:+10.5f}"
              f"  {r['n_neg']}/{r['n_pos']}  {r['signflip_p'] if r['signflip_p'] != '' else ''}")
    print('\nDECISION:', json.dumps(dec, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
