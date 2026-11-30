"""Protocol v2.1, Block B1 analysis (H1a, H1b, FedSGD manipulation check, FedProx descriptives). Run ONCE.

Definitions (protocol Sections 2, 4, 5; clarifications C1-C7 in deviation_log.md, logged before any output existed):
  offset C(eval) = mean_i sigmoid(z_i) - mean_i y_i, on E (BRFSS 2023) or on the v1 EVAL half of the 2025 validation split.
  Round arms (E1, E3 = B2 alpha 0.5, E5, Prox0.01, Prox0.1): windows W1 r1-20, W2 r21-40, W3 r41-60, R37 r37-60, ALL r1-60.
  FedSGD: window FW = evaluations at server steps 3,050-5,000 (last 2,000 steps; 40 evaluations); FALL = all 100.
  Unit = seed (n = 8, alpha = 0.5 only). Exact two-sided sign-flip test (2^8) and t-based 95% interval, verbatim from
  analyze_B2.py / g1a_lib.py.
  Manipulation check (C3): mean over seeds of FedSGD FW-mean AUROC on E >= 0.80; else FedSGD is undertrained and
  excluded from H1a.
  H1a (C1, C2): calibration part: FedSGD FW offset on E has |mean| <= 0.01 and t-interval within [-0.015, 0.015];
  contrast part: E3 W3 - FedSGD FW on E has mean < 0 and sign-flip p <= 0.05. H1a met = check passed and both parts.
  Sensitivity (descriptive): E3 R37 - FedSGD FW and E3 ALL - FedSGD FW.
  H1b: E5 ALL - E1 ALL on E: mean < 0 and sign-flip p <= 0.05. Ordering (C6): seeds with E1 > E3 > E5 (ALL, E) >= 6.
  p values are UNADJUSTED; Holm across H1a, H1b, H3, H4 is applied once B3 and B4 exist (C2): verdicts 'pending Holm'.
  Descriptive: per-arm offsets and AUROC on E and EVAL by window; Prox - E3 (W1, W2, W3, ALL) on E and EVAL with
  descriptive p; the H1 contrasts on EVAL.
Gates: own hash, protocol, all pre-launch input hashes, B1 run_log (40 runs, exit 0, script and inputs unchanged),
per-run config hashes/flags/client counts, shapes/finite logits. Refuses if analysis/ exists. Test split never loaded.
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
SCAFFOLD = BR.parents[1]
CBM = Path(r'F:\Research_work2\cbm_v10')
OUT = HERE / 'analysis'
IST = timezone(timedelta(hours=5, minutes=30))
SEEDS = (202, 212, 222, 232, 242, 252, 262, 272)
B1_ARMS = ('FedSGD', 'E1', 'E5', 'Prox0.01', 'Prox0.1')
ROUND_ARMS = ('E1', 'E3', 'E5', 'Prox0.01', 'Prox0.1')
T975 = {7: 2.364624252}
RWIN = {'W1_r1-20': (1, 20), 'W2_r21-40': (21, 40), 'W3_r41-60': (41, 60), 'R37_r37-60': (37, 60), 'ALL_r1-60': (1, 60)}
FWIN = {'FW_s3050-5000': (3050, 5000), 'FALL_s50-5000': (50, 5000)}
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


def describe(x, with_p=False):
    x = np.asarray(x, float)
    m, sd, lo, hi = t_interval(x)
    d = {'n': len(x), 'mean': m, 'sd': sd, 't_lo': lo, 't_hi': hi, 'n_neg': int((x < 0).sum()),
         'n_pos': int((x > 0).sum()), 'min': float(x.min()), 'max': float(x.max())}
    d['signflip_p'] = exact_signflip_p(x) if with_p else ''
    return d


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def self_test():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    assert abs(exact_signflip_p(x) - 2 / 256) < 1e-15
    assert exact_signflip_p(np.array([1, -1, 1, -1, 1, -1, 1, -1.0])) == 1.0
    m, sd, lo, hi = t_interval(x)
    assert lo < m < hi and abs((hi - m) - 2.364624252 * sd / math.sqrt(8)) < 1e-15
    print('self-test PASS', flush=True)


def b1_run(arm, s):
    return HERE / 'runs' / arm / f'seed_{s}'


def e3_run(s):
    return V2 / 'B2' / 'runs' / 'a0.5' / f'seed_{s}'


def prelaunch_inputs():
    """Inputs that exist before launch; hashed into B1_prelaunch_record.json and re-checked here."""
    p = {'protocol_v2.md': CBM / 'protocol_v2.md', 'v2_freeze_record.json': CBM / 'v2_freeze_record.json',
         'brfss_processed.npz': BR / 'results_validation' / 'brfss_processed.npz',
         'E_2023_processed.npz': V2 / 'data' / 'E_2023_processed.npz', 'model.py': SCAFFOLD / 'src' / 'model.py',
         'v1_labels_and_split.npz': BR / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.5' / 'seed_92' / 'standard'
         / 'labels_and_split.npz',
         'B2/run_log.json': V2 / 'B2' / 'run_log.json', 'B2/B2_prelaunch_record.json': V2 / 'B2' / 'B2_prelaunch_record.json'}
    for s in SEEDS:
        p[f'partition a0.5/seed{s}'] = V2 / 'partitions' / 'a0.5' / f'brfss_client_partitions_seed{s}.npz'
        p[f'E3 B2/a0.5/seed_{s}/round_logits.npz'] = e3_run(s) / 'round_logits.npz'
        p[f'E3 B2/a0.5/seed_{s}/config.json'] = e3_run(s) / 'config.json'
    return p


def main():
    if OUT.exists():
        print('REFUSED: analysis/ already exists (B1 analysis is run once).')
        return 2
    self_test()
    run_at = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')
    pre = json.loads((HERE / 'B1_prelaunch_record.json').read_text())
    own = sha256(Path(__file__))
    check(own == pre['analyze_B1.py'], f'analysis script unchanged since pre-launch record ({own[:12]})')
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    check(sha256(CBM / 'protocol_v2.md') == frz['sha256'], 'protocol_v2.md matches v2_freeze_record.json')
    paths = prelaunch_inputs()
    bad = [k for k, v in paths.items() if sha256(v) != pre['inputs'][k]]
    check(set(paths) == set(pre['inputs']) and not bad,
          f'all {len(paths)} pre-launch inputs unchanged' + (f' (differ: {bad[:5]})' if bad else ''))
    rl = json.loads((HERE / 'run_log.json').read_text())
    check(len(rl['runs']) == 40 and all(r['exit_code'] == 0 for r in rl['runs']) and rl['smoke'] ==
          {'rounds': None, 'steps': None, 'jobs': None}, 'B1 run_log: 40 full runs, all exit code 0')
    check(rl['all_script_unchanged'] and rl['inputs_unchanged'] and rl['train_script_sha256_at_start'] ==
          pre['train_B1.py'] and rl['driver_sha256'] == pre['run_B1_batch.py'],
          'B1 run_log: training script, driver and inputs unchanged')
    check({(r['arm'], r['seed']) for r in rl['runs']} == {(a, s) for a in B1_ARMS for s in SEEDS}, 'B1: 5 arms x 8 seeds')
    b2rl = json.loads(paths['B2/run_log.json'].read_text())
    check(b2rl['all_exit_zero'] and b2rl['inputs_unchanged'] and b2rl['all_script_unchanged'],
          'E3 source (B2 run_log): all exit 0, script and inputs unchanged')

    with np.load(paths['v1_labels_and_split.npz']) as z:
        y_val = z['y_val'].astype(np.int64); ev_idx = z['ev_idx'].copy()
    with np.load(paths['brfss_processed.npz']) as z:
        y_train = z['y_train'].astype(np.int64)            # training labels only, for client-count checks
    with np.load(paths['E_2023_processed.npz']) as z:
        y_E = z['y_E'].astype(np.int64)
    check(len(y_val) == 34254 and len(ev_idx) == 17128 and len(y_E) == 418492 and int(y_E.sum()) == 59786,
          'labels: validation 34,254, EVAL half 17,128, E n = 418,492 with 59,786 positive')
    ys = {'E': y_E, 'EVAL': y_val[ev_idx]}
    b2pre = json.loads(paths['B2/B2_prelaunch_record.json'].read_text())

    per_eval = []          # arm, seed, eval, set, offset, auroc
    series = {}            # (arm, seed, set) -> (evals, offset array, auroc array)
    for arm in ('FedSGD',) + ROUND_ARMS:
        for s in SEEDS:
            rd = e3_run(s) if arm == 'E3' else b1_run(arm, s)
            cfg = json.loads((rd / 'config.json').read_text())
            part_sha = pre['partitions'][f'a0.5/seed{s}']
            if arm == 'E3':
                ok = (cfg['script_sha256'] == b2pre['train_B2.py'] and cfg['args']['alpha'] == '0.5'
                      and cfg['args']['seed'] == s and cfg['args']['local_epochs'] == 3)
            else:
                ok = (cfg['script_sha256'] == pre['train_B1.py'] and cfg['arm'] == arm and cfg['args']['seed'] == s
                      and cfg['alpha'] == '0.5')
            check(ok and cfg['partition_sha256'] == part_sha and cfg['data_sha256'] == pre['brfss_processed.npz']
                  and cfg['E_sha256'] == pre['E_2023_processed.npz'] and cfg['test_data_loaded'] is False
                  and cfg['E_labels_loaded'] is False and cfg['torch_threads'] == 1,
                  f'{arm} s{s}: script/partition/data/E hashes, test and E labels not loaded, 1 thread')
            with np.load(V2 / 'partitions' / 'a0.5' / f'brfss_client_partitions_seed{s}.npz') as q:
                parts = [q[f'client_{i}_indices'] for i in range(10)]
            check(cfg['client_sizes'] == [len(p) for p in parts]
                  and cfg['client_positives'] == [int(y_train[p].sum()) for p in parts], f'{arm} s{s}: client counts reproduce')
            fn = rd / ('round_logits.npz' if arm == 'E3' else 'eval_logits.npz')
            with np.load(fn) as z:
                ev = z['rounds'] if arm == 'E3' else z['evals']
                zv = z['logits_val']; ze = z['logits_E']
            exp = np.arange(50, 5001, 50) if arm == 'FedSGD' else np.arange(1, 61)
            check(np.array_equal(ev, exp) and zv.shape == (len(exp), 34254) and ze.shape == (len(exp), 418492)
                  and np.isfinite(zv).all() and np.isfinite(ze).all(),
                  f'{arm} s{s}: {len(exp)} evaluations of finite logits on EVAL and E')
            for st, zz in (('E', ze), ('EVAL', zv[:, ev_idx])):
                y = ys[st]
                off = np.empty(len(exp)); auc = np.empty(len(exp))
                for i in range(len(exp)):
                    zi = zz[i].astype(np.float64)
                    off[i] = sigmoid(zi).mean() - y.mean()
                    auc[i] = roc_auc_score(y, zi)
                    per_eval.append([arm, s, int(exp[i]), st, off[i], auc[i]])
                series[(arm, s, st)] = (exp, off, auc)
            print(f'computed {arm} s{s}', flush=True)

    def wval(arm, s, st, win, k):
        ev, off, auc = series[(arm, s, st)]
        lo, hi = (FWIN if arm == 'FedSGD' else RWIN)[win]
        m = (ev >= lo) & (ev <= hi)
        return float((off if k == 'offset' else auc)[m].mean())

    def seedvec(arm, st, win, k='offset'):
        return np.array([wval(arm, s, st, win, k) for s in SEEDS])

    per_seed = []
    for arm in ('FedSGD',) + ROUND_ARMS:
        for st in ('E', 'EVAL'):
            for win in (FWIN if arm == 'FedSGD' else RWIN):
                for k in ('offset', 'auroc'):
                    for s, v in zip(SEEDS, seedvec(arm, st, win, k)):
                        per_seed.append([arm, st, win, k, s, v])

    results = []

    def add(role, label, st, win, k, x, with_p):
        d = describe(x, with_p)
        results.append({'role': role, 'quantity': label, 'set': st, 'window': win, 'metric': k, **d})
        return d

    # ---- manipulation check ----
    auc_fw = seedvec('FedSGD', 'E', 'FW_s3050-5000', 'auroc')
    manip = add('manipulation check', 'FedSGD AUROC, window mean', 'E', 'FW_s3050-5000', 'auroc', auc_fw, False)
    manip_pass = bool(manip['mean'] >= 0.80)
    # ---- H1a ----
    fs = seedvec('FedSGD', 'E', 'FW_s3050-5000')
    h1a_cal = add('H1a calibration part', 'FedSGD offset', 'E', 'FW_s3050-5000', 'offset', fs, False)
    cal_ok = bool(abs(h1a_cal['mean']) <= 0.01 and h1a_cal['t_lo'] >= -0.015 and h1a_cal['t_hi'] <= 0.015)
    h1a_con = add('H1a contrast part (primary, C1)', 'E3 W3_r41-60 - FedSGD FW', 'E', 'W3 vs FW', 'offset',
                  seedvec('E3', 'E', 'W3_r41-60') - fs, True)
    con_ok = bool(h1a_con['mean'] < 0 and h1a_con['signflip_p'] <= 0.05)
    for w in ('R37_r37-60', 'ALL_r1-60'):
        add('H1a contrast sensitivity (descriptive)', f'E3 {w} - FedSGD FW', 'E', f'{w} vs FW', 'offset',
            seedvec('E3', 'E', w) - fs, True)
    h1a_met = bool(manip_pass and cal_ok and con_ok)
    # ---- H1b ----
    e1, e3, e5 = (seedvec(a, 'E', 'ALL_r1-60') for a in ('E1', 'E3', 'E5'))
    h1b = add('H1b', 'E5 - E1', 'E', 'ALL_r1-60', 'offset', e5 - e1, True)
    h1b_ok = bool(h1b['mean'] < 0 and h1b['signflip_p'] <= 0.05)
    order = [bool(a > b > c) for a, b, c in zip(e1, e3, e5)]
    n_order = int(sum(order))
    # ---- descriptives ----
    for st in ('E', 'EVAL'):
        for arm in ('FedSGD',) + ROUND_ARMS:
            for win in (FWIN if arm == 'FedSGD' else RWIN):
                for k in ('offset', 'auroc'):
                    add('descriptive', f'{arm}', st, win, k, seedvec(arm, st, win, k), k == 'offset')
        for prox in ('Prox0.01', 'Prox0.1'):
            for win in ('W1_r1-20', 'W2_r21-40', 'W3_r41-60', 'ALL_r1-60'):
                for k in ('offset', 'auroc'):
                    add('descriptive (FedProx vs E3)', f'{prox} - E3', st, win, k,
                        seedvec(prox, st, win, k) - seedvec('E3', st, win, k), True)
    for k in ('offset', 'auroc'):
        add('descriptive (EVAL)', 'E5 - E1', 'EVAL', 'ALL_r1-60', k,
            seedvec('E5', 'EVAL', 'ALL_r1-60', k) - seedvec('E1', 'EVAL', 'ALL_r1-60', k), True)
        add('descriptive (EVAL)', 'E3 W3_r41-60 - FedSGD FW', 'EVAL', 'W3 vs FW', k,
            seedvec('E3', 'EVAL', 'W3_r41-60', k) - seedvec('FedSGD', 'EVAL', 'FW_s3050-5000', k), True)

    if not manip_pass:
        h1a_status = 'not evaluable: FedSGD undertrained (manipulation check failed), excluded from H1a'
    else:
        h1a_status = 'met (pending Holm)' if h1a_met else 'not met (pending Holm)'
    h1b_full = bool(h1b_ok and n_order >= 6)
    if h1a_met and h1b_full:
        row = 'H1a and H1b met'
    elif h1a_met:
        row = 'H1a met, H1b not monotone'
    else:
        row = 'H1a not met (FedSGD also under-predicts)' if manip_pass else 'H1a not evaluable (FedSGD undertrained)'
    decision = {'H1a_status': h1a_status, 'H1a_manipulation_check_passed': manip_pass,
                'H1a_calibration_part_met': cal_ok, 'H1a_contrast_part_met_unadjusted': con_ok,
                'H1b_test_met_unadjusted': h1b_ok, 'H1b_ordering_E1>E3>E5_seeds': n_order,
                'H1b_ordering_per_seed': dict(zip(map(str, SEEDS), order)),
                'H1b_ordering_ge_6_of_8': n_order >= 6, 'H1b_status': ('met' if h1b_ok else 'not met') + ' (pending Holm)',
                'section7_row_pending_Holm': row,
                'note': 'p values unadjusted; Holm across H1a, H1b, H3, H4 is applied once B3 and B4 exist (C2).'}

    OUT.mkdir(parents=False, exist_ok=False)

    def wcsv(fn, header, rows):
        with open(OUT / fn, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header)
            for r in rows:
                w.writerow([repr(float(x)) if isinstance(x, (float, np.floating)) else
                            (int(x) if isinstance(x, np.integer) else x) for x in r])

    wcsv('B1_per_eval.csv', ['arm', 'seed', 'eval', 'set', 'offset', 'auroc'], per_eval)
    wcsv('B1_per_seed.csv', ['arm', 'set', 'window', 'metric', 'seed', 'value'], per_seed)
    keys = list(results[0])
    wcsv('B1_results.csv', keys, [[r[k] for k in keys] for r in results])
    rec = {'script': 'analyze_B1.py', 'script_sha256': own, 'run_at': run_at, 'protocol_sha256': frz['sha256'],
           'checks_passed': len(CHECKS), 'manipulation_check': manip, 'H1a_calibration': h1a_cal,
           'H1a_contrast_primary': h1a_con, 'H1b': h1b, 'decision': decision,
           'prevalence': {'E': float(y_E.mean()), 'EVAL': float(ys['EVAL'].mean())}}
    (OUT / 'B1_H1_and_decision.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    for r in results:
        if r['role'] != 'descriptive':
            print(f"{r['role'][:34]:34s} {r['set']:4s} {r['window']:16s} {r['quantity'][:30]:30s} {r['metric']:6s} "
                  f"mean={r['mean']:+.5f} [{r['t_lo']:+.5f}, {r['t_hi']:+.5f}] neg/pos={r['n_neg']}/{r['n_pos']} "
                  f"p={r['signflip_p']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
