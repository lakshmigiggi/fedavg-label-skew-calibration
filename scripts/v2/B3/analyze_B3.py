"""Protocol v2.1, Block B3 analysis (H3 and the B3 descriptives). Run ONCE.

Definitions (protocol Sections 2, 4, 5; clarifications C1-C6 and deviation D1 in deviation_log.md, logged before any
output existed):
  offset C(r) = mean_i sigmoid(z_i(r)) - mean_i y_i on E (BRFSS 2023, all 418,492) or on the v1 EVAL half (17,128).
  D(r) = C_outage(r) - C_control(r), same seed. Windows W1 r1-20, W2 r21-40 (outage window), W3 r41-60, ALL r1-60.
  Unit = seed (n = 8). Exact two-sided sign-flip test (2^8) and t-based 95% interval, verbatim from analyze_B1.py.
  H3 (C3): D on E, mean over rounds 21-40: mean < 0 and sign-flip p <= 0.05. UNADJUSTED; 'pending Holm' (H1a, H1b, H3,
  H4 once B4 exists).
  P1 (C4): control offset, rounds 1-60, on EVAL and on E: negative and |mean| <= 0.01.
  P2 (C5): outage-window D on E (and EVAL): negative, about pi_All(1 - pi_All)|dm|, and |mean| <= 0.0335.
  Counts-only (from the partition file and training labels): m(S), pi_S, g_a(S) for S = All and S_out (six present
  divisions); dm = m(S_out) - m(All); dlogit(pi). LA: delta = -g_a(All) added to every logit of both arms.
  delta_req: constant added to the per-sample mean logits of rounds 1-20 that makes the mean predicted probability equal
  the set's prevalence (bisection on [-5, 5], |error| < 1e-8); reported without the ratio (|delta_j| < 0.02).
Gates: own hash, protocol, pre-launch inputs, partition record, B3 run_log (16 runs, exit 0, script and inputs
unchanged), per-run config hashes/flags/client counts/availability schedule, shapes/finite logits, rounds 1-20
bit-identical between arms of each seed, outage differs from control from round 21. Refuses if analysis/ exists.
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
ARMS = ('control', 'outage')
T975 = {7: 2.364624252}
WIN = {'W1_r1-20': (1, 20), 'W2_r21-40': (21, 40), 'W3_r41-60': (41, 60), 'ALL_r1-60': (1, 60)}
OUTAGE_CLIENTS = (4, 5, 6)
V1_OUTAGE_EFFECT = 0.0335
EPS = 1e-6
FACTS = {'g_a_All': -0.0090505918, 'm_All': -1.7395159240, 'm_S_out': -1.8164673437, 'delta_m': -0.0769514197}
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


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    return float(np.log(p / (1 - p)))


def delta_req(zbar, target):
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


def counts_quantities(n, pos, members):
    n = np.asarray(n, float)[list(members)]
    p = np.clip(np.asarray(pos, float)[list(members)] / n, EPS, 1 - EPS)
    N = n.sum()
    pi = float((n * p).sum() / N)
    m = float(((n / N) * np.log(p / (1 - p))).sum())
    return {'N': int(N), 'pi': pi, 'm': m, 'logit_pi': logit(pi), 'g_a': m - logit(pi)}


def self_test():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    assert abs(exact_signflip_p(x) - 2 / 256) < 1e-15
    assert exact_signflip_p(np.array([1, -1, 1, -1, 1, -1, 1, -1.0])) == 1.0
    m, sd, lo, hi = t_interval(x)
    assert lo < m < hi and abs((hi - m) - 2.364624252 * sd / math.sqrt(8)) < 1e-15
    z = np.linspace(-3, 1, 1001)
    d = delta_req(z, 0.2)
    assert abs(sigmoid(z + d).mean() - 0.2) < 1e-8
    print('self-test PASS', flush=True)


def run_dir(arm, s):
    return HERE / 'runs' / arm / f'seed_{s}'


def prelaunch_inputs():
    """Inputs that exist before launch; hashed into B3_prelaunch_record.json and re-checked here."""
    return {'protocol_v2.md': CBM / 'protocol_v2.md', 'v2_freeze_record.json': CBM / 'v2_freeze_record.json',
            'brfss_processed.npz': BR / 'results_validation' / 'brfss_processed.npz',
            'E_2023_processed.npz': V2 / 'data' / 'E_2023_processed.npz', 'model.py': SCAFFOLD / 'src' / 'model.py',
            'v1_labels_and_split.npz': BR / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.5' / 'seed_92'
            / 'standard' / 'labels_and_split.npz',
            'natural_partition.npz': V2 / 'partitions' / 'natural' / 'brfss_census_divisions.npz',
            'natural_partition_record.json': V2 / 'partitions' / 'natural' / 'partition_record.json',
            'make_B3_partition.py': HERE / 'make_B3_partition.py'}


def main():
    if OUT.exists():
        print('REFUSED: analysis/ already exists (B3 analysis is run once).')
        return 2
    self_test()
    run_at = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')
    pre = json.loads((HERE / 'B3_prelaunch_record.json').read_text())
    own = sha256(Path(__file__))
    check(own == pre['analyze_B3.py'], f'analysis script unchanged since pre-launch record ({own[:12]})')
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    check(sha256(CBM / 'protocol_v2.md') == frz['sha256'], 'protocol_v2.md matches v2_freeze_record.json')
    paths = prelaunch_inputs()
    bad = [k for k, v in paths.items() if sha256(v) != pre['inputs'][k]]
    check(set(paths) == set(pre['inputs']) and not bad,
          f'all {len(paths)} pre-launch inputs unchanged' + (f' (differ: {bad[:5]})' if bad else ''))
    prec = json.loads(paths['natural_partition_record.json'].read_text())
    check(prec['matches_prefreeze_facts'] is True and prec['partition_sha256'] == pre['inputs']['natural_partition.npz']
          and prec['script_sha256'] == pre['inputs']['make_B3_partition.py'],
          'partition record: matches pre-freeze facts; file and builder hashes agree')
    rl = json.loads((HERE / 'run_log.json').read_text())
    check(len(rl['runs']) == 16 and all(r['exit_code'] == 0 for r in rl['runs'])
          and rl['smoke'] == {'rounds': None, 'jobs': None}, 'B3 run_log: 16 full runs, all exit code 0')
    check(rl['all_script_unchanged'] and rl['inputs_unchanged'] and rl['train_script_sha256_at_start'] ==
          pre['train_B3.py'] and rl['driver_sha256'] == pre['run_B3_batch.py'],
          'B3 run_log: training script, driver and inputs unchanged')
    check({(r['arm'], r['seed']) for r in rl['runs']} == {(a, s) for a in ARMS for s in SEEDS}, 'B3: 2 arms x 8 seeds')

    with np.load(paths['v1_labels_and_split.npz']) as z:
        y_val = z['y_val'].astype(np.int64); ev_idx = z['ev_idx'].copy()
    with np.load(paths['brfss_processed.npz']) as z:
        y_train = z['y_train'].astype(np.int64)            # training labels only, for counts
    with np.load(paths['E_2023_processed.npz']) as z:
        y_E = z['y_E'].astype(np.int64)
    check(len(y_val) == 34254 and len(ev_idx) == 17128 and len(y_E) == 418492 and int(y_E.sum()) == 59786,
          'labels: validation 34,254, EVAL half 17,128, E n = 418,492 with 59,786 positive')
    ys = {'E': y_E, 'EVAL': y_val[ev_idx]}
    with np.load(paths['natural_partition.npz']) as q:
        parts = [q[f'client_{i}_indices'].copy() for i in range(9)]
        excl = q['excluded_indices'].copy()
    n = [len(p) for p in parts]
    pos = [int(y_train[p].sum()) for p in parts]
    check(sum(n) == 236049 and len(excl) == 3728 and int(y_train[excl].sum()) == 747,
          'partition: 9 divisions, N = 236,049; 3,728 excluded rows (747 positive)')
    prev = np.array(pos) / np.array(n)
    check(sorted(np.argsort(-prev, kind='stable')[:3].tolist()) == sorted(OUTAGE_CLIENTS),
          'outage clients 4, 5, 6 (divisions 5, 6, 7) are the three highest training prevalence')
    present = [c for c in range(9) if c not in OUTAGE_CLIENTS]
    qa, qo = counts_quantities(n, pos, range(9)), counts_quantities(n, pos, present)
    cq = {'pi_All': qa['pi'], 'logit_pi_All': qa['logit_pi'], 'm_All': qa['m'], 'g_a_All': qa['g_a'],
          'pi_S_out': qo['pi'], 'logit_pi_S_out': qo['logit_pi'], 'm_S_out': qo['m'], 'g_a_S_out': qo['g_a'],
          'S_out_share_of_N': qo['N'] / qa['N'], 'delta_m': qo['m'] - qa['m'],
          'delta_logit_pi': qo['logit_pi'] - qa['logit_pi'], 'delta_pi': qo['pi'] - qa['pi']}
    cq['LA_delta'] = -cq['g_a_All']
    cq['P2_predicted_abs_D'] = qa['pi'] * (1 - qa['pi']) * abs(cq['delta_m'])
    check(all(abs(cq[k] - v) <= 1e-9 for k, v in FACTS.items()),
          'counts-only g_a(All), m(All), m(S_out), dm reproduce the pre-freeze facts to 1e-9')
    delta = cq['LA_delta']

    per_round = []                       # arm, seed, round, set, offset, offset_LA, auroc
    series = {}                          # (arm, seed, set) -> dict of arrays
    dreq = []                            # arm, seed, set, delta_req
    bytes_sha = {}                       # (arm, seed, set) -> (sha of rounds 1-20 logits, sha of round 21 logits)
    for arm in ARMS:
        for s in SEEDS:
            rd = run_dir(arm, s)
            cfg = json.loads((rd / 'config.json').read_text())
            check(cfg['script_sha256'] == pre['train_B3.py'] and cfg['arm'] == arm and cfg['args']['seed'] == s
                  and cfg['args']['local_epochs'] == 3 and cfg['args']['rounds'] == 60
                  and cfg['partition_sha256'] == pre['natural_partition.npz']
                  and cfg['data_sha256'] == pre['brfss_processed.npz'] and cfg['E_sha256'] == pre['E_2023_processed.npz']
                  and cfg['model_py_sha256'] == pre['model.py'] and cfg['test_data_loaded'] is False
                  and cfg['E_labels_loaded'] is False and cfg['torch_threads'] == 1,
                  f'{arm} s{s}: script/partition/data/E/model hashes, E=3, 60 rounds, test and E labels not loaded, 1 thread')
            check(cfg['client_sizes'] == n and cfg['client_positives'] == pos, f'{arm} s{s}: client counts reproduce')
            exp_sched = [present if (arm == 'outage' and 21 <= r <= 40) else list(range(9)) for r in range(1, 61)]
            check(cfg['clients_trained_per_round'] == exp_sched,
                  f'{arm} s{s}: availability = ' + ('divisions 5, 6, 7 absent in rounds 21-40 only' if arm == 'outage'
                                                    else 'all 9 divisions every round'))
            with np.load(rd / 'round_logits.npz') as z:
                rr, zv, ze = z['rounds'], z['logits_val'], z['logits_E']
            check(np.array_equal(rr, np.arange(1, 61)) and zv.shape == (60, 34254) and ze.shape == (60, 418492)
                  and np.isfinite(zv).all() and np.isfinite(ze).all(), f'{arm} s{s}: 60 rounds of finite logits on EVAL and E')
            for st, Z in (('E', ze), ('EVAL', np.ascontiguousarray(zv[:, ev_idx]))):
                y = ys[st]
                bytes_sha[(arm, s, st)] = (hashlib.sha256(np.ascontiguousarray(Z[:20]).tobytes()).hexdigest(),
                                           hashlib.sha256(np.ascontiguousarray(Z[20]).tobytes()).hexdigest())
                off = np.empty(60); offla = np.empty(60); auc = np.empty(60)
                for i in range(60):
                    zi = Z[i].astype(np.float64)
                    off[i] = sigmoid(zi).mean() - y.mean()
                    offla[i] = sigmoid(zi + delta).mean() - y.mean()
                    auc[i] = roc_auc_score(y, zi)
                    per_round.append([arm, s, i + 1, st, off[i], offla[i], auc[i]])
                series[(arm, s, st)] = {'offset': off, 'offset_LA': offla, 'auroc': auc}
                dreq.append([arm, s, st, delta_req(Z[:20].astype(np.float64).mean(axis=0), float(y.mean()))])
            del zv, ze
            print(f'computed {arm} s{s}', flush=True)
    for s in SEEDS:
        c = [bytes_sha[('control', s, st)] for st in ('E', 'EVAL')]
        o = [bytes_sha[('outage', s, st)] for st in ('E', 'EVAL')]
        check(all(a[0] == b[0] for a, b in zip(c, o)),
              f's{s}: control and outage logits bit-identical in rounds 1-20 (SHA-256 of raw bytes, E and EVAL)')
        check(all(a[1] != b[1] for a, b in zip(c, o)), f's{s}: outage logits differ from control at round 21')
    check(all(np.isfinite(r[3]) for r in dreq), 'delta_req found by bisection for every run and set')

    def wv(arm, st, win, k='offset'):
        lo, hi = WIN[win]
        return np.array([float(series[(arm, s, st)][k][lo - 1:hi].mean()) for s in SEEDS])

    def dv(st, win, k='offset'):
        return wv('outage', st, win, k) - wv('control', st, win, k)

    per_seed = []
    for arm in ARMS:
        for st in ('E', 'EVAL'):
            for win in WIN:
                for k in ('offset', 'offset_LA', 'auroc'):
                    for s, v in zip(SEEDS, wv(arm, st, win, k)):
                        per_seed.append([arm, st, win, k, s, v])
    for st in ('E', 'EVAL'):
        for win in WIN:
            for k in ('offset', 'offset_LA', 'auroc'):
                for s, v in zip(SEEDS, dv(st, win, k)):
                    per_seed.append(['D = outage - control', st, win, k, s, v])

    results = []

    def add(role, label, st, win, k, x, with_p):
        d = describe(x, with_p)
        results.append({'role': role, 'quantity': label, 'set': st, 'window': win, 'metric': k, **d})
        return d

    h3 = add('H3', 'D = outage - control', 'E', 'W2_r21-40', 'offset', dv('E', 'W2_r21-40'), True)
    h3_met = bool(h3['mean'] < 0 and h3['signflip_p'] <= 0.05)
    p1 = {st: add('P1 (descriptive)', 'control offset', st, 'ALL_r1-60', 'offset', wv('control', st, 'ALL_r1-60'), True)
          for st in ('EVAL', 'E')}
    p2 = {st: add('P2 (descriptive)', 'D = outage - control', st, 'W2_r21-40', 'offset', dv(st, 'W2_r21-40'), True)
          for st in ('E', 'EVAL')}
    for st in ('E', 'EVAL'):
        for win in WIN:
            for k in ('offset', 'offset_LA', 'auroc'):
                add('descriptive (D)', 'D = outage - control', st, win, k, dv(st, win, k), True)
        for arm in ARMS:
            for win in WIN:
                for k in ('offset', 'offset_LA', 'auroc'):
                    add('descriptive (arm)', arm, st, win, k, wv(arm, st, win, k), k != 'auroc')
                add('descriptive (LA)', f'{arm} |C_LA| - |C_raw|', st, win, 'abs_offset_change',
                    np.abs(wv(arm, st, win, 'offset_LA')) - np.abs(wv(arm, st, win, 'offset')), True)
        for arm in ARMS:
            add('descriptive (delta_req)', f'{arm} delta_req (mean logits r1-20)', st, 'W1_r1-20', 'delta_req',
                np.array([r[3] for r in dreq if r[0] == arm and r[2] == st]), False)

    p1_holds = {st: bool(p1[st]['mean'] < 0 and abs(p1[st]['mean']) <= 0.01) for st in p1}
    p2_info = {st: {'mean': p2[st]['mean'], 'negative': bool(p2[st]['mean'] < 0),
                    'abs_le_v1_outage_effect_0.0335': bool(abs(p2[st]['mean']) <= V1_OUTAGE_EFFECT),
                    'predicted_abs_D_pi(1-pi)|dm|': cq['P2_predicted_abs_D'],
                    'ratio_abs_mean_to_prediction': abs(p2[st]['mean']) / cq['P2_predicted_abs_D']} for st in p2}
    decision = {'H3_status': ('met' if h3_met else 'not met') + ' (pending Holm)', 'H3_met_unadjusted': h3_met,
                'section7_row_pending_Holm': 'H3 met' if h3_met else 'H3 not met',
                'section7_consequence': ('The outage effect generalises to geographic clients.' if h3_met else
                                         'Reported, including whether g_a(All) was near zero as predicted.'),
                'g_a_All_near_zero': {'g_a_All': cq['g_a_All'], 'abs_lt_0.02': bool(abs(cq['g_a_All']) < 0.02)},
                'P1_holds': p1_holds, 'P2': p2_info,
                'delta_req_ratio': 'not reported: |delta_j| = %.5f < 0.02 (protocol Section 5)' % abs(cq['LA_delta']),
                'note': 'p values unadjusted; Holm across H1a, H1b, H3, H4 is applied once B4 exists.'}

    OUT.mkdir(parents=False, exist_ok=False)

    def wcsv(fn, header, rows):
        with open(OUT / fn, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header)
            for r in rows:
                w.writerow([repr(float(x)) if isinstance(x, (float, np.floating)) else
                            (int(x) if isinstance(x, np.integer) else x) for x in r])

    wcsv('B3_per_round.csv', ['arm', 'seed', 'round', 'set', 'offset', 'offset_LA', 'auroc'], per_round)
    wcsv('B3_per_seed.csv', ['arm', 'set', 'window', 'metric', 'seed', 'value'], per_seed)
    wcsv('B3_delta_req.csv', ['arm', 'seed', 'set', 'delta_req'], dreq)
    keys = list(results[0])
    wcsv('B3_results.csv', keys, [[r[k] for k in keys] for r in results])
    rec = {'script': 'analyze_B3.py', 'script_sha256': own, 'run_at': run_at, 'protocol_sha256': frz['sha256'],
           'checks_passed': len(CHECKS), 'H3': h3, 'P1': p1, 'P2': p2, 'counts_only': cq, 'decision': decision,
           'prevalence': {'E': float(y_E.mean()), 'EVAL': float(ys['EVAL'].mean())}}
    (OUT / 'B3_H3_and_decision.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    for r in results:
        if r['role'] != 'descriptive (arm)':
            print(f"{r['role'][:24]:24s} {r['set']:4s} {r['window']:10s} {r['quantity'][:36]:36s} {r['metric'][:17]:17s} "
                  f"mean={r['mean']:+.5f} [{r['t_lo']:+.5f}, {r['t_hi']:+.5f}] neg/pos={r['n_neg']}/{r['n_pos']} "
                  f"p={r['signflip_p']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
