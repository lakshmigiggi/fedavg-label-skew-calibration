"""Protocol v2.1, Block B2 analysis. Written and hashed before any B2 run; executed once, after all 24 runs exit 0.

Implements protocol_v2.md:
  Section 2  g_a(All) from training counts (p_k clipped to [1e-6, 1-1e-6]); LA adds delta = -g_a(All) to every logit;
             offset C(r) = mean_i p_i(r) - mean_i y_i (p from saved logits, float64).
  Section 5  PRIMARY H2: per run Q = mean_{r=41..60} (|C_LA(r)| - |C_raw(r)|) on E; seed value = mean of Q over alpha;
             success = mean Q < 0 AND exact two-sided sign-flip p <= 0.05 AND t-interval upper limit < 0.
             The ~+0.008 E-vs-training prevalence difference is reported alongside.
             Pre-specified sensitivity: the same Q on the 2025 EVAL half (not part of the success criterion).
  Descriptive: windows 1-20 / 21-40 / 41-60 of C_raw, C_LA and |C_LA| - |C_raw| on E and EVAL (alpha-averaged
             seed values and per alpha); AUROC (LA is monotone, so AUROC is the same raw and LA);
             delta_req / delta_j per run (delta_req by bisection on [-5, 5] to |error| < 1e-8 on the mean logits of
             rounds 1-20, target = that set's own prevalence; ratio omitted when |delta_j| < 0.02);
             correlation (Pearson, n = 24 cells) of g_a(All) with the raw offset, each window and set.
  Section 7  decision row for H2.
Statistics: exact sign-flip (2^8) and t-interval copied verbatim from g1a_lib.py (as in A3).
Reads: run outputs, the 2025 validation labels (y_val) and training labels (y_train), E labels. Never the test split.
Writes analysis/ (refuses if it exists).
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

HERE = Path(__file__).resolve().parent              # .../results_v2/B2
V2 = HERE.parent
BRFSS = V2.parent
CBM = Path(r'F:\Research_work2\cbm_v10')
PROTOCOL = CBM / 'protocol_v2.md'
FREEZE = CBM / 'v2_freeze_record.json'
DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
E_FILE = V2 / 'data' / 'E_2023_processed.npz'
V1_SPLIT = BRFSS / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz'
PRELAUNCH = HERE / 'B2_prelaunch_record.json'
RUN_LOG = HERE / 'run_log.json'
OUT = HERE / 'analysis'
SEEDS = [202, 212, 222, 232, 242, 252, 262, 272]
ALPHAS = ['0.2', '0.5', '1']
WIN = {'W1_r1-20': (1, 20), 'W2_r21-40': (21, 40), 'W3_r41-60': (41, 60)}
T975 = {7: 2.364624252}
IST = timezone(timedelta(hours=5, minutes=30))
CHECKS = []


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def check(cond, msg):
    CHECKS.append(('PASS' if cond else 'FAIL', msg))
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


def logit(p):
    return math.log(p / (1 - p))


def g_a_all(n, pos):
    n = np.asarray(n, float)
    p = np.clip(np.asarray(pos, float) / n, 1e-6, 1 - 1e-6)
    N = n.sum()
    pi = float((n * p).sum() / N)
    return float(((n / N) * np.log(p / (1 - p))).sum() - logit(pi))


def delta_req(zbar, target):
    """Constant added to every logit so that mean sigmoid(zbar + d) == target; bisection on [-5, 5], |err| < 1e-8."""
    f = lambda d: float(sigmoid(zbar + d).mean() - target)
    lo, hi = -5.0, 5.0
    flo, fhi = f(lo), f(hi)
    if not (flo < 0 < fhi):
        return float('nan'), float('nan')
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-8:
            return mid, fm
        if fm < 0:
            lo = mid
        else:
            hi = mid
    raise RuntimeError('bisection did not reach |error| < 1e-8')


def self_test():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    assert abs(exact_signflip_p(x) - 2 / 256) < 1e-15
    assert exact_signflip_p(np.array([1, -1, 1, -1, 1, -1, 1, -1.0])) == 1.0
    m, sd, lo, hi = t_interval(x)
    assert lo < m < hi and abs((hi - m) - 2.364624252 * sd / math.sqrt(8)) < 1e-15
    z = np.random.default_rng(0).normal(-2, 1, 5000)
    d, err = delta_req(z, 0.15)
    assert abs(err) < 1e-8 and abs(sigmoid(z + d).mean() - 0.15) < 1e-8
    # g_a: one client -> 0; two equal-prevalence clients -> 0; skewed -> negative
    assert abs(g_a_all([100], [15])) < 1e-12 and abs(g_a_all([100, 300], [15, 45])) < 1e-12
    assert g_a_all([100, 100], [2, 50]) < 0
    print('self-test PASS', flush=True)


def wmean(v, lo, hi):
    return float(np.mean(np.asarray(v, float)[lo - 1:hi]))


def main():
    if OUT.exists():
        print('REFUSED: analysis/ exists (the B2 analysis is executed once)')
        return 2
    self_test()
    me = sha256(Path(__file__))
    pre = json.loads(PRELAUNCH.read_text())
    check(pre['analyze_B2.py'] == me, f'analysis script unchanged since pre-launch record ({me[:12]})')
    frz = json.loads(FREEZE.read_text())
    check(sha256(PROTOCOL) == frz['sha256'], 'protocol_v2.md matches v2_freeze_record.json')
    log = json.loads(RUN_LOG.read_text())
    check(len(log['runs']) == 24 and log['all_exit_zero'], 'run_log: 24 runs, all exit code 0')
    check(log['all_script_unchanged'] and log['inputs_unchanged'], 'run_log: training script and inputs unchanged')
    check(log['train_script_sha256_at_start'] == pre['train_B2.py'], 'training script hash equals pre-launch record')

    with np.load(DATA_FILE, allow_pickle=False) as d:
        y_val = d['y_val'].astype(np.float64).reshape(-1)
        y_train = d['y_train'].astype(np.int64).reshape(-1)
    with np.load(E_FILE, allow_pickle=False) as d:
        y_E = d['y_E'].astype(np.float64).reshape(-1)
    rs = np.random.default_rng(20251014)
    fi, ei = [], []
    for cls in (0, 1):
        ix = np.flatnonzero(y_val.astype(int) == cls)
        rs.shuffle(ix)
        h = len(ix) // 2
        fi.append(ix[:h]); ei.append(ix[h:])
    ev_idx = np.sort(np.concatenate(ei))
    with np.load(V1_SPLIT, allow_pickle=False) as z:
        check(np.array_equal(z['ev_idx'], ev_idx), 'EVAL half re-derived (rng 20251014) equals protocol-v1 ev_idx')
    y_EV = y_val[ev_idx]
    sets = {'E': y_E, 'EVAL': y_EV}
    prev = {k: float(v.mean()) for k, v in sets.items()}
    pi_train = float(y_train.mean())
    check(len(y_E) == 418492 and int(y_E.sum()) == 59786, 'E: n = 418,492, 59,786 positive (protocol Section 3)')

    per_run = {}
    for a in ALPHAS:
        for s in SEEDS:
            rd = HERE / 'runs' / f'a{a}' / f'seed_{s}'
            cfg = json.loads((rd / 'config.json').read_text())
            tag = f'a{a} s{s}'
            check(cfg['test_data_loaded'] is False and cfg['E_labels_loaded'] is False and cfg['torch_threads'] == 1,
                  f'{tag}: test not loaded, E labels not loaded in training, 1 thread')
            check(cfg['script_sha256'] == pre['train_B2.py'] and cfg['data_sha256'] == pre['brfss_processed.npz']
                  and cfg['E_sha256'] == pre['E_2023_processed.npz']
                  and cfg['partition_sha256'] == pre['partitions'][f'a{a}/seed{s}'],
                  f'{tag}: script, data, E and partition hashes equal pre-launch record')
            with np.load(cfg['partition_file'], allow_pickle=False) as q:
                parts = [q[f'client_{i}_indices'] for i in range(10)]
            n_k = [len(p) for p in parts]
            pos_k = [int(y_train[p].sum()) for p in parts]
            check(n_k == cfg['client_sizes'] and pos_k == cfg['client_positives'], f'{tag}: client counts reproduce')
            ga = g_a_all(n_k, pos_k)
            dj = -ga
            with np.load(rd / 'round_logits.npz', allow_pickle=False) as z:
                zv = z['logits_val'].astype(np.float64)
                zE = z['logits_E'].astype(np.float64)
                rounds = z['rounds']
            check(zv.shape == (60, len(y_val)) and zE.shape == (60, len(y_E)) and np.array_equal(rounds, np.arange(1, 61))
                  and np.isfinite(zv).all() and np.isfinite(zE).all(), f'{tag}: 60 rounds of finite logits on EVAL and E')
            zs = {'E': zE, 'EVAL': zv[:, ev_idx]}
            rec = {'alpha': a, 'seed': s, 'g_a_all': ga, 'delta_j': dj}
            for k, Z in zs.items():
                y = sets[k]
                c_raw = sigmoid(Z).mean(axis=1) - y.mean()
                c_la = sigmoid(Z + dj).mean(axis=1) - y.mean()
                auc = np.array([roc_auc_score(y, Z[r]) for r in range(60)])
                rec[k] = {'c_raw': c_raw, 'c_la': c_la, 'absdiff': np.abs(c_la) - np.abs(c_raw), 'auroc': auc}
                dr, err = delta_req(Z[:20].mean(axis=0), prev[k])
                rec[k]['delta_req'] = dr
                rec[k]['delta_req_err'] = err
                rec[k]['ratio'] = (dr / dj) if abs(dj) >= 0.02 else float('nan')
            per_run[(a, s)] = rec
            del zv, zE, zs

    # ---- seed-level values ----
    def seedvals(fn):
        return np.array([np.mean([fn(per_run[(a, s)]) for a in ALPHAS]) for s in SEEDS])

    Q_E = seedvals(lambda r: wmean(r['E']['absdiff'], 41, 60))
    Q_EV = seedvals(lambda r: wmean(r['EVAL']['absdiff'], 41, 60))
    h2 = describe(Q_E, with_p=True)
    sens = describe(Q_EV, with_p=True)
    h2_met = bool(h2['mean'] < 0 and h2['signflip_p'] <= 0.05 and h2['t_hi'] < 0)

    rows = [{'quantity': 'H2 Q = mean_r41-60(|C_LA| - |C_raw|), seed = mean over alpha', 'set': 'E',
             'window': 'W3_r41-60', 'role': 'PRIMARY', **h2},
            {'quantity': 'H2 sensitivity Q (same definition)', 'set': 'EVAL', 'window': 'W3_r41-60',
             'role': 'pre-specified sensitivity', **sens}]
    for k in ('E', 'EVAL'):
        for wn, (lo, hi) in WIN.items():
            for name, key in (('raw offset C_raw', 'c_raw'), ('LA offset C_LA', 'c_la'),
                              ('|C_LA| - |C_raw|', 'absdiff'), ('AUROC (raw = LA)', 'auroc')):
                rows.append({'quantity': f'{name}, mean over alpha', 'set': k, 'window': wn, 'role': 'descriptive',
                             **describe(seedvals(lambda r: wmean(r[k][key], lo, hi)), with_p=(key != 'auroc'))})
                for a in ALPHAS:
                    v = np.array([wmean(per_run[(a, s)][k][key], lo, hi) for s in SEEDS])
                    rows.append({'quantity': f'{name}, alpha={a}', 'set': k, 'window': wn, 'role': 'descriptive',
                                 **describe(v, with_p=(key != 'auroc'))})
    for k in ('E', 'EVAL'):
        for a in ALPHAS:
            for nm, fld in (('delta_req (rounds 1-20 mean logits)', 'delta_req'), ('delta_req / delta_j', 'ratio')):
                v = np.array([per_run[(a, s)][k][fld] for s in SEEDS])
                rows.append({'quantity': f'{nm}, alpha={a}', 'set': k, 'window': 'W1_r1-20', 'role': 'descriptive',
                             **describe(v)})
    for a in ALPHAS:
        v = np.array([per_run[(a, s)]['delta_j'] for s in SEEDS])
        rows.append({'quantity': f'delta_j = -g_a(All), alpha={a}', 'set': 'training counts', 'window': '-',
                     'role': 'descriptive', **describe(v)})
    corr = {}
    ga_cells = np.array([per_run[(a, s)]['g_a_all'] for a in ALPHAS for s in SEEDS])
    for k in ('E', 'EVAL'):
        for wn, (lo, hi) in WIN.items():
            off = np.array([wmean(per_run[(a, s)][k]['c_raw'], lo, hi) for a in ALPHAS for s in SEEDS])
            corr[f'{k} {wn}'] = float(np.corrcoef(ga_cells, off)[0, 1])

    OUT.mkdir()
    flds = ['quantity', 'set', 'window', 'role', 'n', 'mean', 'sd', 't_lo', 't_hi', 'n_neg', 'n_pos', 'min', 'max',
            'signflip_p']
    with open(OUT / 'B2_results.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=flds)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / 'B2_per_run.csv', 'x', newline='', encoding='utf-8') as f:
        hdr = ['alpha', 'seed', 'g_a_all', 'delta_j']
        for k in ('E', 'EVAL'):
            hdr += [f'{k}_Q_r41-60', f'{k}_delta_req', f'{k}_delta_req_err', f'{k}_ratio']
            for wn in WIN:
                hdr += [f'{k}_c_raw_{wn}', f'{k}_c_la_{wn}', f'{k}_auroc_{wn}']
        w = csv.writer(f)
        w.writerow(hdr)
        for a in ALPHAS:
            for s in SEEDS:
                r = per_run[(a, s)]
                row = [a, s, repr(r['g_a_all']), repr(r['delta_j'])]
                for k in ('E', 'EVAL'):
                    row += [repr(wmean(r[k]['absdiff'], 41, 60)), repr(r[k]['delta_req']), repr(r[k]['delta_req_err']),
                            repr(r[k]['ratio'])]
                    for lo, hi in WIN.values():
                        row += [repr(wmean(r[k]['c_raw'], lo, hi)), repr(wmean(r[k]['c_la'], lo, hi)),
                                repr(wmean(r[k]['auroc'], lo, hi))]
                w.writerow(row)
    with open(OUT / 'B2_per_round.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['alpha', 'seed', 'set', 'round', 'c_raw', 'c_la', 'auroc'])
        for (a, s), r in per_run.items():
            for k in ('E', 'EVAL'):
                for i in range(60):
                    w.writerow([a, s, k, i + 1, repr(float(r[k]['c_raw'][i])), repr(float(r[k]['c_la'][i])),
                                repr(float(r[k]['auroc'][i]))])
    with open(OUT / 'B2_per_seed.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'Q_E_r41-60', 'Q_EVAL_r41-60'])
        for s, qe, qv in zip(SEEDS, Q_E, Q_EV):
            w.writerow([s, repr(float(qe)), repr(float(qv))])
    res = {'script': 'analyze_B2.py', 'script_sha256': me, 'run_at': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_sha256': frz['sha256'], 'checks_passed': sum(c[0] == 'PASS' for c in CHECKS), 'checks': CHECKS,
           'H2_primary_E': h2, 'H2_sensitivity_EVAL': sens,
           'H2_met': h2_met,
           'H2_success_rule': 'mean Q < 0 and exact sign-flip p <= 0.05 and t-interval upper limit < 0',
           'decision_row': ('H2 met: LA is presented as a prospectively validated, counts-only correction.' if h2_met else
                            'H2 not met: LA is reported as not validated externally; the paper stays a '
                            'mechanism-and-diagnosis paper.'),
           'prevalence': {'training_2025': pi_train, 'EVAL_2025': prev['EVAL'], 'E_2023': prev['E'],
                          'E_minus_training': prev['E'] - pi_train, 'E_minus_EVAL': prev['E'] - prev['EVAL']},
           'corr_g_a_vs_raw_offset_n24': corr}
    (OUT / 'B2_H2_and_decision.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != 'checks'}, indent=1))
    for r in rows:
        print(f"{r['role'][:12]:12s} {r['set']:5s} {r['window']:10s} {r['quantity'][:52]:52s} mean={r['mean']:+.5f} "
              f"[{r['t_lo']:+.5f}, {r['t_hi']:+.5f}] neg/pos={r['n_neg']}/{r['n_pos']} p={r['signflip_p']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
