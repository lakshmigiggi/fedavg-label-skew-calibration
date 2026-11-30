#!/usr/bin/env python3
"""Synthetic tests for confirmatory_primary_analysis.py. Uses only fabricated fixtures in a temp folder; touches no real data.
Run: python test_confirmatory_primary_synthetic.py [path/to/confirmatory_primary_analysis.py]"""
import contextlib
import csv
import io
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent if len(sys.argv) > 1 else HERE))
import confirmatory_primary_analysis as M  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print('FAIL', msg)


SIZES = np.array([900, 1200, 3000, 500, 800, 2500, 700, 1500, 600, 1000], float)
RATES = np.array([0.55, 0.40, 0.04, 0.30, 0.70, 0.08, 0.02, 0.12, 0.20, 0.60])   # top-4 prevalence: 4, 9, 0, 1
ABSENT = sorted(int(i) for i in np.argsort(-RATES, kind='stable')[:4])
PRESENT = sorted(set(range(10)) - set(ABSENT))
POS = RATES * SIZES
G_TRUE = float(POS.sum() / SIZES.sum() - POS[PRESENT].sum() / SIZES[PRESENT].sum())
ALPHAS, SEEDS = ['0.2', '0.5', '1'], [11, 12, 13, 14, 15, 16, 17, 18]


def write_run(root, alpha, seed, arm, delta, er_shift=0.0, noise=None, rng=None):
    d = Path(root) / f'a{alpha}' / f'seed_{seed}'
    (d / 'standard').mkdir(parents=True, exist_ok=True)
    rng = rng or np.random.default_rng(seed * 7 + int(float(alpha) * 10))
    base = 0.08 + 0.0005 * np.arange(60) + 0.001 * np.sin(np.arange(60) + seed)
    mp = base.copy()
    ece = 0.06 + 0.0003 * np.arange(60)
    brier = 0.11 + 0.0001 * np.arange(60)
    rec = np.where(np.arange(60) >= 20, 0.5 + 0.001 * np.arange(60), np.nan)
    f1 = np.where(np.arange(60) >= 20, 0.3 + 0.001 * np.arange(60), np.nan)
    if arm == 'outage':
        mp[20:40] += delta
        mp[40:50] += er_shift
        ece[20:40] += abs(delta)
    y = (np.random.default_rng(5).random(2000) < 0.15).astype(int)
    ev = np.arange(0, 2000, 2)
    np.savez(d / 'standard' / 'labels_and_split.npz', y_val=y, ev_idx=ev, fit_idx=np.arange(1, 2000, 2))
    prev_eval = float(y[ev].mean())
    mp_store = mp + prev_eval - 0.15  # arbitrary offset: CITL = mp_store - prev_eval = mp - 0.15 (cancels in D)
    with (d / 'standard' / 'history.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['round', 'available_clients', 'pcr_mean_pred', 'pcr_ece', 'pcr_brier', 'pcr_frozen_val_recall', 'pcr_frozen_val_f1'])
        for t in range(60):
            av = PRESENT if (arm == 'outage' and 20 <= t < 40) else list(range(10))
            w.writerow([t + 1, ' '.join(map(str, av)), repr(float(mp_store[t])), repr(float(ece[t])), repr(float(brier[t])),
                        'nan' if np.isnan(rec[t]) else repr(float(rec[t])), 'nan' if np.isnan(f1[t]) else repr(float(f1[t]))])
    cfg = {'args': {'seed': seed, 'schedule_file': 'x.json' if arm == 'outage' else None, **{k: v for k, v in M.EXPECTED_ARGS.items()}},
           'python': '3.13.14', 'torch': '2.14.0+cpu', 'numpy': '2.5.2', 'data_sha256': 'synthetic', 'partition_sha256': 'p',
           'client_sizes': SIZES.tolist(), 'client_positive_rate': RATES.tolist(), 'test_data_loaded': False}
    (d / 'config.json').write_text(json.dumps(cfg))
    return mp_store - prev_eval


def build(tmp, deltas, er_shift=0.0):
    o, c = Path(tmp) / 'out', Path(tmp) / 'ctl'
    citl = {}
    for al in ALPHAS:
        for sd in SEEDS:
            citl[(al, sd, 'outage')] = write_run(o, al, sd, 'outage', deltas[(al, sd)], er_shift)
            citl[(al, sd, 'control')] = write_run(c, al, sd, 'control', 0.0)
    return o, c, citl


def run(argv):
    M.READ.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            rc = M.main(argv)
        except SystemExit as e:
            rc = e.code if e.code is not None else 0
    return rc, buf.getvalue()


def base_argv(o, c, out, extra=()):
    return ['--outage-root', str(o), '--control-root', str(c), '--seeds', *map(str, SEEDS), '--out-dir', str(out),
            '--allow-nonconfirmatory-seeds', *extra]


def readcsv(p):
    return list(csv.DictReader(open(p, newline='')))


def find(rows, scope, metric, window):
    return next(r for r in rows if r['scope'] == scope and r['metric'] == metric and r['window'] == window)


# ---------------------------------------------------------------- unit tests of the statistics
check(max(abs(M.T975[d] - sps.t.ppf(0.975, d)) for d in M.T975) < 1e-8, 't table matches scipy')
x = np.array([-0.03, -0.02, -0.04, -0.01, -0.05, -0.035, -0.025, -0.045])
s = M.stats(x, 'unit')
lo, hi = sps.t.interval(0.95, 7, loc=x.mean(), scale=sps.sem(x))
check(abs(s['mean'] - x.mean()) < 1e-15 and abs(s['sd'] - x.std(ddof=1)) < 1e-15, 'mean and SD')
check(abs(s['t_lo'] - lo) < 1e-8 and abs(s['t_hi'] - hi) < 1e-8, 't interval matches scipy')
check(abs(s['signflip_p'] - 2 / 256) < 1e-12, 'all-negative n=8 gives p = 2/256')
check(s['n_neg'] == 8 and s['n_pos'] == 0, 'sign counts')
xm = np.array([-0.03, 0.02, -0.04, 0.01, -0.05, 0.035, -0.025, -0.045])
cnt = sum(1 for sg in itertools.product([-1, 1], repeat=8) if abs(sum(a * b for a, b in zip(sg, xm)) / 8) >= abs(xm.mean()) - 1e-15)
check(abs(M.stats(xm, 'u2')['signflip_p'] - cnt / 256) < 1e-12, 'sign-flip p equals independent brute-force count')
check(M.stats(x, 'unit')['boot_lo'] == M.stats(x, 'unit')['boot_hi'] or M.stats(x, 'unit')['boot_lo'] == s['boot_lo'], 'bootstrap deterministic per label')
rng = np.random.default_rng([M.BOOT_SEED, __import__('zlib').crc32(b'unit')])
bm = x[rng.integers(0, 8, size=(M.BOOT, 8))].mean(axis=1)
check(abs(s['boot_lo'] - np.percentile(bm, 2.5)) < 1e-15 and abs(s['boot_hi'] - np.percentile(bm, 97.5)) < 1e-15, 'bootstrap interval equals manual recomputation')
check(np.allclose(M.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]), 'Holm hand-computed values')
check(M.stats(np.full(8, -0.03) + np.linspace(-1e-4, 1e-4, 8), 'rel')['relevance_boot'], 'relevance flag true for D about -0.03')
check(not M.stats(np.linspace(-0.001, 0.001, 8), 'rel2')['relevance_boot'], 'relevance flag false for D about 0')
check(M.stats(np.linspace(-0.0004, 0.0004, 8), 'eq')['equiv_boot'], 'equivalence flag true for tiny D')
check(not M.stats(np.linspace(-0.02, 0.02, 8), 'eq2')['equiv_boot'], 'equivalence flag false for wide D')
try:
    M.stats(np.arange(21.0), 'big')
    check(False, 'n>20 refused')
except ValueError:
    check(True, 'n>20 refused')

# ---------------------------------------------------------------- end-to-end on fabricated fixtures
tmp = Path(tempfile.mkdtemp())
try:
    rng = np.random.default_rng(1)
    deltas = {(al, sd): -0.03 + 0.004 * ALPHAS.index(al) + 0.002 * rng.standard_normal() for al in ALPHAS for sd in SEEDS}
    o, c, citl = build(tmp / 'a', deltas)
    out = tmp / 'a' / 'res'
    rc, txt = run(base_argv(o, c, out, ['--dry-check']))
    check(rc == 0 and 'dry check passed' in txt and not out.exists(), 'dry check passes and writes nothing')
    rc, txt = run(base_argv(o, c, out))
    check(rc == 0 and out.exists(), 'real run succeeds')
    summ = readcsv(out / 'primary_summary.csv')
    pt = readcsv(out / 'primary_pair_table.csv')
    check(len(pt) == 24, '24 pair rows')
    for al in ALPHAS:
        r = find(summ, f'alpha={al}', 'citl', 'OUT')
        check(abs(float(r['mean']) - np.mean([deltas[(al, sd)] for sd in SEEDS])) < 1e-12, f'alpha {al}: OUT mean D equals designed shift')
    sa = [np.mean([deltas[(al, sd)] for al in ALPHAS]) for sd in SEEDS]
    r = find(summ, 'seed_avg', 'citl', 'OUT')
    check(abs(float(r['mean']) - np.mean(sa)) < 1e-12 and r['n'] == '8', 'seed-averaged primary mean equals designed value')
    check(abs(float(r['signflip_p']) - 2 / 256) < 1e-12 and r['n_neg'] == '8', 'primary p = 2/256 with 8/8 negative')
    check(r['relevance_boot'] == 'True', 'relevance flag set for the designed -0.03 shift')
    check(abs(float(find(summ, 'seed_avg', 'citl', 'ER')['mean'])) < 1e-12, 'ER window D = 0 when arms agree after return')
    check(find(summ, 'seed_avg', 'citl', 'ER')['equiv_boot'] == 'True', 'ER equivalence flag true when D = 0')
    holm_vals = [float(find(summ, f'alpha={al}', 'citl', 'OUT')['holm_p_alpha']) for al in ALPHAS]
    check(all(abs(v - 3 * 2 / 256) < 1e-12 or abs(v - min(1, 3 * 2 / 256)) < 1e-12 for v in holm_vals), 'Holm across alphas multiplies equal p by 3')
    check(abs(float(find(summ, 'seed_avg', 'ece', 'OUT')['mean']) - np.mean([abs(deltas[k]) for k in deltas])) < 1e-12, 'ECE D computed from pcr_ece')
    check(abs(float(find(summ, 'seed_avg', 'recall', 'OUT')['mean'])) < 1e-12, 'recall D = 0 (identical arms), NaN pre-freeze rounds tolerated')
    # per-pair CITL D recomputed independently from the stored CITL series
    ok = True
    for row in pt:
        al, sd = row['alpha'], int(row['seed'])
        d_ind = np.mean(citl[(al, sd, 'outage')][20:40] - citl[(al, sd, 'control')][20:40])
        ok &= abs(float(row['D_citl_OUT']) - d_ind) < 1e-12
        ok &= abs(float(row['G']) - G_TRUE) < 1e-12
    check(ok, 'pair-table D and G equal independent recomputation')
    check((out / 'primary_checks.txt').read_text().count('FAIL') == 0 and 'script_sha256' in (out / 'primary_checks.txt').read_text(), 'checks file clean and hashed')
    law = readcsv(out / 'law_check.csv')[0]
    check(law['law_beats_constant'] in ('True', 'False') and int(law['n_pairs']) == 24, 'law check row written')
    # refuses to overwrite
    rc, txt = run(base_argv(o, c, out))
    check(rc not in (0, None) and 'exists' in str(rc) + txt, 'existing out-dir refused')
    rc, txt = run(base_argv(o, c, tmp / 'nope' / 'res'))
    check(rc not in (0, None), 'missing parent refused')
    # confirmatory mode must reject the fabricated runs
    rc, txt = run(['--outage-root', str(o), '--control-root', str(c), '--out-dir', str(tmp / 'a' / 'conf'), '--dry-check'])
    check(rc not in (0, None) and 'FAIL' in txt and not (tmp / 'a' / 'conf').exists(), 'confirmatory mode fails on synthetic seeds/hashes')

    # ---- law check: designed D = -RHO * G gives zero law error
    dl = {(al, sd): -M.RHO * G_TRUE for al in ALPHAS for sd in SEEDS}
    o2, c2, _ = build(tmp / 'b', dl)
    out2 = tmp / 'b' / 'res'
    rc, txt = run(base_argv(o2, c2, out2))
    law = readcsv(out2 / 'law_check.csv')[0]
    check(rc == 0 and float(law['rmse_law']) < 1e-12 and float(law['rmse_const']) > 1e-4 and law['law_beats_constant'] == 'True', 'law exact when D = -rho G; beats constant')
    check(law['diff_interval_below_zero'] == 'True', 'RMSE-difference interval below 0 in that case')
    # constant D = CONST_PRED -> constant wins (law has the wrong level)
    dc = {(al, sd): M.CONST_PRED for al in ALPHAS for sd in SEEDS}
    o3, c3, _ = build(tmp / 'c', dc)
    rc, txt = run(base_argv(o3, c3, tmp / 'c' / 'res'))
    law = readcsv(tmp / 'c' / 'res' / 'law_check.csv')[0]
    check(float(law['rmse_const']) < 1e-12 and law['law_beats_constant'] == 'False', 'constant wins when D equals the constant')

    # ---- recovery shift breaks equivalence
    o4, c4, _ = build(tmp / 'd', deltas, er_shift=0.02)
    rc, txt = run(base_argv(o4, c4, tmp / 'd' / 'res'))
    r = find(readcsv(tmp / 'd' / 'res' / 'primary_summary.csv'), 'seed_avg', 'citl', 'ER')
    check(abs(float(r['mean']) - 0.02) < 1e-12 and r['equiv_boot'] == 'False', 'ER shift of 0.02 gives mean 0.02 and no equivalence')

    # ---- failure modes: nothing is written
    def broken(name, mutate, expect):
        o5, c5, _ = build(tmp / name, deltas)
        mutate(o5, c5)
        out5 = tmp / name / 'res'
        rc5, t5 = run(base_argv(o5, c5, out5))
        check(rc5 not in (0, None) and expect in t5 + str(rc5) and not out5.exists(), f'{name}: fails with "{expect}" and writes nothing')

    def edit_hist(root, alpha, seed, fn):
        p = Path(root) / f'a{alpha}' / f'seed_{seed}' / 'standard' / 'history.csv'
        rows = list(csv.reader(open(p, newline='')))
        fn(rows)
        csv.writer(open(p, 'w', newline='')).writerows(rows)

    broken('pre20', lambda o_, c_: edit_hist(o_, '0.5', 13, lambda r: r[10].__setitem__(2, '0.5')), 'rounds 1-20 identical')
    broken('sched', lambda o_, c_: edit_hist(o_, '1', 12, lambda r: r[25].__setitem__(1, '0 1 2 3 4 5 6 7 8 9')), 'availability')
    broken('ctlsched', lambda o_, c_: edit_hist(c_, '0.2', 11, lambda r: r[3].__setitem__(1, '0 1 2')), 'control availability')
    broken('nan', lambda o_, c_: edit_hist(o_, '0.2', 14, lambda r: r[30].__setitem__(2, 'nan')), 'finite')
    broken('missing', lambda o_, c_: shutil.rmtree(Path(c_) / 'a1' / 'seed_18'), 'files readable')
    broken('rounds', lambda o_, c_: edit_hist(o_, '0.2', 15, lambda r: r.pop()), '60 history rows')

    # ---- Baseline A cross-check
    def write_ba(path, o_, c_, perturb=0.0):
        rows = []
        for al in ALPHAS:
            pass
    ba = {}
    for al in ALPHAS:
        p = tmp / 'a' / f'ba_{al}.csv'
        with p.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['arm', 'seed', 'round', 'variant', 'citl'])
            for sd in SEEDS:
                for arm in ('outage', 'control'):
                    for rr in M.XCHECK_ROUNDS:
                        w.writerow([arm, sd, rr, 'raw', repr(float(citl[(al, sd, arm)][rr - 1]))])
                        w.writerow([arm, sd, rr, 'TS', '0.0'])
        ba[al] = p
    ba_args = [x for al in ALPHAS for x in ('--baseline-a-scores', f'{al}={ba[al]}')]
    rc, txt = run(base_argv(o, c, tmp / 'a' / 'res_ba', ba_args))
    check(rc == 0 and 'CROSS-CHECK history CITL vs Baseline A' in txt, 'Baseline A cross-check passes on matching values')
    bad = [r for r in csv.reader(open(ba['0.5'], newline=''))]
    bad[5][4] = repr(float(bad[5][4]) + 1e-3)
    csv.writer(open(ba['0.5'], 'w', newline='')).writerows(bad)
    rc, txt = run(base_argv(o, c, tmp / 'a' / 'res_ba2', ba_args))
    check(rc not in (0, None) and 'equals Baseline A raw CITL' in txt and not (tmp / 'a' / 'res_ba2').exists(), 'Baseline A mismatch of 1e-3 fails')

    # ---- slope secondary
    sl_args = []
    for al in ALPHAS:
        p = tmp / 'a' / f'sl_{al}.csv'
        with p.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['alpha', 'arm', 'seed', 'round', 'variant', 'b', 'a1'])
            for sd in SEEDS:
                for arm in ('outage', 'control'):
                    for rr in range(1, 61):
                        out_in = arm == 'outage' and 21 <= rr <= 40
                        w.writerow([al, arm, sd, rr, 'raw', 0.9 - (0.03 if out_in else 0.0), 0.5 + (0.6 if out_in else 0.0)])
        sl_args += ['--slope-scores', f'{al}={p}']
    rc, txt = run(base_argv(o, c, tmp / 'a' / 'res_sl', sl_args))
    sm = readcsv(tmp / 'a' / 'res_sl' / 'primary_summary.csv')
    check(rc == 0 and abs(float(find(sm, 'seed_avg', 'slope_b', 'OUT')['mean']) + 0.03) < 1e-12 and abs(float(find(sm, 'seed_avg', 'slope_a1', 'OUT')['mean']) - 0.6) < 1e-12,
          'slope secondary D computed (b -0.03, a1 +0.6)')
    check(abs(float(find(sm, 'seed_avg', 'slope_b', 'ER')['mean'])) < 1e-12, 'slope ER D = 0')
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f'{PASS} passed, {FAIL} failed')
sys.exit(1 if FAIL else 0)
