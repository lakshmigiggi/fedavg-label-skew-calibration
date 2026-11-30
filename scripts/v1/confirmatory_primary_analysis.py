#!/usr/bin/env python3
"""Confirmatory primary analysis for protocol v1 (sections 4, 5 and the frozen law check). READ-ONLY, NEW script.

Reads (per alpha, seed): history.csv, config.json and labels_and_split.npz of the outage and control runs
(<root>/a<alpha>/seed_<S>/...). It never opens the BRFSS data file, the test split or any model checkpoint, and it
trains nothing. It writes only into a NEW out-dir (must not exist; parent must exist). If any check fails nothing is written.

Primary (protocol s.4-5): D = outage - control of signed CITL (pcr_mean_pred - EVAL prevalence), mean over rounds 21-40,
per (alpha, seed) pair. For each seed D is averaged over the alphas; the unit of inference is the seed (n = 8):
exact two-sided sign-flip test (min p = 2/256), paired bootstrap of seeds (10,000, fixed rng) and the t interval.
Per alpha (n = 8): mean, SD, t and bootstrap intervals, negative count, exact p, Holm across the alphas.
Thresholds (proposals adopted in the protocol): equivalence margin +/-0.003 (recovery windows ER 41-50, LR 51-60), relevance
|D| >= 0.01 with the interval excluding 0. A flag only records that an interval satisfies the rule; it is not a significance claim.
Law check (s.5, frozen): D_i predicted by -RHO * G_i, G_i = pi_full - pi_present (training counts, outage round 30);
RMSE of the law versus the constant predictor on the 24 pairs, seed-clustered bootstrap interval on the RMSE difference.
Secondary (descriptive): ECE, Brier, frozen-threshold recall/F1 from history.csv; optional slope b and intercept-at-slope-1 a1 from
the slope_scores.csv files; optional cross-check of the history CITL against Baseline A raw CITL.
Baseline shares are NOT computed here (they come from analyze_baseline_a_paired.py and the E1/Baseline B steps).
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import zlib
from itertools import product
from pathlib import Path

import numpy as np

SEEDS_CONFIRM = [92, 102, 112, 122, 132, 142, 152, 162]
ALPHAS_DEFAULT = ['0.2', '0.5', '1']
WINDOWS = {'OUT': (21, 40), 'ER': (41, 50), 'LR': (51, 60)}
BOOT = 10000
BOOT_SEED = 20261018
RHO = 0.3889                      # FROZEN in protocol s.5
CONST_PRED = -0.0311              # FROZEN constant predictor (protocol s.5)
PI_FULL = 0.1513030857838742      # protocol s.5
EQUIV = 0.003
RELEV = 0.01
DATA_SHA = '188cb127d2eab5328a354d2f287cb048595773f066fe4e99546548ed7bb4e341'
LABELS_SHA = 'fcae895e9769a413d2ebb3a04c767f7b0b267e4991fe93691b4c78998bb38dcf'
XCHECK_TOL = 1e-6                 # history CITL vs Baseline A raw CITL
XCHECK_ROUNDS = (20, 40, 41, 45, 50, 60)
HIST_METRIC_COLS = {'ece': 'pcr_ece', 'brier': 'pcr_brier', 'recall': 'pcr_frozen_val_recall', 'f1': 'pcr_frozen_val_f1'}
METRICS = ['citl', 'ece', 'brier', 'recall', 'f1']
EXPECTED_ARGS = {'rounds': 60, 'local_epochs': 3, 'batch_size': 128, 'lr': 0.001, 'mode': 'standard', 'freeze_round': 20,
                 'optimizer': 'adam', 'count_drift_sigma': 0.0, 'heldout_eval': True, 'no_test': True, 'legacy_rng': False,
                 'log_corrections': True, 'save_round_arrays': True}
# two-sided 97.5% Student t quantiles, df 1..19 (n <= 20, the exact sign-flip limit)
T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
        7: 2.364624252, 8: 2.306004135, 9: 2.262157163, 10: 2.228138852, 11: 2.200985160, 12: 2.178812830,
        13: 2.160368656, 14: 2.144786688, 15: 2.131449546, 16: 2.119905299, 17: 2.109815578, 18: 2.100922040,
        19: 2.093024054}
READ = {}


class Checks:
    def __init__(self):
        self.rows = []

    def ok(self, cond, msg):
        self.rows.append(('PASS' if cond else 'FAIL', msg))
        return bool(cond)

    def skip(self, msg):
        self.rows.append(('SKIP', msg))

    @property
    def nfail(self):
        return sum(1 for r in self.rows if r[0] == 'FAIL')


def hashed_bytes(path):
    b = Path(path).read_bytes()
    READ[str(path)] = hashlib.sha256(b).hexdigest()
    return b


def read_rows(path):
    return list(csv.DictReader(io.StringIO(hashed_bytes(path).decode('utf-8'))))


def colf(rows, name):
    return np.array([float(r[name]) if r[name].strip().lower() not in ('', 'nan') else np.nan for r in rows])


def window_mean(x, lo, hi):
    return float(np.mean(np.asarray(x, float)[lo - 1:hi]))


# ------------------------------------------------------------------ statistics
def exact_signflip_p(x):
    x = np.asarray(x, float)
    n = len(x)
    if n > 20:
        raise ValueError('exact sign-flip limited to n <= 20')
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    perm = np.abs((signs * x).mean(axis=1))
    return float((perm >= abs(x.mean()) - 1e-15).mean())


def stats(x, label):
    """mean, SD, t95, bootstrap95 (percentile, resample units), exact sign-flip p, counts, threshold flags."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 or n > 20 or not np.isfinite(x).all():
        raise ValueError(f'{label}: need 2..20 finite values, got {x}')
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    half = T975[n - 1] * sd / np.sqrt(n)
    rng = np.random.default_rng([BOOT_SEED, zlib.crc32(label.encode('utf-8'))])
    bm = x[rng.integers(0, n, size=(BOOT, n))].mean(axis=1)
    blo, bhi = (float(v) for v in np.percentile(bm, [2.5, 97.5]))
    tlo, thi = mean - half, mean + half
    return {'n': n, 'mean': mean, 'sd': sd, 't_lo': tlo, 't_hi': thi, 'boot_lo': blo, 'boot_hi': bhi,
            'n_neg': int((x < 0).sum()), 'n_pos': int((x > 0).sum()), 'signflip_p': exact_signflip_p(x),
            'relevance_boot': bool(abs(mean) >= RELEV and (blo > 0 or bhi < 0)),
            'relevance_t': bool(abs(mean) >= RELEV and (tlo > 0 or thi < 0)),
            'equiv_boot': bool(blo >= -EQUIV and bhi <= EQUIV), 'equiv_t': bool(tlo >= -EQUIV and thi <= EQUIV)}


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


# ------------------------------------------------------------------ loading and checks
def parse_alpha_paths(items, name):
    out = {}
    for it in items or []:
        if '=' not in it:
            sys.exit(f'--{name} expects ALPHA=PATH, got {it!r}')
        k, v = it.split('=', 1)
        out[k] = v
    return out


def load_pair(a, alpha, seed, chk, confirm, versions):
    tag = f'a{alpha} seed {seed}'
    o = Path(a.outage_root) / f'a{alpha}' / f'seed_{seed}'
    c = Path(a.control_root) / f'a{alpha}' / f'seed_{seed}'
    try:
        ho, hc = read_rows(o / 'standard' / 'history.csv'), read_rows(c / 'standard' / 'history.csv')
        co = json.loads(hashed_bytes(o / 'config.json').decode('utf-8'))
        cc = json.loads(hashed_bytes(c / 'config.json').decode('utf-8'))
        lo_ = np.load(io.BytesIO(hashed_bytes(o / 'standard' / 'labels_and_split.npz')))
        lc_ = np.load(io.BytesIO(hashed_bytes(c / 'standard' / 'labels_and_split.npz')))
        cols = ['round', 'available_clients', 'pcr_mean_pred', 'pcr_ece', 'pcr_brier', 'pcr_frozen_val_recall', 'pcr_frozen_val_f1']
        for h in (ho, hc):
            for k in cols:
                if k not in h[0]:
                    raise KeyError(f'history column {k}')
        yo, eo, yc, ec = lo_['y_val'], lo_['ev_idx'], lc_['y_val'], lc_['ev_idx']
    except (OSError, KeyError, ValueError, IndexError) as e:
        chk.ok(False, f'{tag}: files readable ({type(e).__name__}: {e})')
        return None
    good = True
    good &= chk.ok(len(ho) == 60 and len(hc) == 60, f'{tag}: 60 history rows in both arms')
    if not good:
        return None
    good &= chk.ok([int(r['round']) for r in ho] == list(range(1, 61)) and [int(r['round']) for r in hc] == list(range(1, 61)),
                   f'{tag}: rounds are 1..60 in both arms')
    good &= chk.ok(np.array_equal(yo, yc) and np.array_equal(eo, ec), f'{tag}: y_val and ev_idx identical across arms')
    prev_eval = float(yc[ec].mean())
    chk.ok(set(np.unique(yc).tolist()) <= {0, 1}, f'{tag}: labels binary')
    sizes = np.array(co.get('client_sizes', []), float)
    rate = np.array(co.get('client_positive_rate', []), float)
    good &= chk.ok(len(sizes) >= 5 and len(sizes) == len(rate), f'{tag}: client_sizes and client_positive_rate present, same length')
    if not good:
        return None
    ncl = len(sizes)
    pos = rate * sizes
    prev = rate
    absent_exp = sorted(int(i) for i in np.argsort(-prev, kind='stable')[:4])
    present_exp = sorted(set(range(ncl)) - set(absent_exp))
    av_o = [sorted(int(x) for x in r['available_clients'].split()) for r in ho]
    av_c = [sorted(int(x) for x in r['available_clients'].split()) for r in hc]
    allc = list(range(ncl))
    sched_ok = all(av_o[t] == (present_exp if 20 <= t < 40 else allc) for t in range(60))
    good &= chk.ok(sched_ok, f'{tag}: outage availability = top-4 prevalence absent {absent_exp} in rounds 21-40, all {ncl} present otherwise')
    good &= chk.ok(all(x == allc for x in av_c), f'{tag}: control availability = all {ncl} clients in every round')
    mp_o, mp_c = colf(ho, 'pcr_mean_pred'), colf(hc, 'pcr_mean_pred')
    series = {'citl': (mp_o - prev_eval, mp_c - prev_eval)}
    for m, cn in HIST_METRIC_COLS.items():
        series[m] = (colf(ho, cn), colf(hc, cn))
    fin = all(np.isfinite(series[m][arm]).all() for m in ('citl', 'ece', 'brier') for arm in (0, 1))
    fin &= all(np.isfinite(series[m][arm][20:]).all() for m in ('recall', 'f1') for arm in (0, 1))
    good &= chk.ok(fin, f'{tag}: citl/ece/brier finite in all rounds; recall/f1 finite in rounds 21-60')
    if not good:
        return None
    pair_ok = all(np.array_equal(series[m][0][:20], series[m][1][:20], equal_nan=True) for m in METRICS)
    good &= chk.ok(pair_ok, f'{tag}: rounds 1-20 identical across arms (all metrics, exact)')
    pi_cfg = float(pos.sum() / sizes.sum())
    pres30 = av_o[29]
    pi_pres = float(pos[pres30].sum() / sizes[pres30].sum())
    if confirm:
        chk.ok(abs(pi_cfg - PI_FULL) < 1e-6, f'{tag}: config pi_full {pi_cfg:.10f} within 1e-6 of frozen {PI_FULL}')
        for nm, cfg, arm in (('outage', co, 'o'), ('control', cc, 'c')):
            ar = cfg.get('args', {})
            bad = [k for k, v in EXPECTED_ARGS.items() if ar.get(k) != v]
            chk.ok(not bad and ar.get('seed') == seed, f'{tag}: {nm} config args as frozen {bad if bad else ""}')
            chk.ok(cfg.get('test_data_loaded') is False and cfg.get('data_sha256') == DATA_SHA,
                   f'{tag}: {nm} test_data_loaded False and data_sha256 as frozen')
            versions.add((cfg.get('python'), cfg.get('torch'), cfg.get('numpy')))
        chk.ok(co.get('args', {}).get('schedule_file') and not cc.get('args', {}).get('schedule_file'),
               f'{tag}: outage has a schedule file, control has none')
        chk.ok(co.get('partition_sha256') == cc.get('partition_sha256') and co.get('partition_sha256'),
               f'{tag}: same partition file hash in both arms')
        for nm, p in (('outage', o), ('control', c)):
            chk.ok(READ[str(p / 'standard' / 'labels_and_split.npz')] == LABELS_SHA, f'{tag}: {nm} labels_and_split.npz hash as frozen')
    D = {}
    for m in METRICS:
        for w, (lo, hi) in WINDOWS.items():
            D[(m, w)] = window_mean(series[m][0] - series[m][1], lo, hi)
    return {'alpha': alpha, 'seed': seed, 'D': D, 'series': series, 'absent': absent_exp, 'prev_eval': prev_eval,
            'pi_cfg': pi_cfg, 'pi_present': pi_pres, 'G': pi_cfg - pi_pres}


def load_baseline_a(path, alpha, pairs, chk):
    try:
        rows = [r for r in read_rows(path) if r['variant'] == 'raw']
        got = {(r['arm'], int(r['seed']), int(r['round'])): float(r['citl']) for r in rows}
    except (OSError, KeyError, ValueError) as e:
        chk.ok(False, f'a{alpha}: Baseline A scores readable ({type(e).__name__}: {e})')
        return None
    worst, n = 0.0, 0
    for (al, sd), p in pairs.items():
        if al != alpha:
            continue
        for arm_i, arm in enumerate(('outage', 'control')):
            for r in XCHECK_ROUNDS:
                key = (arm, sd, r)
                if key not in got:
                    chk.ok(False, f'a{alpha} seed {sd}: Baseline A raw row {arm} round {r} present')
                    return None
                worst = max(worst, abs(got[key] - float(p['series']['citl'][arm_i][r - 1])))
                n += 1
    chk.ok(worst <= XCHECK_TOL, f'a{alpha}: history CITL equals Baseline A raw CITL over {n} rows (max abs diff {worst:.3e}, tol {XCHECK_TOL:g})')
    return worst


def load_slope(path, alpha, seeds, chk):
    try:
        rows = [r for r in read_rows(path) if r['variant'] == 'raw']
        tab = {(r['arm'], int(r['seed']), int(r['round'])): (float(r['b']), float(r['a1'])) for r in rows}
    except (OSError, KeyError, ValueError) as e:
        chk.ok(False, f'a{alpha}: slope scores readable ({type(e).__name__}: {e})')
        return None
    out = {}
    for sd in seeds:
        miss = [(arm, r) for arm in ('outage', 'control') for r in range(1, 61) if (arm, sd, r) not in tab]
        if miss:
            chk.ok(False, f'a{alpha} seed {sd}: slope rows for 60 rounds in both arms')
            return None
        for j, nm in enumerate(('slope_b', 'slope_a1')):
            d = np.array([tab[('outage', sd, r)][j] - tab[('control', sd, r)][j] for r in range(1, 61)])
            out[(sd, nm, 'PRE')] = float(np.abs(d[:20]).max())
            for w, (lo, hi) in WINDOWS.items():
                out[(sd, nm, w)] = float(d[lo - 1:hi].mean())
    chk.ok(all(v == 0.0 for k, v in out.items() if k[2] == 'PRE'), f'a{alpha}: slope/intercept differences exactly 0 in rounds 1-20')
    return out


# ------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--outage-root', required=True)
    ap.add_argument('--control-root', required=True)
    ap.add_argument('--alphas', nargs='+', default=ALPHAS_DEFAULT)
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS_CONFIRM)
    ap.add_argument('--baseline-a-scores', action='append', metavar='ALPHA=PATH', help='baseline_a_scores.csv per alpha (cross-check)')
    ap.add_argument('--slope-scores', action='append', metavar='ALPHA=PATH', help='slope_scores.csv per alpha (secondary)')
    ap.add_argument('--out-dir', required=True, help='must NOT exist (its parent must exist)')
    ap.add_argument('--dry-check', action='store_true', help='run every check and the statistics, write nothing')
    ap.add_argument('--allow-nonconfirmatory-seeds', action='store_true',
                    help='NON-CONFIRMATORY mode (synthetic tests, old seeds): skips the frozen seed list and frozen hash/config checks')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    out_dir = Path(a.out_dir)
    if not a.dry_check:
        if out_dir.exists():
            sys.exit(f'refusing: out-dir exists: {out_dir}')
        if not out_dir.parent.exists():
            sys.exit(f'refusing: parent of out-dir does not exist: {out_dir.parent}')
    confirm = not a.allow_nonconfirmatory_seeds
    chk = Checks()
    alphas, seeds = list(a.alphas), list(a.seeds)
    ba_paths, sl_paths = parse_alpha_paths(a.baseline_a_scores, 'baseline-a-scores'), parse_alpha_paths(a.slope_scores, 'slope-scores')
    if confirm:
        chk.ok(seeds == SEEDS_CONFIRM, f'seeds are exactly the frozen confirmatory list {SEEDS_CONFIRM}')
        chk.ok(alphas == ALPHAS_DEFAULT, f'alphas are exactly {ALPHAS_DEFAULT}')
    else:
        chk.skip('frozen seed list / alpha list / config / hash checks skipped (NON-CONFIRMATORY mode)')
    chk.ok(len(set(seeds)) == len(seeds) and len(seeds) >= 2, 'seeds unique, at least 2')
    versions = set()
    pairs = {}
    for al in alphas:
        for sd in seeds:
            p = load_pair(a, al, sd, chk, confirm, versions)
            if p is not None:
                pairs[(al, sd)] = p
    if confirm:
        chk.ok(len(versions) == 1, f'python/torch/numpy identical in all configs {sorted(versions, key=str)}')
    chk.ok(len(pairs) == len(alphas) * len(seeds), f'{len(pairs)} of {len(alphas) * len(seeds)} pairs loaded')
    ba_worst = {}
    if len(pairs) == len(alphas) * len(seeds):
        for al, pth in ba_paths.items():
            if al in alphas:
                ba_worst[al] = load_baseline_a(pth, al, pairs, chk)
        slope = {al: load_slope(pth, al, seeds, chk) for al, pth in sl_paths.items() if al in alphas}
    else:
        slope = {}
    if chk.nfail:
        print('\n'.join(f'{s}  {m}' for s, m in chk.rows if s == 'FAIL'))
        sys.exit(f'{chk.nfail} check(s) FAILED; nothing written')

    # ---- statistics
    rows, per_seed = [], {}

    def add(scope, metric, window, vals, extra=None):
        s = stats(vals, f'{scope}|{metric}|{window}')
        s.update({'scope': scope, 'metric': metric, 'window': window, 'holm_p_alpha': float('nan'),
                  'per_seed': ';'.join(f'{sd}:{v!r}' for sd, v in zip(seeds, vals))})
        rows.append(s)
        per_seed[(scope, metric, window)] = list(vals)
        return s

    for m in METRICS:
        for w in WINDOWS:
            for al in alphas:
                add(f'alpha={al}', m, w, [pairs[(al, sd)]['D'][(m, w)] for sd in seeds])
            add('seed_avg', m, w, [float(np.mean([pairs[(al, sd)]['D'][(m, w)] for al in alphas])) for sd in seeds])
            if len(alphas) > 1:
                sub = [r for r in rows if r['metric'] == m and r['window'] == w and r['scope'].startswith('alpha=')]
                for r, ph in zip(sub, holm([r['signflip_p'] for r in sub])):
                    r['holm_p_alpha'] = float(ph)
    if slope:
        for nm in ('slope_b', 'slope_a1'):
            for w in WINDOWS:
                if all(al in slope for al in alphas):
                    for al in alphas:
                        add(f'alpha={al}', nm, w, [slope[al][(sd, nm, w)] for sd in seeds])
                    add('seed_avg', nm, w, [float(np.mean([slope[al][(sd, nm, w)] for al in alphas])) for sd in seeds])
                    sub = [r for r in rows if r['metric'] == nm and r['window'] == w and r['scope'].startswith('alpha=')]
                    for r, ph in zip(sub, holm([r['signflip_p'] for r in sub])):
                        r['holm_p_alpha'] = float(ph)

    # ---- law check (24 pairs)
    keys = [(al, sd) for sd in seeds for al in alphas]
    Dv = np.array([pairs[k]['D'][('citl', 'OUT')] for k in keys])
    Gv = np.array([pairs[k]['G'] for k in keys])
    law = -RHO * Gv
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    r_law, r_const = rmse(Dv - law), rmse(Dv - CONST_PRED)
    na, ns = len(alphas), len(seeds)
    sse_law = ((Dv - law) ** 2).reshape(ns, na).sum(axis=1)
    sse_con = ((Dv - CONST_PRED) ** 2).reshape(ns, na).sum(axis=1)
    rng = np.random.default_rng([BOOT_SEED, zlib.crc32(b'law')])
    idx = rng.integers(0, ns, size=(BOOT, ns))
    diff = np.sqrt(sse_law[idx].sum(axis=1) / (na * ns)) - np.sqrt(sse_con[idx].sum(axis=1) / (na * ns))
    dlo, dhi = (float(v) for v in np.percentile(diff, [2.5, 97.5]))
    corr = float(np.corrcoef(Dv, -Gv)[0, 1]) if np.std(Gv) > 0 and np.std(Dv) > 0 else float('nan')
    lawres = {'rho': RHO, 'const': CONST_PRED, 'n_pairs': len(keys), 'rmse_law': r_law, 'rmse_const': r_const,
              'rmse_diff': r_law - r_const, 'diff_boot_lo': dlo, 'diff_boot_hi': dhi, 'pearson_D_vs_minusG': corr,
              'law_beats_constant': bool(r_law < r_const), 'diff_interval_below_zero': bool(dhi < 0)}

    # ---- report
    prim = next(r for r in rows if r['scope'] == 'seed_avg' and r['metric'] == 'citl' and r['window'] == 'OUT')
    L = ['CONFIRMATORY PRIMARY ANALYSIS (protocol v1 s.4-5, law check). Read-only; test split and checkpoints never opened.']
    L.append('MODE: ' + ('CONFIRMATORY (frozen seed list and provenance checks applied)' if confirm else
                          'NON-CONFIRMATORY (frozen checks skipped; not valid as the confirmatory analysis)'))
    L.append(f'alphas {alphas}; seeds {seeds}; bootstrap {BOOT} (seed {BOOT_SEED}, per-row streams); exact sign-flip n={ns} min p={2 / 2 ** ns:.4f}.')
    L.append('D = outage - control of signed CITL (pcr_mean_pred - EVAL prevalence); window means OUT 21-40, ER 41-50, LR 51-60.')
    L.append('Confirmatory claims are limited to the primary outcome and the law check; every other row is descriptive. Flags are not significance claims.')
    L.append('')

    def line(r):
        return (f"  {r['scope']:<10} {r['window']:<3} mean {r['mean']:+.5f} SD {r['sd']:.5f} t95 [{r['t_lo']:+.5f}, {r['t_hi']:+.5f}] "
                f"boot95 [{r['boot_lo']:+.5f}, {r['boot_hi']:+.5f}] neg/pos {r['n_neg']}/{r['n_pos']} of {r['n']} "
                f"sign-flip p {r['signflip_p']:.4f} Holm(alpha) {r['holm_p_alpha']:.4f}")
    L.append('[1] PRIMARY: seed-level average over alphas, CITL, rounds 21-40')
    L.append(line(prim))
    L.append(f"  per seed {';'.join(f'{sd}:{v!r}' for sd, v in zip(seeds, per_seed[('seed_avg', 'citl', 'OUT')]))}")
    L.append(f"  relevance flag (|mean| >= {RELEV} and interval excludes 0): bootstrap {prim['relevance_boot']}, t {prim['relevance_t']}")
    L.append('')
    L.append('[2] CITL by alpha and window (Holm across alphas within each window)')
    for w in WINDOWS:
        for r in rows:
            if r['metric'] == 'citl' and r['window'] == w and r['scope'].startswith('alpha='):
                L.append(line(r))
    L.append('')
    L.append(f'[3] RECOVERY WINDOWS, CITL, seed-level average (equivalence margin +/-{EQUIV}, interval inside the margin)')
    for w in ('ER', 'LR'):
        r = next(r for r in rows if r['scope'] == 'seed_avg' and r['metric'] == 'citl' and r['window'] == w)
        L.append(line(r))
        L.append(f"     equivalence flag: bootstrap {r['equiv_boot']}, t {r['equiv_t']}")
    for w in ('ER', 'LR'):
        for r in rows:
            if r['metric'] == 'citl' and r['window'] == w and r['scope'].startswith('alpha='):
                L.append(line(r) + f" | equiv boot {r['equiv_boot']}, t {r['equiv_t']}")
    L.append('')
    L.append('[4] SECONDARY (descriptive): ECE, Brier, frozen-threshold recall and F1, seed-level average')
    for m in ('ece', 'brier', 'recall', 'f1'):
        for w in WINDOWS:
            r = next(r for r in rows if r['scope'] == 'seed_avg' and r['metric'] == m and r['window'] == w)
            extra = ''
            if m == 'ece':
                extra = (f" | relevance boot {r['relevance_boot']}, t {r['relevance_t']}; equiv boot {r['equiv_boot']}, t {r['equiv_t']}")
            L.append(f'  {m:<6}' + line(r) + extra)
    L.append('')
    L.append(f"[5] LAW CHECK (frozen rho {RHO}, constant {CONST_PRED}); G_i = pi_full - pi_present from training counts at outage round 30")
    L.append(f"  pairs {lawres['n_pairs']}; RMSE law {r_law:.5f} vs constant {r_const:.5f}; difference {r_law - r_const:+.5f} "
             f"seed-clustered boot95 [{dlo:+.5f}, {dhi:+.5f}]; Pearson(D, -G) {corr:+.3f}")
    L.append(f"  law beats constant (point estimate): {lawres['law_beats_constant']}; RMSE-difference interval below 0: {lawres['diff_interval_below_zero']}")
    L.append('  Failure to beat the constant is a plausible outcome (protocol s.5) and is reported as such.')
    if slope:
        L.append('')
        L.append('[6] SECONDARY (descriptive): calibration slope b and intercept-at-slope-1 a1, outage minus control, seed-level average')
        for nm in ('slope_b', 'slope_a1'):
            for w in WINDOWS:
                r = next((r for r in rows if r['scope'] == 'seed_avg' and r['metric'] == nm and r['window'] == w), None)
                if r:
                    L.append(f'  {nm:<8}' + line(r))
    if ba_worst:
        L.append('')
        L.append('[7] CROSS-CHECK history CITL vs Baseline A raw CITL (max abs diff): ' + ', '.join(f'a{k} {v:.3e}' for k, v in ba_worst.items()))
    L.append('')
    L.append('LIMITATIONS')
    L.append('- Seeds vary the partition and initialisation only; the FIT/EVAL split is one fixed constant, so validation-sampling variance is not captured.')
    L.append('- Alphas share seeds (same initial weights and base RNG stream), so pooled results are seed-clustered, not 24 independent pairs.')
    L.append('- Simulated survey clients, one MLP, one dataset; no test split. Thresholds are protocol proposals, not universal standards.')
    L.append('- The seed-level average weights the three alphas equally; the per-alpha rows show whether one alpha drives it.')
    text = '\n'.join(L)

    n_pass = sum(1 for s, _ in chk.rows if s == 'PASS')
    if a.dry_check:
        print(f'dry check passed: {n_pass} checks, {len(rows)} summary rows, {len(keys)} law pairs; nothing written')
        return 0
    out_dir.mkdir(parents=False, exist_ok=False)
    pair_cols = [f'D_{m}_{w}' for m in METRICS for w in WINDOWS]
    with (out_dir / 'primary_pair_table.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['alpha', 'seed', 'absent_clients', 'prev_eval', 'pi_full_cfg', 'pi_present', 'G', 'law_pred'] + pair_cols)
        for k in keys:
            p = pairs[k]
            wr.writerow([k[0], k[1], ' '.join(map(str, p['absent'])), p['prev_eval'], p['pi_cfg'], p['pi_present'], p['G'], -RHO * p['G']] +
                        [p['D'][(m, w)] for m in METRICS for w in WINDOWS])
    cols = ['scope', 'metric', 'window', 'n', 'mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi', 'n_neg', 'n_pos', 'signflip_p',
            'holm_p_alpha', 'relevance_boot', 'relevance_t', 'equiv_boot', 'equiv_t', 'per_seed']
    with (out_dir / 'primary_summary.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    with (out_dir / 'law_check.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(lawres))
        wr.writeheader()
        wr.writerow(lawres)
    (out_dir / 'primary_report.txt').write_text(text + '\n', encoding='utf-8')
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ck = [f'{s}  {m}' for s, m in chk.rows] + ['', f'script_sha256 {me}', f'numpy {np.__version__}',
                                               f'settings boot={BOOT} boot_seed={BOOT_SEED} rho={RHO} const={CONST_PRED} equiv={EQUIV} relevance={RELEV}',
                                               'files read (sha256):'] + [f'  {h}  {p}' for p, h in sorted(READ.items())]
    (out_dir / 'primary_checks.txt').write_text('\n'.join(ck) + '\n', encoding='utf-8')
    print(text)
    print(f'wrote {out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
