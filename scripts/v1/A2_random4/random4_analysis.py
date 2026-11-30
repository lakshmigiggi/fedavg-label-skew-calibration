"""G-R4 analysis of the random-four (R) arm, exactly as frozen in Amendment A2 v1.0 (A2.6-A2.8). Read-only; trains nothing.

Refuses to run unless a verifier report (verify_random4_pairs.py) with 0 failures is supplied; its SHA-256 is recorded.
Metric and statistics functions are imported from the validated G1a library (hash-checked), not re-implemented.

PRIMARY (A2.6): Delta_s = (1/3) sum_alpha [D_H(alpha,s) - D_R(alpha,s)], D_X = mean over rounds 21-40 of
  CITL_X(r) - CITL_control(r) on EVAL, CITL = mean predicted probability - EVAL prevalence, from saved record-level arrays.
  Unit = seed (n = 8). Exact two-sided sign-flip by enumeration of the 2^8 sign assignments, valid under the assumption that
  under H0 the Delta_s are independent and symmetric about 0 (NOT an assumption-free randomisation test); level 0.05.
  t 95% and seed-bootstrap 95% intervals (descriptive of precision). Relevance flag |mean| >= 0.01 (descriptive).
SECONDARY / EXPLORATORY (A2.7, descriptive): (a) D_R vs control, seed level and per alpha (Holm across alphas);
  (b) per-alpha Delta (Holm); (c) D_R and D_H against prevalence gap G and removed-row share; frozen rho = 0.3889 law
  (-rho*G) vs zero predictor for D_R, seed-clustered bootstrap of the RMSE difference; (d) recovery of R (G1a definitions);
  (e) ECE, Brier, log-loss, slope b, intercept a1 and FIT-half CITL; (f) overlap with H strata; (g) R = H sensitivity.
  Recovery windows reported as estimate + intervals, then separately whether the pre-set +/-0.003 tolerance is met
  (95% interval inside the band) - never described as equivalence (A2.8).
Writes only into a NEW --out-dir.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_common as C  # noqa: E402

G1A_LIB = HERE.parent / 'g1a_calibration_diagnostics_2026-10-31' / 'g1a_lib.py'
G1A_LIB_SHA = '446d08b7713a02966364cc72e19065c5ddb7ebaa3e8999eaa7d1842eb8cbe8e4'
RHO = 0.3889
MARGIN = 0.003
RELEV = 0.01
BOOT = 10000
BOOT_SEED = 20261031
WINDOWS = {'OUT': (21, 40), 'ER': (41, 50), 'LR': (51, 60)}
SEC_METRICS = ('ece', 'brier', 'logloss', 'slope_b', 'intercept_a1')


def load_lib():
    if C.sha256(G1A_LIB) != G1A_LIB_SHA:
        raise C.Refuse('g1a_lib.py hash differs from the validated G1a library')
    spec = importlib.util.spec_from_file_location('g1a_lib', G1A_LIB)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rng(label):
    return np.random.default_rng([BOOT_SEED, zlib.crc32(label.encode('utf-8'))])


def wmean(x, w):
    lo, hi = WINDOWS[w]
    return float(np.mean(np.asarray(x, float)[lo - 1:hi]))


def check_verifier_report(path):
    txt = Path(path).read_text(encoding='utf-8')
    if 'ALL PASSED: True' not in txt or any(l.startswith('FAIL') for l in txt.splitlines()):
        raise C.Refuse('verifier report does not show 0 failures')
    return C.sha256(path)


def arm_metrics(L, pe, pf, y_ev, y_fit, full=True):
    """per-round EVAL metrics (all, if full) and FIT CITL for one run."""
    ev = [L.all_metrics(pe[t], y_ev) if full else {'citl': L.citl(pe[t], y_ev)} for t in range(60)]
    fit_citl = [L.citl(pf[t], y_fit) for t in range(60)]
    return ev, fit_citl


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))           # ordered union: rows may differ in keys
    with open(path, 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def summ(L, x, label):
    x = np.asarray(x, float)
    if len(x) < 2 or np.all(x == x[0]):
        return {'n': len(x), 'mean': float(np.mean(x)) if len(x) else math.nan, 'note': 'degenerate (constant) - no interval/test'}
    return L.summarize(x, rng(label), BOOT)


def tolerance_text(st):
    if 't_lo' not in st:
        return f'tolerance not evaluable (constant values); the +/-{MARGIN} tolerance is pre-set and not an equivalence margin'
    inside_t = st['t_lo'] >= -MARGIN and st['t_hi'] <= MARGIN
    inside_b = st['boot_lo'] >= -MARGIN and st['boot_hi'] <= MARGIN
    return f'practical tolerance +/-{MARGIN} (pre-set, not an equivalence margin) met: t-interval {"yes" if inside_t else "no"}, bootstrap interval {"yes" if inside_b else "no"}'


def main(argv=None, cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--verifier-report', required=True)
    ap.add_argument('--out-dir', required=True, help='must NOT exist')
    ap.add_argument('--g1a-pair-reference', default=None, help='G1a A_primary_reproduction_per_pair.csv for the V7 H/control check')
    a = ap.parse_args(argv)
    cfg = cfg or C.real_config()
    out = Path(a.out_dir)
    if out.exists():
        print(f'refusing: out-dir exists: {out}')
        return 2
    checks = []

    def chk(cond, msg):
        checks.append(('PASS' if cond else 'FAIL', msg))
        if not cond:
            raise C.Refuse(msg)

    try:
        L = load_lib()
        vsha = check_verifier_report(a.verifier_report)
        C.verify_frozen_files(cfg)
        cells = C.load_cells(cfg)
        chk(True, f'verifier report 0 failures (sha256 {vsha}); frozen files and 24 cell bindings verified')
    except C.Refuse as e:
        print(f'REFUSED: {e}')
        return 2
    started = datetime.now(timezone.utc).isoformat()
    labels = None
    per = {}
    inputs = {}
    for c in cells:
        runs = {'R': C.seed_dir(cfg, c), 'H': c.h_run, 'control': c.control_run}
        lab = {}
        res = {}
        for arm, d in runs.items():
            for f in ('standard/round_probs.npz', 'standard/labels_and_split.npz', 'config.json'):
                inputs[cfg.rel(d / f)] = C.sha256(d / f)
            with np.load(d / 'standard' / 'labels_and_split.npz', allow_pickle=False) as z:
                lab[arm] = (z['y_val'].copy(), z['fit_idx'].copy(), z['ev_idx'].copy())
            with np.load(d / 'standard' / 'round_probs.npz', allow_pickle=False) as z:
                pe, pf = z['probs_eval'].copy(), z['probs_fit'].copy()
            if labels is None:
                labels = lab[arm]
            if not all(np.array_equal(u, v) for u, v in zip(labels, lab[arm])):
                print(f'REFUSED: {c.tag} {arm}: labels/split differ')
                return 2
            y_ev = labels[0][labels[2]].astype(np.float64)
            y_fit = labels[0][labels[1]].astype(np.float64)
            res[arm] = arm_metrics(L, pe, pf, y_ev, y_fit)
        per[c.key] = res
    # paired series
    def series(key, arm, metric, split='EVAL'):
        ev, fit = per[key][arm]
        return np.array([m[metric] for m in ev]) if split == 'EVAL' else np.array(fit)

    rows_cell = []
    D = {}
    for c in cells:
        k = c.key
        ctl = series(k, 'control', 'citl')
        dH = series(k, 'H', 'citl') - ctl
        dR = series(k, 'R', 'citl') - ctl
        dHf = series(k, 'H', 'citl', 'FIT') - series(k, 'control', 'citl', 'FIT')
        dRf = series(k, 'R', 'citl', 'FIT') - series(k, 'control', 'citl', 'FIT')
        D[k] = {'dH': dH, 'dR': dR, 'dHf': dHf, 'dRf': dRf}
        if not (np.all(dR[:20] == 0) and np.all(dH[:20] == 0)):
            print(f'REFUSED: {c.tag}: pre-outage paired differences not exactly 0 (pairing broken)')
            return 2
        row = {'alpha': c.alpha, 'seed': c.seed, 'absent_R': ' '.join(map(str, c.absent)), 'absent_H': c.row['absent_H'],
               'R_equals_H': c.row['R_equals_H'], 'overlap_with_H': int(c.row['overlap_with_H']), 'G_R': float(c.row['G_R']),
               'G_H': float(c.row['G_H']), 'removed_row_share_R': float(c.row['removed_row_share_R']),
               'removed_row_share_H': float(c.row['removed_row_share_H'])}
        for w in WINDOWS:
            row[f'D_H_citl_{w}'] = wmean(dH, w)
            row[f'D_R_citl_{w}'] = wmean(dR, w)
            row[f'H_minus_R_citl_{w}'] = row[f'D_H_citl_{w}'] - row[f'D_R_citl_{w}']
        row['H_minus_R_citl_OUT_FIT'] = wmean(dHf, 'OUT') - wmean(dRf, 'OUT')
        for m in SEC_METRICS:
            cm = series(k, 'control', m)
            row[f'D_R_{m}_OUT'] = wmean(series(k, 'R', m) - cm, 'OUT')
            row[f'H_minus_R_{m}_OUT'] = wmean(series(k, 'H', m) - series(k, 'R', m), 'OUT')
        rec = L.recovery(dR, MARGIN)
        row.update({f'R_rec_{kk}': v for kk, v in rec.items()})
        rows_cell.append(row)
    # V7: H values reproduce G1a
    if a.g1a_pair_reference:
        ref = {(r['alpha'], int(r['seed']), r['window']): float(r['D_citl_recomputed']) for r in csv.DictReader(open(a.g1a_pair_reference, newline='', encoding='utf-8'))}
        worst = max(abs(r[f'D_H_citl_{w}'] - ref[(r['alpha'], r['seed'], w)]) for r in rows_cell for w in WINDOWS)
        checks.append(('PASS' if worst <= 1e-9 else 'FAIL', f'V7: D_H reproduces G1a for 24 cells x 3 windows (max |diff| {worst:.3e})'))
        if worst > 1e-9:
            print('REFUSED: V7 failed')
            return 2

    def seed_vec(col, alphas=C.ALPHAS, exclude=()):
        vals = []
        for s in C.SEEDS:
            xs = [r[col] for r in rows_cell if r['seed'] == s and r['alpha'] in alphas and (r['alpha'], s) not in exclude]
            vals.append(float(np.mean(xs)) if xs else math.nan)
        return np.array(vals)

    # ---------------- PRIMARY
    delta = seed_vec('H_minus_R_citl_OUT')
    prim = L.summarize(delta, rng('PRIMARY Delta H-R citl OUT seed_avg'), BOOT)
    prim['relevance_flag_abs_ge_0.01_and_interval_excludes_0'] = bool(abs(prim['mean']) >= RELEV and (prim['boot_hi'] < 0 or prim['boot_lo'] > 0))
    eq_cells = [(r['alpha'], r['seed']) for r in rows_cell if str(r['R_equals_H']) == 'True']
    sens = 'not applicable: 0 cells with R = H' if not eq_cells else L.summarize(seed_vec('H_minus_R_citl_OUT', exclude=eq_cells), rng('SENS'), BOOT)
    # ---------------- SECONDARY
    sec = []

    def add(family, scope, label, x):
        st = summ(L, x, label)
        sec.append({'family': family, 'scope': scope, **{k: st.get(k, '') for k in ('n', 'mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi', 'n_neg', 'n_pos', 'signflip_p', 'note')}})
        return st

    for fam, col in (('(a) D_R vs control, citl OUT', 'D_R_citl_OUT'), ('(b) Delta H-R, citl OUT', 'H_minus_R_citl_OUT')):
        add(fam, 'seed_avg', fam, seed_vec(col))
        ps, idx = [], []
        for al in C.ALPHAS:
            st = add(fam, f'alpha={al}', f'{fam} {al}', seed_vec(col, (al,)))
            ps.append(st.get('signflip_p', 1.0)); idx.append(len(sec) - 1)
        for i, hp in zip(idx, L.holm(ps)):
            sec[i]['holm_p_alphas'] = float(hp)
    tol = []
    for arm, col in (('R vs control', 'D_R_citl'), ('H vs control', 'D_H_citl')):
        for w in ('ER', 'LR'):
            st = add(f'(d) recovery {arm}', f'seed_avg {w}', f'REC {arm} {w}', seed_vec(f'{col}_{w}'))
            tol.append(f'{arm}, rounds {WINDOWS[w][0]}-{WINDOWS[w][1]}: mean {st["mean"]:+.5f}, t95 [{st.get("t_lo", math.nan):+.5f}, {st.get("t_hi", math.nan):+.5f}], '
                       f'boot95 [{st.get("boot_lo", math.nan):+.5f}, {st.get("boot_hi", math.nan):+.5f}]. {tolerance_text(st)}.')
    for m in SEC_METRICS:
        add('(e) D_R vs control', f'seed_avg {m} OUT', f'E R {m}', seed_vec(f'D_R_{m}_OUT'))
        add('(e) H-R', f'seed_avg {m} OUT', f'E HR {m}', seed_vec(f'H_minus_R_{m}_OUT'))
    add('(e) FIT-half Delta H-R citl OUT', 'seed_avg', 'FIT Delta', seed_vec('H_minus_R_citl_OUT_FIT'))
    for ov in sorted({r['overlap_with_H'] for r in rows_cell}):
        xs = [r['H_minus_R_citl_OUT'] for r in rows_cell if r['overlap_with_H'] == ov]
        sec.append({'family': '(f) overlap stratum (cells, descriptive)', 'scope': f'overlap={ov}', 'n': len(xs), 'mean': float(np.mean(xs)),
                    'sd': float(np.std(xs, ddof=1)) if len(xs) > 1 else math.nan})
    # (c) associations
    dR = np.array([r['D_R_citl_OUT'] for r in rows_cell]); dH = np.array([r['D_H_citl_OUT'] for r in rows_cell])
    gR = np.array([r['G_R'] for r in rows_cell]); gH = np.array([r['G_H'] for r in rows_cell])
    shR = np.array([r['removed_row_share_R'] for r in rows_cell]); shH = np.array([r['removed_row_share_H'] for r in rows_cell])
    seeds_arr = np.array([r['seed'] for r in rows_cell])

    def rmse_diff(ix):
        law = np.sqrt(np.mean((dR[ix] - (-RHO * gR[ix])) ** 2)); zero = np.sqrt(np.mean(dR[ix] ** 2))
        return law - zero, law, zero
    allix = np.arange(len(dR))
    d0, law0, zero0 = rmse_diff(allix)
    g = rng('LAW seed-cluster')
    us = np.array(C.SEEDS)
    bs = []
    for _ in range(BOOT):
        pick = g.choice(us, size=len(us), replace=True)
        ix = np.concatenate([allix[seeds_arr == s] for s in pick])
        bs.append(rmse_diff(ix)[0])
    assoc = {'law_RMSE_minus_rho_G_R': law0, 'zero_predictor_RMSE': zero0, 'RMSE_difference_law_minus_zero': d0,
             'RMSE_difference_seed_cluster_boot95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
             'pearson_D_R_vs_G_R': float(np.corrcoef(dR, gR)[0, 1]), 'pearson_D_R_vs_removed_share_R': float(np.corrcoef(dR, shR)[0, 1]),
             'pearson_D_H_vs_G_H': float(np.corrcoef(dH, gH)[0, 1]), 'pearson_D_H_vs_removed_share_H': float(np.corrcoef(dH, shH)[0, 1]),
             'pearson_D_all48_vs_G': float(np.corrcoef(np.r_[dR, dH], np.r_[gR, gH])[0, 1]),
             'pearson_D_all48_vs_removed_share': float(np.corrcoef(np.r_[dR, dH], np.r_[shR, shH])[0, 1]),
             'mean_removed_share_R': float(shR.mean()), 'mean_removed_share_H': float(shH.mean()),
             'mean_G_R': float(gR.mean()), 'mean_G_H': float(gH.mean()),
             'note': 'descriptive associations across cells (not independent); no causal interpretation (A2.1)'}
    # ---------------- write
    out.mkdir(parents=False, exist_ok=False)
    write_csv(out / 'random4_per_cell.csv', rows_cell)
    write_csv(out / 'random4_secondary.csv', sec)
    with open(out / 'random4_primary.json', 'x', encoding='utf-8') as f:
        json.dump({'estimand': 'Delta_s = mean over alphas of [D_H - D_R], CITL rounds 21-40, EVAL; unit = seed (n=8)',
                   'per_seed': {str(s): float(v) for s, v in zip(C.SEEDS, delta)}, **prim,
                   'test': 'exact two-sided sign-flip (enumeration of 2^8 sign assignments) under the symmetry assumption; level 0.05',
                   'intervals': 't 95% and seed-bootstrap 95% percentile (10,000; default_rng([20261031, crc32(label)])); descriptive of precision',
                   'R_equals_H_sensitivity': sens}, f, indent=2)
    with open(out / 'random4_associations.json', 'x', encoding='utf-8') as f:
        json.dump(assoc, f, indent=2)
    rep = [f'RANDOM-FOUR ANALYSIS (Amendment A2 v1.0) | {started}',
           'Post-hoc, internally frozen extension designed after the H results were seen; not an external preregistration.',
           'H vs R compares two outage-selection POLICIES; it does not isolate prevalence from removed-row share, client identity or partition structure.',
           '', 'PRIMARY (A2.6): Delta_s = mean over alphas of [D_H - D_R], CITL, rounds 21-40, EVAL; unit = seed (n = 8)',
           '  per seed: ' + '; '.join(f'{s}: {v:+.5f}' for s, v in zip(C.SEEDS, delta)),
           f"  mean {prim['mean']:+.5f} (SD {prim['sd']:.5f}); t95 [{prim['t_lo']:+.5f}, {prim['t_hi']:+.5f}]; boot95 [{prim['boot_lo']:+.5f}, {prim['boot_hi']:+.5f}]; "
           f"negative/positive seeds {prim['n_neg']}/{prim['n_pos']}; exact two-sided sign-flip p = {prim['signflip_p']:.4f}",
           '  The sign-flip p is exact under the stated symmetry assumption (independent seeds, Delta_s symmetric about 0 under H0); it is not an assumption-free randomisation test.',
           f'  Inference concerns the realised 24 draws and, under assumptions S1-S3, the expected contrast under uniform random-four selection (A2.9).',
           f'  R = H sensitivity: {sens if isinstance(sens, str) else json.dumps(sens)}', '', 'RECOVERY (A2.8): estimates first, tolerance statement separately; no equivalence claim.']
    rep += ['  ' + t for t in tol]
    rep += ['', 'SECONDARY / EXPLORATORY: see random4_secondary.csv and random4_associations.json (descriptive).',
            f"  removed-row share: R mean {assoc['mean_removed_share_R']:.3f} vs H mean {assoc['mean_removed_share_H']:.3f}; G: R mean {assoc['mean_G_R']:+.4f} vs H mean {assoc['mean_G_H']:+.4f}"]
    with open(out / 'random4_report.txt', 'x', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    with open(out / 'random4_checks_and_provenance.json', 'x', encoding='utf-8') as f:
        json.dump({'checks': checks, 'verifier_report_sha256': vsha, 'g1a_lib_sha256': G1A_LIB_SHA, 'analysis_script_sha256': C.sha256(Path(__file__)),
                   'common_sha256': C.sha256(HERE / 'r4_common.py'), 'inputs_sha256': inputs, 'python': platform.python_version(),
                   'numpy': np.__version__, 'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat()}, f, indent=2)
    print('\n'.join(rep))
    return 0


if __name__ == '__main__':
    sys.exit(main())
