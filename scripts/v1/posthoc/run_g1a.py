"""G1a: read-only reconstruction of BRFSS calibration trajectories and recovery from the saved arrays of the 48
confirmatory runs. Trains nothing; opens no checkpoint, no test split and no raw data file.

Run from the project root:
  venv\\Scripts\\python.exe -B phase2_baseline_validation\\brfss_2025\\g1a_calibration_diagnostics_2026-10-31\\run_g1a.py
Inputs  (read-only): results_alpha\\runs_v8_confirm_{outage,control}\\a<alpha>\\seed_<S>\\{config.json, standard\\
         round_probs.npz, labels_and_split.npz, history.csv, round_calibration.csv}; for cross-checks only:
         results_alpha\\confirm_analysis\\primary_confirmatory\\{primary_pair_table.csv, primary_summary.csv} and
         results_alpha\\confirm_analysis\\slope_a<alpha>\\slope_scores.csv.
Outputs: <this folder>\\outputs\\ (created exclusively; the script refuses to run if it exists). Nothing else is written.

Status of the analyses
  CONFIRMATORY (reproduction only): CITL paired difference on EVAL, windows OUT 21-40, ER 41-50, LR 51-60, seed-level
    (mean over alphas) and per alpha, n = 8 seeds. These reproduce the frozen protocol's primary and recovery outcomes.
  EXPLORATORY (new, defined in g1a_lib.py before any trajectory was computed): per-round trajectories of every metric,
    absolute CITL, log-loss, per-round slope/intercept, recovery times and shape, FIT-half sensitivity, reliability
    diagrams. Per-round intervals are pointwise t intervals across seeds, not simultaneous bands; no per-round tests.
Unit of inference: the seed. Rounds and prediction records are never treated as replicates.
"""
import csv
import hashlib
import io
import json
import math
import platform
import sys
import zlib
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g1a_lib as L  # noqa: E402
import test_g1a_synthetic as T  # noqa: E402

BRFSS = HERE.parent
RA = BRFSS / 'results_alpha'
OUT = HERE / 'outputs'
ALPHAS = ['0.2', '0.5', '1']
SEEDS = [92, 102, 112, 122, 132, 142, 152, 162]
ARMS = ['outage', 'control']
SPLITS = ['EVAL', 'FIT']
WINDOWS = {'PRE': (1, 20), 'OUT': (21, 40), 'ER': (41, 50), 'LR': (51, 60)}
METRICS = ['citl', 'abs_citl', 'ece', 'brier', 'logloss', 'slope_b', 'intercept_a', 'intercept_a1']
MARGIN = 0.003
BOOT = 10000
BOOT_SEED = 20261031
REL_ROUNDS = (20, 30, 40, 41, 45, 50, 60)
LABELS_SHA = 'fcae895e9769a413d2ebb3a04c767f7b0b267e4991fe93691b4c78998bb38dcf'
TRAIN_SCRIPT_SHA = '67b9250980fa9a9aebb0a9ebe72b283bde9685d9b6ff23252b88b7a1419a58e9'
READ = {}
CHECKS = []


def chk(cond, msg):
    CHECKS.append(('PASS' if cond else 'FAIL', msg))
    return bool(cond)


def rbytes(p):
    b = Path(p).read_bytes()
    READ[str(Path(p).relative_to(BRFSS.parents[1]))] = hashlib.sha256(b).hexdigest()
    return b


def rcsv(p):
    return list(csv.DictReader(io.StringIO(rbytes(p).decode('utf-8'))))


def rng_for(label):
    return np.random.default_rng([BOOT_SEED, zlib.crc32(label.encode('utf-8'))])


def wmean(x, w):
    lo, hi = WINDOWS[w]
    return float(np.mean(np.asarray(x, float)[lo - 1:hi]))


def write_csv(name, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(OUT / name, 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def fmt(x, nd=5):
    return 'NA' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:+.{nd}f}'


def main():
    if OUT.exists():
        sys.exit(f'refusing: {OUT} already exists (outputs are never overwritten)')
    # ---------------------------------------------------------------- 0. synthetic validation first
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = T.main()
    if rc != 0:
        print(buf.getvalue())
        sys.exit('synthetic validation failed: no real data processed, nothing written')
    OUT.mkdir()
    (OUT / 'figures').mkdir()
    (OUT / 'synthetic_tests.txt').write_text(buf.getvalue(), encoding='utf-8')
    started = datetime.now(timezone.utc).isoformat()

    # ---------------------------------------------------------------- 1. load runs
    chk(hashlib.sha256((BRFSS / 'run_fedavg_control_v8.py').read_bytes()).hexdigest() == TRAIN_SCRIPT_SHA,
        'training script on disk still has the frozen SHA-256 (context only; it is not executed)')
    runs, labels = {}, None
    for arm in ARMS:
        for a in ALPHAS:
            for s in SEEDS:
                d = RA / f'runs_v8_confirm_{arm}' / f'a{a}' / f'seed_{s}'
                cfg = json.loads(rbytes(d / 'config.json'))
                z = np.load(io.BytesIO(rbytes(d / 'standard' / 'round_probs.npz')), allow_pickle=False)
                lb = rbytes(d / 'standard' / 'labels_and_split.npz')
                lz = np.load(io.BytesIO(lb), allow_pickle=False)
                hist = rcsv(d / 'standard' / 'history.csv')
                rcal = rcsv(d / 'standard' / 'round_calibration.csv')
                chk(hashlib.sha256(lb).hexdigest() == LABELS_SHA, f'{arm} a{a} s{s}: labels_and_split hash as frozen')
                chk(z['rounds'].tolist() == list(range(1, 61)) and z['probs_eval'].shape == (60, 17128)
                    and z['probs_fit'].shape == (60, 17126), f'{arm} a{a} s{s}: round_probs has rounds 1..60 and both halves')
                chk(np.isfinite(z['probs_eval']).all() and np.isfinite(z['probs_fit']).all(), f'{arm} a{a} s{s}: probabilities finite')
                chk(cfg['args']['seed'] == s and f'a{a}' in cfg['args']['partition_file'].replace('\\', '/').split('/')
                    and cfg.get('test_data_loaded') is False and cfg.get('script') == 'run_fedavg_control_v8.py',
                    f'{arm} a{a} s{s}: config seed/alpha/no-test/script as expected')
                chk((cfg['args']['schedule_file'] is not None) == (arm == 'outage'), f'{arm} a{a} s{s}: schedule present only for outage')
                if labels is None:
                    labels = {k: lz[k] for k in ('y_val', 'fit_idx', 'ev_idx')}
                else:
                    chk(all(np.array_equal(labels[k], lz[k]) for k in labels), f'{arm} a{a} s{s}: labels/split identical to first run')
                runs[(arm, a, s)] = {'pe': z['probs_eval'], 'pf': z['probs_fit'], 'hist': hist, 'rcal': rcal}
    y_ev = labels['y_val'][labels['ev_idx']].astype(np.float64)
    y_fit = labels['y_val'][labels['fit_idx']].astype(np.float64)
    prev_ev = float(y_ev.mean())

    # ---------------------------------------------------------------- 2. pairing check on the raw arrays
    for a in ALPHAS:
        for s in SEEDS:
            o, c = runs[('outage', a, s)], runs[('control', a, s)]
            chk(np.array_equal(o['pe'][:20], c['pe'][:20]) and np.array_equal(o['pf'][:20], c['pf'][:20]),
                f'a{a} s{s}: rounds 1-20 probabilities bit-identical across arms (EVAL and FIT)')
            chk(not np.array_equal(o['pe'][20], c['pe'][20]), f'a{a} s{s}: arms differ from round 21')

    # ---------------------------------------------------------------- 3. per-round metrics
    M = {}
    rows_B = []
    for (arm, a, s), r in runs.items():
        for split in SPLITS:
            P, Y = (r['pe'], y_ev) if split == 'EVAL' else (r['pf'], y_fit)
            for t in range(60):
                m = L.all_metrics(P[t], Y)
                M[(arm, a, s, split, t + 1)] = m
                rows_B.append({'alpha': a, 'seed': s, 'arm': arm, 'split': split, 'round': t + 1, **m})
    write_csv('B_round_metrics_per_run.csv', rows_B)
    bad_fit = [k for k, v in M.items() if v['fit_status'] != 'ok' or v['a1_status'] != 'ok']
    chk(not bad_fit, f'slope/intercept fits converged for all {len(M)} run-split-rounds (non-ok: {len(bad_fit)})')

    # ---------------------------------------------------------------- 4. cross-checks against existing saved outputs
    worst = {'hist_citl': 0.0, 'rcal_citl': 0.0, 'rcal_ece': 0.0, 'rcal_brier': 0.0, 'rcal_logloss': 0.0,
             'hist_pcr_ece': 0.0, 'hist_pcr_brier': 0.0}
    for (arm, a, s), r in runs.items():
        rc_by_round = {}
        for row in r['rcal']:
            rc_by_round.setdefault(int(row['round']), row)
        for t in range(1, 61):
            m, h, rc = M[(arm, a, s, 'EVAL', t)], r['hist'][t - 1], rc_by_round[t]
            worst['hist_citl'] = max(worst['hist_citl'], abs(m['citl'] - (float(h['pcr_mean_pred']) - prev_ev)))
            worst['hist_pcr_ece'] = max(worst['hist_pcr_ece'], abs(m['ece'] - float(h['pcr_ece'])))
            worst['hist_pcr_brier'] = max(worst['hist_pcr_brier'], abs(m['brier'] - float(h['pcr_brier'])))
            worst['rcal_citl'] = max(worst['rcal_citl'], abs(m['citl'] - float(rc['eval_citl'])))
            worst['rcal_ece'] = max(worst['rcal_ece'], abs(m['ece'] - float(rc['eval_ece'])))
            worst['rcal_brier'] = max(worst['rcal_brier'], abs(m['brier'] - float(rc['eval_brier'])))
            worst['rcal_logloss'] = max(worst['rcal_logloss'], abs(m['logloss'] - float(rc['eval_logloss'])))
    slope_worst = {'b': 0.0, 'a': 0.0, 'a1': 0.0}
    n_slope = 0
    for a in ALPHAS:
        for row in rcsv(RA / 'confirm_analysis' / f'slope_a{a}' / 'slope_scores.csv'):
            if row['variant'] != 'raw' or row['status'] != 'ok':
                continue
            m = M[(row['arm'], a, int(row['seed']), 'EVAL', int(row['round']))]
            slope_worst['b'] = max(slope_worst['b'], abs(m['slope_b'] - float(row['b'])))
            slope_worst['a'] = max(slope_worst['a'], abs(m['intercept_a'] - float(row['a'])))
            slope_worst['a1'] = max(slope_worst['a1'], abs(m['intercept_a1'] - float(row['a1'])))
            n_slope += 1
    xrows = [{'quantity': k, 'max_abs_diff': v, 'n_compared': 2880} for k, v in worst.items()]
    xrows += [{'quantity': f'slope_scores_{k}', 'max_abs_diff': v, 'n_compared': n_slope} for k, v in slope_worst.items()]
    write_csv('A_crosscheck_per_round.csv', xrows)
    for x in xrows:
        tol = 1e-6 if x['quantity'].startswith(('hist', 'rcal')) else 1e-6
        chk(x['max_abs_diff'] <= tol, f"per-round cross-check {x['quantity']}: max |diff| {x['max_abs_diff']:.3e} <= {tol:g} over {x['n_compared']} values")

    # ---------------------------------------------------------------- 5. paired differences
    Dm = {}   # (a, s, split, metric) -> length-60 array
    rows_P = []
    for a in ALPHAS:
        for s in SEEDS:
            for split in SPLITS:
                for met in METRICS:
                    o = np.array([M[('outage', a, s, split, t)][met] for t in range(1, 61)])
                    c = np.array([M[('control', a, s, split, t)][met] for t in range(1, 61)])
                    Dm[(a, s, split, met)] = o - c
                for t in range(60):
                    rows_P.append({'alpha': a, 'seed': s, 'split': split, 'round': t + 1,
                                   **{f'D_{met}': float(Dm[(a, s, split, met)][t]) for met in METRICS}})
    write_csv('B_paired_D_per_pair_round.csv', rows_P)
    for met in METRICS:
        chk(all(np.all(Dm[(a, s, sp, met)][:20] == 0) for a in ALPHAS for s in SEEDS for sp in SPLITS),
            f'D_{met} exactly 0 in rounds 1-20 for all 24 pairs and both halves')

    def seed_vals(split, met, fn):
        """per-scope seed vectors: per alpha (n=8) and seed_avg (mean over alphas, n=8)."""
        per = {a: np.array([fn(Dm[(a, s, split, met)]) for s in SEEDS]) for a in ALPHAS}
        per['seed_avg'] = np.mean([per[a] for a in ALPHAS], axis=0)
        return per

    # ---------------------------------------------------------------- 6. A: primary reproduction (confirmatory)
    pair_tab = {(r['alpha'], int(r['seed'])): r for r in rcsv(RA / 'confirm_analysis' / 'primary_confirmatory' / 'primary_pair_table.csv')}
    summ = rcsv(RA / 'confirm_analysis' / 'primary_confirmatory' / 'primary_summary.csv')
    rows_Apair, worst_pair = [], 0.0
    for a in ALPHAS:
        for s in SEEDS:
            for w in ('OUT', 'ER', 'LR'):
                mine = wmean(Dm[(a, s, 'EVAL', 'citl')], w)
                theirs = float(pair_tab[(a, s)][f'D_citl_{w}'])
                worst_pair = max(worst_pair, abs(mine - theirs))
                rows_Apair.append({'alpha': a, 'seed': s, 'window': w, 'D_citl_recomputed': mine, 'D_citl_existing': theirs,
                                   'abs_diff': abs(mine - theirs)})
    write_csv('A_primary_reproduction_per_pair.csv', rows_Apair)
    chk(worst_pair <= 1e-9, f'pair-level D_citl (24 pairs x 3 windows) matches primary_pair_table.csv: max |diff| {worst_pair:.3e}')
    rows_A, worst_stat = [], 0.0
    for w in ('OUT', 'ER', 'LR'):
        per = seed_vals('EVAL', 'citl', lambda d, w=w: wmean(d, w))
        for scope in ALPHAS + ['seed_avg']:
            st = L.summarize(per[scope], rng_for(f'A citl EVAL {w} {scope}'), BOOT)
            ex_scope = 'seed_avg' if scope == 'seed_avg' else f'alpha={scope}'
            ex = [r for r in summ if r['scope'] == ex_scope and r['metric'] == 'citl' and r['window'] == w][0]
            for k in ('mean', 'sd', 't_lo', 't_hi', 'signflip_p'):
                worst_stat = max(worst_stat, abs(st[k] - float(ex[k])))
            same_counts = st['n_neg'] == int(ex['n_neg']) and st['n_pos'] == int(ex['n_pos'])
            chk(same_counts, f'A {w} {scope}: negative/positive seed counts match existing summary')
            rows_A.append({'status': 'CONFIRMATORY (reproduction)', 'window': w, 'scope': scope, **st,
                           'existing_mean': float(ex['mean']), 'existing_t_lo': float(ex['t_lo']), 'existing_t_hi': float(ex['t_hi']),
                           'existing_boot_lo': float(ex['boot_lo']), 'existing_boot_hi': float(ex['boot_hi']),
                           'existing_signflip_p': float(ex['signflip_p']), 'within_margin_t': st['t_lo'] >= -MARGIN and st['t_hi'] <= MARGIN,
                           'within_margin_boot': st['boot_lo'] >= -MARGIN and st['boot_hi'] <= MARGIN,
                           'per_seed': ';'.join(f'{s}:{v!r}' for s, v in zip(SEEDS, per[scope]))})
    write_csv('A_primary_reproduction_summary.csv', rows_A)
    chk(worst_stat <= 1e-9, f'deterministic statistics (mean, SD, t interval, sign-flip p) match primary_summary.csv: max |diff| {worst_stat:.3e}')

    # ---------------------------------------------------------------- 7. B: trajectory summaries (exploratory)
    rows_T = []
    for split in SPLITS:
        for met in METRICS:
            for t in range(60):
                per = seed_vals(split, met, lambda d, t=t: float(d[t]))
                for scope in ALPHAS + ['seed_avg']:
                    x = per[scope]
                    if np.all(x == 0):
                        rows_T.append({'split': split, 'metric': met, 'round': t + 1, 'scope': scope, 'n': 8, 'mean': 0.0, 'sd': 0.0,
                                       't_lo': 0.0, 't_hi': 0.0, 'n_neg': 0, 'n_pos': 0})
                        continue
                    m, sd, lo, hi = L.t_interval(x)
                    rows_T.append({'split': split, 'metric': met, 'round': t + 1, 'scope': scope, 'n': 8, 'mean': m, 'sd': sd,
                                   't_lo': lo, 't_hi': hi, 'n_neg': int((x < 0).sum()), 'n_pos': int((x > 0).sum())})
    write_csv('B_paired_trajectory_summary.csv', rows_T)
    # arm-level absolute trajectories (not paired): mean over seeds of C and |C| per arm
    rows_arm = []
    for split in SPLITS:
        for a in ALPHAS:
            for arm in ARMS:
                for t in range(1, 61):
                    v = np.array([M[(arm, a, s, split, t)]['citl'] for s in SEEDS])
                    av = np.abs(v)
                    rows_arm.append({'split': split, 'alpha': a, 'arm': arm, 'round': t, 'mean_citl': float(v.mean()),
                                     'min_citl': float(v.min()), 'max_citl': float(v.max()), 'mean_abs_citl': float(av.mean())})
    write_csv('B_arm_level_citl_trajectory.csv', rows_arm)
    # window summaries for every metric and split (exploratory except the reproduction above)
    rows_W = []
    for split in SPLITS:
        for met in METRICS:
            for w in ('OUT', 'ER', 'LR'):
                per = seed_vals(split, met, lambda d, w=w: wmean(d, w))
                for scope in ALPHAS + ['seed_avg']:
                    st = L.summarize(per[scope], rng_for(f'W {split} {met} {w} {scope}'), BOOT)
                    conf = split == 'EVAL' and met == 'citl'
                    rows_W.append({'status': 'CONFIRMATORY (reproduction)' if conf else 'EXPLORATORY', 'split': split, 'metric': met,
                                   'window': w, 'scope': scope, **st})
    write_csv('B_window_summary_all_metrics.csv', rows_W)

    # ---------------------------------------------------------------- 8. C: recovery (exploratory)
    rows_R, REC = [], {}
    ctrl_noise = {}
    for split in SPLITS:
        for a in ALPHAS:
            for s in SEEDS:
                rec = L.recovery(Dm[(a, s, split, 'citl')], MARGIN)
                cc = np.array([M[('control', a, s, split, t)]['citl'] for t in range(41, 61)])
                rec['control_sd_first_diff_41_60'] = float(np.std(np.diff(cc), ddof=1))
                REC[(split, a, s)] = rec
                rows_R.append({'split': split, 'alpha': a, 'seed': s, **rec})
    write_csv('C_recovery_per_pair.csv', rows_R)
    rows_RS = []
    time_keys = ('t_enter', 't_sustain', 't_half', 't_rel10')
    num_keys = ('d40', 'd41', 'd45', 'd50', 'd60', 'frac_remaining_41', 'n_up', 'n_cross', 'overshoot', 'max_abs_post',
                'mean_abs_41_60', 'control_sd_first_diff_41_60')
    for split in SPLITS:
        for scope in ALPHAS + ['all_24_pairs']:
            recs = [REC[(split, a, s)] for a in (ALPHAS if scope == 'all_24_pairs' else [scope]) for s in SEEDS]
            row = {'split': split, 'scope': scope, 'n_pairs': len(recs)}
            for k in time_keys:
                v = [r[k] for r in recs if r[k] is not None]
                row[f'{k}_reached'] = len(v)
                row[f'{k}_median'] = float(np.median(v)) if v else math.nan
                row[f'{k}_min'] = min(v) if v else math.nan
                row[f'{k}_max'] = max(v) if v else math.nan
            for k in num_keys:
                v = np.array([r[k] for r in recs], float)
                row[f'{k}_mean'] = float(np.nanmean(v))
                row[f'{k}_min'] = float(np.nanmin(v))
                row[f'{k}_max'] = float(np.nanmax(v))
            row['n_monotone_abs'] = sum(1 for r in recs if r['n_up'] == 0)
            rows_RS.append(row)
    write_csv('C_recovery_summary.csv', rows_RS)
    # alpha contrasts at seed level (exploratory): per-seed difference of the recovery descriptor between alphas
    rows_RC = []
    for k in ('t_sustain', 't_enter', 'd41', 'overshoot', 'mean_abs_41_60'):
        ps, tmp = [], []
        for a1, a2 in (('0.5', '0.2'), ('1', '0.2'), ('1', '0.5')):
            v1 = [REC[('EVAL', a1, s)][k] for s in SEEDS]
            v2 = [REC[('EVAL', a2, s)][k] for s in SEEDS]
            diffs = np.array([x - y for x, y in zip(v1, v2) if x is not None and y is not None], float)
            if len(diffs) >= 2 and not np.all(diffs == 0):
                st = L.summarize(diffs, rng_for(f'RC {k} {a1}-{a2}'), BOOT)
            else:
                st = {'n': len(diffs), 'mean': float(diffs.mean()) if len(diffs) else math.nan, 'signflip_p': 1.0}
            tmp.append({'descriptor': k, 'contrast': f'alpha {a1} - alpha {a2}', **st})
            ps.append(st['signflip_p'])
        for r, hp in zip(tmp, L.holm(ps)):
            r['holm_p_3contrasts'] = float(hp)
            r['status'] = 'EXPLORATORY'
            rows_RC.append(r)
    write_csv('C_recovery_alpha_contrasts.csv', rows_RC)

    # ---------------------------------------------------------------- 9. D: FIT vs EVAL (exploratory sensitivity)
    rows_FE = []
    for met in ('citl', 'abs_citl', 'ece', 'brier', 'logloss', 'slope_b', 'intercept_a1'):
        for w in ('OUT', 'ER', 'LR'):
            ev = np.array([wmean(Dm[(a, s, 'EVAL', met)], w) for a in ALPHAS for s in SEEDS])
            fi = np.array([wmean(Dm[(a, s, 'FIT', met)], w) for a in ALPHAS for s in SEEDS])
            sev = np.mean(ev.reshape(3, 8), axis=0)
            sfi = np.mean(fi.reshape(3, 8), axis=0)
            stE = L.summarize(sev, rng_for(f'FE EVAL {met} {w}'), BOOT)
            stF = L.summarize(sfi, rng_for(f'FE FIT {met} {w}'), BOOT)
            dif = sfi - sev
            rows_FE.append({'metric': met, 'window': w, 'EVAL_mean': stE['mean'], 'EVAL_boot_lo': stE['boot_lo'], 'EVAL_boot_hi': stE['boot_hi'],
                            'EVAL_t_lo': stE['t_lo'], 'EVAL_t_hi': stE['t_hi'], 'EVAL_n_neg': stE['n_neg'],
                            'FIT_mean': stF['mean'], 'FIT_boot_lo': stF['boot_lo'], 'FIT_boot_hi': stF['boot_hi'],
                            'FIT_t_lo': stF['t_lo'], 'FIT_t_hi': stF['t_hi'], 'FIT_n_neg': stF['n_neg'],
                            'seed_level_FIT_minus_EVAL_mean': float(dif.mean()), 'seed_level_FIT_minus_EVAL_maxabs': float(np.abs(dif).max()),
                            'pair_level_corr_FIT_EVAL': float(np.corrcoef(ev, fi)[0, 1]) if np.std(ev) > 0 and np.std(fi) > 0 else math.nan,
                            'FIT_within_margin_boot': (stF['boot_lo'] >= -MARGIN and stF['boot_hi'] <= MARGIN) if met == 'citl' else ''})
    write_csv('D_fit_vs_eval.csv', rows_FE)

    # ---------------------------------------------------------------- 10. E: reliability (exploratory)
    rows_E = []
    for (arm, a, s), r in runs.items():
        for t in REL_ROUNDS:
            for b, cnt, mp, orr in L.reliability(np.asarray(r['pe'][t - 1], np.float64), y_ev):
                rows_E.append({'alpha': a, 'seed': s, 'arm': arm, 'split': 'EVAL', 'round': t, 'bin': b, 'count': cnt,
                               'mean_pred': mp, 'obs_rate': orr})
    write_csv('E_reliability_bins_EVAL.csv', rows_E)
    # cross-check the saved round_calibration.csv bins
    worst_bin = 0.0
    for (arm, a, s), r in runs.items():
        saved = {(int(x['round']), int(x['bin'])): x for x in r['rcal']}
        for t in REL_ROUNDS:
            for b, cnt, mp, orr in L.reliability(np.asarray(r['pe'][t - 1], np.float64), y_ev):
                sv = saved[(t, b)]
                worst_bin = max(worst_bin, abs(mp - float(sv['mean_pred'])), abs(orr - float(sv['obs_rate'])), abs(cnt - int(sv['count'])))
    chk(worst_bin <= 1e-6, f'reliability bins match saved round_calibration.csv at rounds {REL_ROUNDS}: max |diff| {worst_bin:.3e}')

    # ---------------------------------------------------------------- 11. figures
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r_ax = np.arange(1, 61)
    tsum = {(x['split'], x['metric'], x['scope'], x['round']): x for x in rows_T}
    colors = {'0.2': '#1b6ca8', '0.5': '#d1495b', '1': '#2e933c', 'seed_avg': '#222222'}
    labels_m = {'citl': 'D CITL (outage - control)', 'abs_citl': 'D |CITL|', 'ece': 'D ECE', 'brier': 'D Brier',
                'logloss': 'D log-loss', 'slope_b': 'D calibration slope b', 'intercept_a': 'D intercept a (joint fit)',
                'intercept_a1': 'D intercept a1 (slope = 1)'}
    for split in SPLITS:
        fig, axes = plt.subplots(4, 2, figsize=(12, 13), sharex=True)
        for ax, met in zip(axes.ravel(), METRICS):
            for scope in ALPHAS + ['seed_avg']:
                mean = np.array([tsum[(split, met, scope, t)]['mean'] for t in r_ax])
                ax.plot(r_ax, mean, color=colors[scope], lw=2.2 if scope == 'seed_avg' else 1.2,
                        label='seed average' if scope == 'seed_avg' else f'alpha {scope}')
                if scope == 'seed_avg':
                    lo = np.array([tsum[(split, met, scope, t)]['t_lo'] for t in r_ax])
                    hi = np.array([tsum[(split, met, scope, t)]['t_hi'] for t in r_ax])
                    ax.fill_between(r_ax, lo, hi, color=colors[scope], alpha=0.15, lw=0)
            ax.axvspan(21, 40, color='#999999', alpha=0.12, lw=0)
            ax.axhline(0, color='black', lw=0.6)
            if met == 'citl':
                ax.axhline(MARGIN, color='black', lw=0.6, ls=':'); ax.axhline(-MARGIN, color='black', lw=0.6, ls=':')
            ax.set_title(labels_m[met], fontsize=10)
        axes[0, 0].legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel('round')
        fig.suptitle(f'G1a paired trajectories, {split} half (exploratory). Shaded: outage rounds 21-40; band: pointwise t95 of seed average (n=8)', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(OUT / 'figures' / f'B_paired_trajectories_{split}.png', dpi=130)
        plt.close(fig)
    # recovery zoom, EVAL CITL, per pair
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, a in zip(axes, ALPHAS):
        for s in SEEDS:
            ax.plot(np.arange(36, 61), Dm[(a, s, 'EVAL', 'citl')][35:60], lw=1, alpha=0.8, label=str(s))
        ax.axhspan(-MARGIN, MARGIN, color='#2e933c', alpha=0.12, lw=0)
        ax.axvline(40.5, color='black', lw=0.8, ls='--')
        ax.set_title(f'alpha {a}: D CITL rounds 36-60 (EVAL), each line a seed', fontsize=9)
        ax.set_xlabel('round')
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / 'C_recovery_per_pair_EVAL.png', dpi=130)
    plt.close(fig)
    # arm-level absolute CITL
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    arm_t = {(x['split'], x['alpha'], x['arm'], x['round']): x for x in rows_arm}
    for ax, a in zip(axes, ALPHAS):
        for arm, col in (('control', '#1b6ca8'), ('outage', '#d1495b')):
            v = np.array([arm_t[('EVAL', a, arm, t)]['mean_citl'] for t in r_ax])
            lo = np.array([arm_t[('EVAL', a, arm, t)]['min_citl'] for t in r_ax])
            hi = np.array([arm_t[('EVAL', a, arm, t)]['max_citl'] for t in r_ax])
            ax.plot(r_ax, v, color=col, lw=1.8, label=f'{arm} (mean of 8 seeds)')
            ax.fill_between(r_ax, lo, hi, color=col, alpha=0.12, lw=0)
        ax.axvspan(21, 40, color='#999999', alpha=0.12, lw=0); ax.axhline(0, color='black', lw=0.6)
        ax.set_title(f'alpha {a}: arm-level CITL (EVAL); band = seed min-max', fontsize=9); ax.set_xlabel('round')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / 'B_arm_level_citl_EVAL.png', dpi=130)
    plt.close(fig)
    # reliability diagrams: mean over seeds of per-run equal-mass bins
    fig, axes = plt.subplots(3, 4, figsize=(15, 11))
    rel_idx = {}
    for r in rows_E:
        rel_idx.setdefault((r['alpha'], r['arm'], r['round']), []).append(r)
    for i, a in enumerate(ALPHAS):
        for j, t in enumerate((20, 40, 41, 60)):
            ax = axes[i, j]
            for arm, col in (('control', '#1b6ca8'), ('outage', '#d1495b')):
                rr = rel_idx[(a, arm, t)]
                mp = np.array([[x['mean_pred'] for x in rr if x['seed'] == s] for s in SEEDS])
                orr = np.array([[x['obs_rate'] for x in rr if x['seed'] == s] for s in SEEDS])
                for k in range(len(SEEDS)):
                    ax.plot(mp[k], orr[k], color=col, lw=0.5, alpha=0.35)
                ax.plot(mp.mean(axis=0), orr.mean(axis=0), 'o-', color=col, lw=1.6, ms=3, label=arm)
            lim = max(0.75, float(np.nanmax(orr)) + 0.02)
            ax.plot([0, lim], [0, lim], color='black', lw=0.6, ls=':')
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            ax.set_title(f'alpha {a}, round {t}', fontsize=9)
            if i == 2:
                ax.set_xlabel('mean predicted (bin)')
            if j == 0:
                ax.set_ylabel('observed rate (bin)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Reliability, EVAL half, 10 equal-mass bins per run; thin = seeds, thick = bin-wise seed mean (exploratory)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / 'figures' / 'E_reliability_EVAL.png', dpi=130)
    plt.close(fig)
    # FIT vs EVAL scatter of pair-level OUT D_citl
    ev = np.array([wmean(Dm[(a, s, 'EVAL', 'citl')], 'OUT') for a in ALPHAS for s in SEEDS])
    fi = np.array([wmean(Dm[(a, s, 'FIT', 'citl')], 'OUT') for a in ALPHAS for s in SEEDS])
    fig, ax = plt.subplots(figsize=(5, 5))
    for k, a in enumerate(ALPHAS):
        ax.scatter(ev[k * 8:(k + 1) * 8], fi[k * 8:(k + 1) * 8], color=colors[a], label=f'alpha {a}', s=22)
    lo, hi = min(ev.min(), fi.min()) - 0.003, max(ev.max(), fi.max()) + 0.003
    ax.plot([lo, hi], [lo, hi], color='black', lw=0.6, ls=':')
    ax.set_xlabel('D CITL rounds 21-40, EVAL'); ax.set_ylabel('D CITL rounds 21-40, FIT'); ax.legend(fontsize=8)
    ax.set_title('FIT vs EVAL, 24 pairs (exploratory)', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / 'D_fit_vs_eval_OUT_citl.png', dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------- 12. provenance and report
    write_csv('input_manifest_sha256.csv', [{'path': k, 'sha256': v} for k, v in sorted(READ.items())])
    env = {'python': platform.python_version(), 'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
           'scipy': __import__('scipy').__version__, 'platform': platform.platform(), 'started_utc': started,
           'finished_utc': datetime.now(timezone.utc).isoformat(),
           'scripts_sha256': {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                              for n in ('g1a_lib.py', 'test_g1a_synthetic.py', 'run_g1a.py')}}
    (OUT / 'environment_and_scripts.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    settings = {'alphas': ALPHAS, 'seeds': SEEDS, 'windows': WINDOWS, 'metrics': METRICS, 'margin': MARGIN, 'bootstrap': BOOT,
                'bootstrap_seed': BOOT_SEED, 'bootstrap_rng': 'default_rng([20261031, crc32(label)])', 'reliability_rounds': REL_ROUNDS,
                'ece_bins': 10, 'logit_clip': L.EPS, 'newton': {'grad_tol': L.GRAD_TOL, 'max_iter': L.MAX_ITER},
                'unit': 'seed (n=8); seed_avg = mean over the 3 alphas within seed', 'confirmatory': 'EVAL CITL OUT/ER/LR reproduction only'}
    (OUT / 'analysis_settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    with open(OUT / 'checks.txt', 'x', encoding='utf-8') as f:
        for st, msg in CHECKS:
            f.write(f'{st}  {msg}\n')
        nf = sum(1 for st, _ in CHECKS if st == 'FAIL')
        f.write(f'\n{len(CHECKS)} checks, {nf} failed\n')
    print(f'{len(CHECKS)} checks, {sum(1 for s_, _ in CHECKS if s_ == "FAIL")} failed')
    for st, msg in CHECKS:
        if st == 'FAIL':
            print('FAIL', msg)
    # output manifest last
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    with open(OUT / 'output_manifest_sha256.txt', 'x', encoding='utf-8') as f:
        for p in files:
            f.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
