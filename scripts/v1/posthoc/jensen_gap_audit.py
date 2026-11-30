"""Jensen-gap audit (post-hoc, read-only).

Reads the ORIGINAL confirmatory no-outage control runs (protocol confirmatory v1, run_fedavg_control_v8.py) and
the partition/data files they were trained on. Writes ONLY into the folder containing this script.

Quantities (per cell = alpha x seed; 3 x 8 = 24 cells; control arm, all 10 clients present every round):
  p_k      = positives_k / n_k from the partition indices + y_train      (client prevalence)
  pi_train = sum_k positives_k / sum_k n_k                               (overall training prevalence)
  g_a      = sum_k (n_k/N) * logit(p_k) - logit(pi_train)                (LOG-ODDS; exactly as in v8 line 386)
  delta_j  = -s * g_a, s = 1                                             (LOG-ODDS intercept correction; v8 line 398)
Observed, pre-outage window rounds 1-20, EVAL half of validation:
  citl_pre        = mean_r [ mean_i p_i(r) - pi_eval ]                   (PROBABILITY scale; GR12 'abs_citl_control')
  logit_gap_pre   = mean_r [ logit(mean_i p_i(r)) - logit(pi_eval) ]     (log-odds of the MEAN probability)
  delta_req_pre   = mean_r [ d : mean_i sigmoid(logit p_i(r) + d) = pi_eval ]   (LOG-ODDS intercept shift that
                    would zero CITL on EVAL; same bisection as v8 val_shift_delta)
  j_prob_effect   = mean_r [ mean_i sigmoid(logit p_i(r) + delta_j) - mean_i p_i(r) ]  (PROBABILITY-scale effect of
                    applying delta_j to the actual predictions; exact, not linearised)
  jensen_implied_offset_prob = -j_prob_effect  (the probability-scale offset the Jensen term would 'explain')
  citl_after_j    = mean_r [ mean_i sigmoid(logit p_i(r) + delta_j) - pi_eval ]
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
ROOT = Path(r'F:\Research_work2\9oct_conference_paper\scaffold_Quorumfedavg_fl_healthcare')
BR = ROOT / 'phase2_baseline_validation' / 'brfss_2025'
RUNS = BR / 'results_alpha' / 'runs_v8_confirm_control'
PARTS = BR / 'results_alpha_confirm'
DATA = BR / 'results_validation' / 'brfss_processed.npz'
GR12 = BR / 'gr12_absolute_calibration_2026-11-01' / 'out' / 'absolute_citl_auroc_summary.csv'
SCRIPT_V8 = BR / 'run_fedavg_control_v8.py'
ALPHAS = [('a0.2', 0.2), ('a0.5', 0.5), ('a1', 1.0)]
SEEDS = [92, 102, 112, 122, 132, 142, 152, 162]
PRE = (1, 20)
CLIP = 1e-7  # v8 logit_shift / val_shift_delta clip
PCLIP = 1e-6  # v8 client-prevalence clip

checks, manifest, missing = [], [], []


def chk(ok, msg):
    checks.append(('PASS' if ok else 'FAIL') + ': ' + msg)
    if not ok:
        print('FAIL:', msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def need(p):
    if not Path(p).exists():
        missing.append(str(p))
        return False
    manifest.append((str(p), sha(p)))
    return True


def logit(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log(x / (1 - x))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def shift_mean(p, d):
    pc = np.clip(p.astype(np.float64), CLIP, 1 - CLIP)
    return float(sigmoid(np.log(pc / (1 - pc)) + d).mean())


def val_shift_delta(p, target):  # identical algorithm to v8 val_shift_delta
    pc = np.clip(p.astype(np.float64), CLIP, 1 - CLIP)
    z = np.log(pc / (1 - pc))
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if sigmoid(z + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    for p in (DATA, SCRIPT_V8, GR12):
        need(p)
    if missing:
        raise SystemExit(f'missing inputs: {missing}')
    data_sha = sha(DATA)
    with np.load(DATA, allow_pickle=False) as d:
        y_train = d['y_train'].astype(np.float64).reshape(-1)

    gr12 = {}
    for r in csv.DictReader(open(GR12, encoding='utf-8')):
        if r['quantity'] == 'abs_citl_control' and r['window'] == 'PRE' and r['scope'].startswith('alpha='):
            a = float(r['scope'].split('=')[1])
            gr12[a] = {int(k): float(v) for k, v in (kv.split(':') for kv in r['per_seed'].split(';') if kv)}

    rows, client_rows, per_round_all = [], [], []
    for adir, alpha in ALPHAS:
        for s in SEEDS:
            run = RUNS / adir / f'seed_{s}'
            files = {k: run / v for k, v in {
                'config': 'config.json', 'history': 'standard/history.csv',
                'rcal': 'standard/round_calibration.csv', 'crs': 'standard/client_round_stats.csv',
                'labels': 'standard/labels_and_split.npz', 'probs': 'standard/round_probs.npz'}.items()}
            part = PARTS / adir / f'brfss_client_partitions_seed{s}.npz'
            ok = all([need(f) for f in files.values()] + [need(part)])
            if not ok:
                continue
            cfg = json.loads(files['config'].read_text(encoding='utf-8'))
            ar = cfg['args']
            tag = f'alpha={alpha} seed={s}'
            chk(cfg['script'] == 'run_fedavg_control_v8.py' and ar['schedule_file'] is None and ar['seed'] == s
                and ar['jensen_scale'] == 1.0 and ar['count_drift_sigma'] == 0.0 and ar['heldout_eval']
                and ar['log_corrections'] and ar['prior_correct'] == 'none',
                f'{tag}: config is v8 control, no schedule, s=1, no count drift, heldout EVAL')
            chk(cfg['data_sha256'] == data_sha, f'{tag}: data sha256 matches brfss_processed.npz')
            chk(cfg['partition_sha256'] == sha(part), f'{tag}: partition sha256 matches')

            # --- client sizes / prevalences recomputed from partition indices + y_train
            with np.load(part, allow_pickle=False) as d:
                K = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
                idx = [d[f'client_{i}_indices'] for i in range(K)]
            n = np.array([len(i) for i in idx], dtype=np.float64)
            pos = np.array([y_train[i].sum() for i in idx])
            p = pos / n
            chk(np.array_equal(n, np.array(cfg['client_sizes'], dtype=np.float64)), f'{tag}: n_k == config client_sizes')
            chk(np.max(np.abs(p - np.array(cfg['client_positive_rate']))) < 1e-6,
                f'{tag}: p_k == config client_positive_rate (float32 tol 1e-6)')
            crs = pd.read_csv(files['crs'])
            c1 = crs[crs['round'] == 1].sort_values('client')
            chk(np.array_equal(c1['n'].to_numpy(float), n) and np.max(np.abs(c1['prevalence'].to_numpy() - p)) < 1e-12,
                f'{tag}: n_k, p_k == client_round_stats.csv')
            pi_train = float(pos.sum() / n.sum())
            w = n / n.sum()
            pk = np.clip(p, PCLIP, 1 - PCLIP)
            g_a = float((w * logit(pk)).sum() - logit(pi_train))
            delta_j = -1.0 * g_a

            # --- logged values
            h = pd.read_csv(files['history'])
            hp = h[(h['round'] >= PRE[0]) & (h['round'] <= PRE[1])]
            chk(len(hp) == 20 and (h['n_available'] == K).all(), f'{tag}: 20 pre-outage rounds, all {K} clients present in all 60 rounds')
            chk(np.max(np.abs(h['pcj_delta'].to_numpy() - delta_j)) < 1e-9,
                f'{tag}: logged pcj_delta == recomputed delta_j in every round (max diff '
                f'{np.max(np.abs(h["pcj_delta"].to_numpy() - delta_j)):.1e})')

            with np.load(files['labels'], allow_pickle=False) as d:
                yv = d['y_val'].astype(np.float64).reshape(-1)
                ev_idx, fit_idx = d['ev_idx'], d['fit_idx']
            y_ev = yv[ev_idx]
            pi_eval, pi_fit, pi_val = float(y_ev.mean()), float(yv[fit_idx].mean()), float(yv.mean())
            with np.load(files['probs'], allow_pickle=False) as d:
                pe = d['probs_eval']
                rr = d['rounds']
            rc = pd.read_csv(files['rcal']).drop_duplicates('round').set_index('round')

            per_r = []
            for r in range(PRE[0], PRE[1] + 1):
                t = int(np.flatnonzero(rr == r)[0])
                pr = pe[t].astype(np.float64)
                mp = float(np.clip(pr, CLIP, 1 - CLIP).mean())  # == v8 logit_shift(probs,0) path
                citl = mp - pi_eval
                mj = shift_mean(pr, delta_j)
                pcl = np.clip(pr, CLIP, 1 - CLIP)
                per_r.append({
                    'citl': citl,
                    'logit_gap': float(logit(mp) - logit(pi_eval)),
                    'delta_req': val_shift_delta(pr, pi_eval),
                    'j_prob_effect': mj - mp,
                    'lin_j_prob_effect': float((pcl * (1 - pcl)).mean() * delta_j),
                    'citl_after_j': mj - pi_eval,
                    'mean_logit': float(np.log(pcl / (1 - pcl)).mean()),
                    'logged_citl': float(rc.loc[r, 'eval_citl']),
                    'logged_pcj_mean_pred': float(h.loc[h['round'] == r, 'pcj_mean_pred'].iloc[0]),
                    'logged_pcr_mean_pred': float(h.loc[h['round'] == r, 'pcr_mean_pred'].iloc[0]),
                    'logged_pcv_delta': float(h.loc[h['round'] == r, 'pcv_delta'].iloc[0]),
                    'eval_prev_logged': float(rc.loc[r, 'eval_prevalence']),
                })
            R = pd.DataFrame(per_r)
            chk(np.max(np.abs(R['citl'] - R['logged_citl'])) < 1e-6,
                f'{tag}: recomputed per-round CITL == round_calibration.csv eval_citl (max diff {np.max(np.abs(R["citl"] - R["logged_citl"])):.1e})')
            chk(np.max(np.abs((R['citl_after_j'] + pi_eval) - R['logged_pcj_mean_pred'])) < 1e-6,
                f'{tag}: recomputed j-corrected EVAL mean == logged pcj_mean_pred')
            chk(np.max(np.abs(R['eval_prev_logged'] - pi_eval)) < 1e-12, f'{tag}: EVAL prevalence matches labels_and_split')
            citl_pre = float(R['citl'].mean())
            if alpha in gr12 and s in gr12[alpha]:
                chk(abs(citl_pre - gr12[alpha][s]) < 1e-9,
                    f'{tag}: CITL rounds 1-20 reproduces GR12 abs_citl_control PRE ({citl_pre:.6f} vs {gr12[alpha][s]:.6f})')
            else:
                missing.append(f'GR12 PRE reference value for {tag}')

            R.insert(0, 'round', range(PRE[0], PRE[1] + 1)); R.insert(0, 'seed', s); R.insert(0, 'alpha', alpha)
            R['delta_j'] = delta_j
            per_round_all.append(R)
            rows.append({
                'alpha': alpha, 'seed': s, 'n_clients': K, 'N_train': int(n.sum()),
                'pi_train': pi_train, 'pi_eval': pi_eval, 'pi_fit': pi_fit, 'pi_val_full': pi_val,
                'client_n': ';'.join(str(int(v)) for v in n),
                'client_prev': ';'.join(f'{v:.10f}' for v in p),
                'n_clients_prev_gt_0.5': int((p > 0.5).sum()),
                'weight_share_prev_gt_0.5': float(w[p > 0.5].sum()),
                'min_client_prev': float(p.min()), 'max_client_prev': float(p.max()),
                'weighted_sd_client_prev': float(np.sqrt((w * (p - pi_train) ** 2).sum())),
                'weighted_mean_logit_pk': float((w * logit(pk)).sum()),
                'logit_pi_train': float(logit(pi_train)),
                'g_a_logodds': g_a, 'delta_j_logodds': delta_j,
                'g_a_naive_prob_translation': float(sigmoid(logit(pi_train) + g_a) - pi_train),
                'citl_pre_prob': citl_pre,
                'logit_gap_pre_logodds': float(R['logit_gap'].mean()),
                'delta_req_pre_logodds': float(R['delta_req'].mean()),
                'logged_pcv_delta_pre_logodds_FIT': float(R['logged_pcv_delta'].mean()),
                'j_prob_effect_pre': float(R['j_prob_effect'].mean()),
                'jensen_implied_offset_prob': float(-R['j_prob_effect'].mean()),
                'lin_jensen_implied_offset_prob': float(-R['lin_j_prob_effect'].mean()),
                'citl_after_j_pre_prob': float(R['citl_after_j'].mean()),
                'ratio_delta_req_over_delta_j': float(R['delta_req'].mean() / delta_j),
                'resid_delta_req_minus_delta_j': float(R['delta_req'].mean() - delta_j),
                'train_minus_eval_prev': pi_train - pi_eval,
            })
            for k in range(K):
                client_rows.append({'alpha': alpha, 'seed': s, 'client': k, 'n_k': int(n[k]), 'positives_k': int(pos[k]),
                                    'p_k': p[k], 'w_k': w[k], 'logit_p_k': float(logit(pk[k]))})

    if missing:
        (OUT / 'MISSING_EVIDENCE.txt').write_text('\n'.join(missing), encoding='utf-8')
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'jensen_gap_24_cells.csv', index=False, float_format='%.10g')
    pd.DataFrame(client_rows).to_csv(OUT / 'client_level_inputs_240_rows.csv', index=False, float_format='%.10g')

    # ---------------- summary by alpha
    sumcols = ['pi_train', 'pi_eval', 'g_a_logodds', 'delta_j_logodds', 'citl_pre_prob', 'logit_gap_pre_logodds',
               'delta_req_pre_logodds', 'jensen_implied_offset_prob', 'citl_after_j_pre_prob',
               'ratio_delta_req_over_delta_j', 'weighted_sd_client_prev', 'weight_share_prev_gt_0.5']
    srows = []
    for scope, sub in [(f'alpha={a}', df[df.alpha == a]) for _, a in ALPHAS] + [('all_24', df)]:
        for c in sumcols:
            v = sub[c].to_numpy()
            srows.append({'scope': scope, 'quantity': c, 'n': len(v), 'mean': v.mean(), 'sd': v.std(ddof=1),
                          'min': v.min(), 'median': np.median(v), 'max': v.max(),
                          'n_negative': int((v < 0).sum()), 'n_positive': int((v > 0).sum())})
    pd.DataFrame(srows).to_csv(OUT / 'jensen_gap_summary_by_alpha.csv', index=False, float_format='%.10g')

    # ---------------- correlations
    rng = np.random.default_rng(20261124)
    pairs = [('g_a_logodds', 'citl_pre_prob', 'mixed scale (log-odds vs probability): the comparison under audit'),
             ('g_a_logodds', 'logit_gap_pre_logodds', 'log-odds vs log-odds of mean probability (jensen_gap.py definition)'),
             ('delta_j_logodds', 'delta_req_pre_logodds', 'log-odds vs log-odds: predicted vs required intercept shift'),
             ('jensen_implied_offset_prob', 'citl_pre_prob', 'probability vs probability (exact transform of delta_j)')]
    crow = []
    for x, y, note in pairs:
        X, Y = df[x].to_numpy(), df[y].to_numpy()
        pr, pp = stats.pearsonr(X, Y)
        sr, sp = stats.spearmanr(X, Y)
        crow.append({'x': x, 'y': y, 'scope': 'all_24_cells', 'n': 24, 'pearson_r': pr, 'pearson_p': pp,
                     'spearman_rho': sr, 'spearman_p': sp, 'note': note})
        for _, a in ALPHAS:
            m = df.alpha == a
            pr, pp = stats.pearsonr(X[m], Y[m])
            sr, sp = stats.spearmanr(X[m], Y[m])
            crow.append({'x': x, 'y': y, 'scope': f'within alpha={a}', 'n': int(m.sum()), 'pearson_r': pr,
                         'pearson_p': pp, 'spearman_rho': sr, 'spearman_p': sp, 'note': note})
        # between-alpha (3 group means; descriptive only)
        gm = df.groupby('alpha')[[x, y]].mean()
        crow.append({'x': x, 'y': y, 'scope': 'between alpha (3 group means; descriptive, no p-value)', 'n': 3,
                     'pearson_r': float(np.corrcoef(gm[x], gm[y])[0, 1]), 'pearson_p': np.nan,
                     'spearman_rho': float(stats.spearmanr(gm[x], gm[y])[0]), 'spearman_p': np.nan, 'note': note})
        # pooled within-alpha (alpha-demeaned) + stratified permutation p
        Xc = X - df.groupby('alpha')[x].transform('mean').to_numpy()
        Yc = Y - df.groupby('alpha')[y].transform('mean').to_numpy()
        r_w = float(np.corrcoef(Xc, Yc)[0, 1])
        Xr = df.groupby('alpha')[x].rank().to_numpy(); Yr = df.groupby('alpha')[y].rank().to_numpy()
        rho_w = float(np.corrcoef(Xr - 4.5, Yr - 4.5)[0, 1])
        groups = [np.flatnonzero(df.alpha.to_numpy() == a) for _, a in ALPHAS]
        perm_r, perm_rho = [], []
        for _ in range(20000):
            Xp, Xrp = Xc.copy(), Xr.copy()
            for g in groups:
                o = rng.permutation(g)
                Xp[g], Xrp[g] = Xc[o], Xr[o]
            perm_r.append(np.corrcoef(Xp, Yc)[0, 1]); perm_rho.append(np.corrcoef(Xrp - 4.5, Yr - 4.5)[0, 1])
        crow.append({'x': x, 'y': y, 'scope': 'pooled within-alpha (alpha-demeaned / within-alpha ranks)', 'n': 24,
                     'pearson_r': r_w, 'pearson_p': float((np.sum(np.abs(perm_r) >= abs(r_w) - 1e-12) + 1) / 20001),
                     'spearman_rho': rho_w,
                     'spearman_p': float((np.sum(np.abs(perm_rho) >= abs(rho_w) - 1e-12) + 1) / 20001),
                     'note': note + '; p from 20000 within-alpha permutations (two-sided)'})
        # OLS y ~ x + alpha fixed effects
        D = np.column_stack([X] + [(df.alpha == a).to_numpy(float) for _, a in ALPHAS])
        beta, *_ = np.linalg.lstsq(D, Y, rcond=None)
        res = Y - D @ beta
        dof = len(Y) - D.shape[1]
        cov = (res @ res / dof) * np.linalg.inv(D.T @ D)
        tval = beta[0] / np.sqrt(cov[0, 0])
        b0 = np.polyfit(X, Y, 1)[0]
        ss_tot = ((Y - Y.mean()) ** 2).sum()
        eta_y = 1 - ((Y - df.groupby('alpha')[y].transform('mean')) ** 2).sum() / ss_tot
        eta_x = 1 - ((X - df.groupby('alpha')[x].transform('mean')) ** 2).sum() / ((X - X.mean()) ** 2).sum()
        crow.append({'x': x, 'y': y, 'scope': 'OLS slope: unadjusted vs alpha fixed effects', 'n': 24,
                     'pearson_r': np.nan, 'pearson_p': float(2 * stats.t.sf(abs(tval), dof)),
                     'spearman_rho': np.nan, 'spearman_p': np.nan,
                     'note': f'slope_unadjusted={b0:.6g}; slope_alphaFE={beta[0]:.6g} (SE {np.sqrt(cov[0, 0]):.3g}, '
                             f'p in pearson_p column); eta2_alpha(x)={eta_x:.3f}; eta2_alpha(y)={eta_y:.3f}'})
    # ---------------- sensitivity: competing heterogeneity index, and sub-windows of rounds 1-20
    def corr_rows(X, Y, x, y, scope, note):
        out = []
        for sc, m in [(scope + ' | all_24_cells', np.ones(len(X), bool))] + \
                     [(scope + f' | within alpha={a}', df.alpha.to_numpy() == a) for _, a in ALPHAS]:
            pr, pp = stats.pearsonr(X[m], Y[m]); sr, sp = stats.spearmanr(X[m], Y[m])
            out.append({'x': x, 'y': y, 'scope': sc, 'n': int(m.sum()), 'pearson_r': pr, 'pearson_p': pp,
                        'spearman_rho': sr, 'spearman_p': sp, 'note': note})
        return out
    crow += corr_rows(df['weighted_sd_client_prev'].to_numpy(), df['citl_pre_prob'].to_numpy(),
                      'weighted_sd_client_prev', 'citl_pre_prob', 'SENSITIVITY competing heterogeneity index',
                      'probability-scale SD of client prevalence (not a logit-averaging quantity)')
    PR = pd.concat(per_round_all, ignore_index=True)
    PR.to_csv(OUT / 'jensen_gap_per_round_rounds1-20.csv', index=False, float_format='%.10g')
    win_rows = []
    for wname, (lo, hi) in {'rounds 1-10': (1, 10), 'rounds 11-20': (11, 20), 'round 20 only': (20, 20),
                            'rounds 1-20': (1, 20)}.items():
        W = PR[(PR['round'] >= lo) & (PR['round'] <= hi)].groupby(['alpha', 'seed'], sort=False).mean(numeric_only=True)
        W = W.reindex(pd.MultiIndex.from_frame(df[['alpha', 'seed']]))
        crow += corr_rows(-W['delta_j'].to_numpy(), W['citl'].to_numpy(), 'g_a_logodds', 'citl_prob',
                          f'SENSITIVITY window {wname}', 'mixed scale; window sensitivity')
        ratio = W['delta_req'] / W['delta_j']
        win_rows.append({'window': wname, 'mean_citl': W['citl'].mean(), 'mean_citl_after_j': W['citl_after_j'].mean(),
                         'mean_ratio_delta_req_over_delta_j': ratio.mean(), 'min_ratio': ratio.min(),
                         'max_ratio': ratio.max(), 'n_cells_j_overcorrects': int((W['citl_after_j'] > 0).sum())})
    pd.DataFrame(win_rows).to_csv(OUT / 'jensen_gap_window_sensitivity.csv', index=False, float_format='%.6g')
    pd.DataFrame(crow).to_csv(OUT / 'jensen_gap_correlation_results.csv', index=False, float_format='%.6g')

    # agreement of the log-odds quantities (Jensen predicts delta_req ~= delta_j, slope 1)
    sl = stats.linregress(df['delta_j_logodds'], df['delta_req_pre_logodds'])
    agreement = {'slope_delta_req_on_delta_j': sl.slope, 'intercept': sl.intercept, 'r2': sl.rvalue ** 2,
                 'mean_ratio_delta_req_over_delta_j': float(df['ratio_delta_req_over_delta_j'].mean()),
                 'n_cells_ratio_in_0.5_to_1.5': int(df['ratio_delta_req_over_delta_j'].between(0.5, 1.5).sum()),
                 'n_cells_citl_after_j_closer_to_0': int((df['citl_after_j_pre_prob'].abs() < df['citl_pre_prob'].abs()).sum()),
                 'n_cells_j_overcorrects_to_positive': int((df['citl_after_j_pre_prob'] > 0).sum()),
                 'max_abs_lin_vs_exact_prob_transform': float(np.max(np.abs(df['lin_jensen_implied_offset_prob'] - df['jensen_implied_offset_prob'])))}
    (OUT / 'audit_checks_and_provenance.json').write_text(json.dumps({
        'checks_total': len(checks), 'checks_failed': sum(c.startswith('FAIL') for c in checks),
        'checks': checks, 'missing': missing, 'agreement_logodds': agreement,
        'inputs_sha256': manifest, 'python_numpy_scipy_pandas': [np.__version__, stats.__name__, pd.__version__]},
        indent=1, default=float), encoding='utf-8')

    make_figure(df)
    print(f'checks: {len(checks)} total, {sum(c.startswith("FAIL") for c in checks)} failed; missing: {len(missing)}')
    print(json.dumps(agreement, indent=1, default=float))


def make_figure(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, ink2, grid, surf = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    style = {0.2: ('#2a78d6', 'o', 'α = 0.2'), 0.5: ('#eb6834', 's', 'α = 0.5'), 1.0: ('#1baf7a', '^', 'α = 1')}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=surf)
    panels = [('g_a_logodds', 'citl_pre_prob', 'g_a  (log-odds; counts only)', 'Control CITL, rounds 1–20  (probability)',
               'A. Comparison under audit (mixed scales)'),
              ('delta_j_logodds', 'delta_req_pre_logodds', 'δ_j = −g_a  (predicted intercept shift, log-odds)',
               'Required shift to zero CITL, rounds 1–20  (log-odds)', 'B. Like-for-like log-odds check (dashed: y = x)')]
    for ax, (x, y, xl, yl, title) in zip(axes, panels):
        ax.set_facecolor(surf)
        for a, (c, m, lab) in style.items():
            sub = df[df.alpha == a]
            ax.scatter(sub[x], sub[y], s=64, c=c, marker=m, edgecolors=surf, linewidths=2, label=lab, zorder=3)
        r, _ = stats.pearsonr(df[x], df[y]); rho, _ = stats.spearmanr(df[x], df[y])
        ax.text(0.02, 0.97, f'all 24 cells: Pearson r = {r:+.2f}, Spearman ρ = {rho:+.2f}', transform=ax.transAxes,
                va='top', fontsize=9, color=ink2)
        if y == 'delta_req_pre_logodds':
            lo = min(df[x].min(), df[y].min()) - 0.05; hi = max(df[x].max(), df[y].max()) + 0.05
            ax.plot([lo, hi], [lo, hi], ls='--', lw=1.2, color=ink2, zorder=1)
        ax.axhline(0, lw=0.8, color=ink2, zorder=1)
        ax.grid(True, color=grid, lw=0.8, zorder=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=9)
        ax.set_xlabel(xl, color=ink, fontsize=10); ax.set_ylabel(yl, color=ink, fontsize=10)
        ax.set_title(title, color=ink, fontsize=11, loc='left')
        ax.legend(frameon=False, fontsize=9, loc='lower right', labelcolor=ink)
    fig.suptitle('Jensen-gap diagnostic vs pre-outage control offset — 24 confirmatory cells (8 seeds × 3 α); post-hoc',
                 color=ink, fontsize=11.5, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(OUT / 'jensen_gap_scatterplot.png', dpi=200, facecolor=surf)


if __name__ == '__main__':
    main()
