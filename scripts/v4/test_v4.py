"""Pre-freeze tests for the v4 code, on synthetic data only. Never reads real data (no X/y of BRFSS, no E, no test split).
  python -I test_v4.py <scratch> [--no-smoke]
 1. recalibrators.py is byte-identical to v3's; the v3 recalibrator tests, re-run against the v4 copy.
 2. statistics / Holm / H7-H8 rules (incl. H8 not evaluable -> p = 1 in Holm).
 3. core_v4.analyze_run reproduces v3/analyze_C1.analyze_run (offsets, Q = LA-RAW, N = LA-FIR) on synthetic logits.
 4. synthetic_D1: lambda = 1 -> P(y | x) identical across clients (per-client logistic fits on large samples: same
    slope and intercept within sampling error); realised prevalence log-odds shifts = d_k, and lambda d_k from tilting
    alone; lambda = 0 -> p(x | y) identical across clients (class-conditional means and covariances). Seeds 7001-7003.
 5. subgroups_v4 decoding against the raw synthetic variables; grouping rules; D2 hold-out; tau; D4 dm by hand.
 6. copied training code identical to v3/train_C1.py; train_D2.py --smoke-test (2 rounds) on a synthetic tree.
"""
import ast
import importlib.util
import inspect
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
RES = []


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ok(cond, msg):
    RES.append((bool(cond), msg))
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)


core = load('core_v4', HERE / 'core_v4.py')
rc = core.rc
D1 = load('synthetic_D1', HERE / 'synthetic_D1.py')
sg = load('subgroups_v4', HERE / 'subgroups_v4.py')
mp = load('make_v4_covariate_partition', HERE / 'make_v4_covariate_partition.py')
hv = load('holm_v4', HERE / 'holm_v4.py')
an2 = load('analyze_D2', HERE / 'analyze_D2.py')
d4 = load('analyze_D4_outage', HERE / 'analyze_D4_outage.py')
dr = load('dryrun_v4', HERE / 'dryrun_v4.py')


class SumOnly:
    def __init__(self, client):
        self.count_sums = client.count_sums
        self.shift_sums = client.shift_sums
        self.platt_grad_hess = client.platt_grad_hess
        self.temp_score = client.temp_score


def synth(seed, n_clients=10, scale=1.0):                    # verbatim from v3/test_v3.py
    g = np.random.default_rng(seed)
    sizes = g.integers(150, 4000, n_clients)
    zs, ys = [], []
    for k, n in enumerate(sizes):
        z = g.normal(-1.7 + 0.4 * g.normal(), 1.1, n) * scale
        y = (g.random(n) < rc.sigmoid(0.8 * z + 0.25 + 0.3 * g.normal())).astype(float)
        zs.append(z); ys.append(y)
    return zs, ys


# ============================================================== 1. recalibrators (v3 tests on the v4 copy)
def test_recalibrators():
    import statsmodels.api as sm
    from scipy.optimize import brentq
    ok(core.sha256(HERE / 'recalibrators.py') == core.sha256(BRFSS / 'v3' / 'recalibrators.py'),
       'v4/recalibrators.py is byte-identical to v3/recalibrators.py')
    worst = {}
    upd = lambda k, v: worst.__setitem__(k, max(worst.get(k, 0), v))
    for seed in range(5):
        zs, ys = synth(100 + seed)
        z, y = np.concatenate(zs), np.concatenate(ys)
        fed = [SumOnly(rc.Client(a, b)) for a, b in zip(zs, ys)]
        one = [SumOnly(rc.Client(z, y))]
        fir = rc.fit_fir(fed)
        glm = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=z).fit(tol=1e-14, maxiter=200)
        upd('FIR vs pooled GLM intercept-only MLE', abs(fir['delta'] - float(glm.params[0])))
        upd('FIR vs pooled brentq root', abs(fir['delta'] - rc.pooled_fir(z, y)))
        upd('FIR federated vs single-client', abs(fir['delta'] - rc.fit_fir(one)['delta']))
        upd('FIR residual |mean p - mean y|', abs(rc.sigmoid(z + fir['delta']).mean() - y.mean()))
        fps = rc.fit_fps(fed)
        a_ref, b_ref = rc.pooled_logreg(z, y)
        upd('FPS (a, b) vs pooled statsmodels Logit', max(abs(fps['a'] - a_ref), abs(fps['b'] - b_ref)))
        f1 = rc.fit_fps(one)
        upd('FPS federated vs single-client', max(abs(fps['a'] - f1['a']), abs(fps['b'] - f1['b'])))
        fts = rc.fit_fts(fed)
        u = float(sm.Logit(y, z.reshape(-1, 1)).fit(method='newton', tol=1e-14, maxiter=200, disp=0).params[0])
        upd('FTS T vs pooled 1/slope (no-intercept Logit)', abs(fts['T'] - 1 / u))
        upd('FTS T vs pooled bounded NLL minimisation', abs(fts['T'] - rc.pooled_temperature(z, y)))
        upd('FTS federated vs single-client', abs(fts['T'] - rc.fit_fts(one)['T']))
        target = 0.1513
        mmt = rc.fit_mmt([SumOnly(rc.Client(a)) for a in zs], target)
        ref = brentq(lambda d: rc.sigmoid(z + d).mean() - target, -5, 5, xtol=1e-15, rtol=1e-15)
        upd('MMT vs pooled brentq root', abs(mmt['delta'] - ref))
        upd('MMT federated vs single-client', abs(mmt['delta'] - rc.fit_mmt([SumOnly(rc.Client(z))], target)['delta']))
    for k, v in worst.items():
        tol = 1e-6 if 'bounded NLL minimisation' in k else 1e-8
        ok(v < tol, f'{k}: max abs difference over 5 synthetic data sets = {v:.2e} (< {tol:g})')
    n, pos = [100, 300, 50], [10, 90, 40]
    m_hand = (100 / 450) * math.log(1 / 9) + (300 / 450) * math.log(3 / 7) + (50 / 450) * math.log(4)
    ga_hand = m_hand - math.log((140 / 450) / (310 / 450))
    ok(abs(rc.la_delta(n, pos) + ga_hand) < 1e-14 and abs(-ga_hand - 0.104174787) < 5e-9, 'LA = -g_a on the v3 toy partition (+0.104174787)')


# ============================================================== 2. statistics, Holm, H7/H8
def test_stats():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    ok(abs(core.exact_signflip_p(x) - 2 / 256) < 1e-15 and core.exact_signflip_p(-np.arange(1, 21) / 100.0) == 2 / 2 ** 20,
       'sign-flip: n = 8 same sign p = 2/256; n = 20 same sign p = 2/2^20')
    m, sd, lo, hi = core.t_interval(np.arange(20.0))
    ok(abs((hi - m) - 2.093024054 * sd / math.sqrt(20)) < 1e-12, 't-interval uses t_0.975,19 = 2.093024054')
    g = np.random.default_rng(5)
    Qc, Mc = 0.004 + 0.002 * g.normal(size=20), 0.003 + 0.002 * g.normal(size=20)
    h7, h8 = an2.hypotheses(Qc, Mc)
    ok(h7['unadjusted_criteria'] == {'mean_gt_0': True, 't_lo_gt_0': True} and h8['evaluable'] and h7['n'] == 20
       and h7['signflip_p'] == core.exact_signflip_p(Qc), 'H7/H8: success criteria mean > 0 and t-interval lower limit > 0; p on Q_c / M_c')
    res, row = hv.decide({'H7_primary_EVAL': h7, 'H8_primary_EVAL': h8})
    ok(res['H7']['final_status'] == 'met' and res['H8']['final_status'] == 'met' and row == 'H7 and H8 met',
       f'Holm: both clearly positive -> "{row}"')
    h7n, h8n = an2.hypotheses(-Qc, Mc)
    res, row = hv.decide({'H7_primary_EVAL': h7n, 'H8_primary_EVAL': h8n})
    ok(res['H7']['final_status'] == 'not met' and row == 'H7 not met', 'Holm: H7 in the wrong direction -> "H7 not met" (two-sided p small but mean < 0)')
    h7f, h8f = an2.hypotheses(Qc, np.where(np.arange(20) == 3, np.nan, Mc), n_mmt_failed_fits=20, n_mmt_failed_runs=1)
    res, row = hv.decide({'H7_primary_EVAL': h7f, 'H8_primary_EVAL': h8f})
    ok(h8f['evaluable'] is False and res['H8']['final_status'] == 'not met (not evaluable)' and res['H8']['p_used_in_holm'] == 1.0
       and abs(res['H7']['p_holm'] - min(1, 2 * h7f['signflip_p'])) < 1e-15 and 'H8 not evaluable' in row,
       f'Holm: MMT failure -> H8 not evaluable, p = 1 in Holm, H7 adjusted as one of two ("{row}")')
    r = hv.holm({'a': 0.03, 'b': 0.03})
    ok(r['a'][0] == 1 and abs(r['b'][2] - 0.06) < 1e-15, 'Holm ties resolved in protocol order, running maximum')


# ============================================================== 3. core_v4.analyze_run vs v3 analyze_C1.analyze_run
def test_analyze_run_vs_v3():
    an3 = load('analyze_C1_v3_readonly', BRFSS / 'v3' / 'analyze_C1.py')
    g = np.random.default_rng(11)
    ncal = [g.integers(60, 200) for _ in range(10)]
    ntr = [g.integers(500, 2000) for _ in range(10)]
    co, to = np.cumsum([0] + ncal), np.cumsum([0] + ntr)
    L = {'cal': g.normal(-1.7, 1.0, (20, co[-1])), 'train': g.normal(-1.7, 1.0, (20, to[-1])),
         'E': g.normal(-1.6, 1.1, (20, 3000)), 'EVAL': g.normal(-1.65, 1.1, (20, 1500)), 'cal_offsets': co, 'train_offsets': to}
    y_cal = (g.random(co[-1]) < rc.sigmoid(L['cal'][0] + 0.2)).astype(float)
    sub_pos = {'cal5': [np.arange(0, n, 2) for n in ncal], 'cal1': [np.arange(0, n, 10) for n in ncal]}
    tn = [int(x) for x in ntr]
    tp = [int(g.integers(20, n // 3)) for n in tn]
    es = {'E': (g.random(3000) < 0.15).astype(float), 'EVAL': (g.random(1500) < 0.15).astype(float)}
    r3 = an3.analyze_run(L, y_cal, sub_pos, tn, tp, es)
    r4 = core.analyze_run(L, y_cal, sub_pos, tn, tp, es)
    dmax = 0.0
    for s in es:
        for m in core.METHODS:
            for q in ('offset', 'abs_offset', 'ece', 'brier', 'cal_slope', 'auroc', 'nb_0.20'):
                a, b = r3['window'][s][(m, q)], r4['window'][s][(m, q)]
                dmax = max(dmax, 0.0 if (np.isnan(a) and np.isnan(b)) else abs(a - b))
        dmax = max(dmax, abs(r3['window'][s][('H5', 'Q')] - r4['window'][s][('LA-RAW', 'paired')]),
                   abs(r3['window'][s][('H6', 'N')] - r4['window'][s][('LA-FIR', 'paired')]))
    ok(dmax == 0.0, f'core_v4.analyze_run equals v3 analyze_C1.analyze_run on all shared window quantities (max |diff| {dmax:.1e}); '
                    'LA-RAW = v3 Q, LA-FIR = v3 N')
    z = L['EVAL'][0]
    ok(abs(rc.sigmoid(z + core.delta_req(z, es['EVAL'])).mean() - es['EVAL'].mean()) < 1e-10, 'delta_req brings the mean prediction to the prevalence')


# ============================================================== 4. synthetic_D1 exactness
def per_client_fit_z(X, y, beta, b0):
    import statsmodels.api as sm
    r = sm.Logit(y, np.column_stack([X, np.ones(len(X))])).fit(method='newton', tol=1e-12, maxiter=100, disp=0)
    return (r.params - np.append(beta, b0)) / r.bse


def test_D1():
    T = (7001, 7002, 7003)
    ok(not set(T) & set(D1.SEEDS), 'D1 tests use seeds 7001-7003 (outside 9001-9050)')
    n, d, pi0 = D1.design(7001)
    w = n / n.sum()
    ok(abs((w * d).sum()) < 1e-12 and abs(math.sqrt((w * d ** 2).sum()) - 1) < 1e-12
       and abs((w * rc.sigmoid(math.log(pi0 / (1 - pi0)) + d)).sum() - 0.15) < 1e-12,
       f'design: d_k weighted mean 0, weighted SD (tau) 1, population prevalence 0.15 (pi0 = {pi0:.4f})')
    beta = D1.BETA
    for lam in (1.0, 0.0, 0.5):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([7002, int(lam * 4)])))
        zmax, shifts, tilt = 0.0, [], []
        b0 = D1.beta0(pi0)
        for k in range(10):
            gam, s, p1 = D1.client_params(d[k], lam, pi0)
            X, y = D1.sample_client(g, 150_000, gam, p1)
            zz = per_client_fit_z(X, y, beta, b0 + s)          # P(y | x): slope beta, intercept beta0 + s_k
            zmax = max(zmax, float(np.max(np.abs(zz))))
            ybar = y.mean()
            se = 1 / math.sqrt(len(y) * ybar * (1 - ybar))
            shifts.append((math.log(ybar / (1 - ybar)) - math.log(pi0 / (1 - pi0)) - d[k]) / se)
            # tilting alone (s = 0): prevalence log-odds shift lambda * d_k
            pt = 1 / (1 + math.exp(-(math.log(pi0 / (1 - pi0)) + gam @ beta)))
            Xt, yt = D1.sample_client(g, 150_000, gam, pt)
            yb = yt.mean()
            tilt.append((math.log(yb / (1 - yb)) - math.log(pi0 / (1 - pi0)) - lam * d[k]) / (1 / math.sqrt(len(yt) * yb * (1 - yb))))
        lab = {1.0: 'lambda = 1 (pure covariate shift): slope and intercept identical across clients (= true beta, beta0)',
               0.0: 'lambda = 0 (pure label shift): slope identical, intercept beta0 + d_k',
               0.5: 'lambda = 0.5: slope identical, intercept beta0 + 0.5 d_k'}[lam]
        ok(zmax < 4.5, f'{lab}; per-client logistic fits on 150,000 rows, max |z| vs truth = {zmax:.2f} (< 4.5; 50 parameters)')
        ok(max(abs(x) for x in shifts) < 4.0 and max(abs(x) for x in tilt) < 4.0,
           f'lambda = {lam}: realised prevalence log-odds shift = d_k (max |z| {max(abs(x) for x in shifts):.2f}) and '
           f'tilting alone = lambda d_k (max |z| {max(abs(x) for x in tilt):.2f})')
    # lambda = 0: p(x | y) identical across clients
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([7003, 0])))
    zm, cm = 0.0, 0.0
    for k in range(10):
        gam, s, p1 = D1.client_params(d[k], 0.0, pi0)
        ok_g = np.allclose(gam, 0)
        X, y = D1.sample_client(g, 150_000, gam, p1)
        for cls, mu in ((0, D1.MU0), (1, D1.mu1())):
            Xc = X[y == cls]
            zm = max(zm, float(np.max(np.abs((Xc.mean(0) - mu) * math.sqrt(len(Xc))))))
            cm = max(cm, float(np.max(np.abs(np.cov(Xc.T) - np.eye(4)) * math.sqrt(len(Xc) / 2))))
    ok(ok_g and zm < 4.5 and cm < 5.0, f'lambda = 0: p(x | y) identical across clients - class means = mu_y (max |z| {zm:.2f}) '
                                       f'and covariances = I (max scaled deviation {cm:.2f})')
    import statsmodels.api as sm
    gg = np.random.default_rng(3)
    X, y = D1.sample_client(gg, 20000, np.zeros(4), 0.2)
    th, conv, it = D1.newton_logreg(X, y)
    ref = sm.Logit(y, np.column_stack([X, np.ones(len(X))])).fit(method='newton', tol=1e-14, maxiter=100, disp=0).params
    ok(conv and np.max(np.abs(th - ref)) < 1e-9, f'Newton local fit equals statsmodels (max |diff| {np.max(np.abs(th - ref)):.1e}, {it} steps)')
    r = D1.one_setting(7001, 4, 1.0, size_scale=0.1, n_eval=20000)
    ok(not r['failed_local_fit'] and not r['failed_fits'] and abs(r['tau_population'] - 1) < 1e-12,
       f'one_setting runs (lambda 1, 1/10 size): offsets RAW {r["offset_RAW"]:+.4f}, LA {r["offset_LA"]:+.4f}, '
       f'MMT {r["offset_MMT"]:+.4f}, FIR {r["offset_FIR"]:+.4f} (synthetic test values, not results)')


# ============================================================== 5. decoding, groups, hold-out, tau, D4
def test_decode_groups(scratch):
    import pandas as pd
    import joblib
    g = np.random.default_rng(9)
    df, y = dr.raw_sample(g, 6000)
    pre = dr.fit_preprocessor(df)
    d = scratch / 'decode'
    d.mkdir()
    joblib.dump(pre, d / 'pre.joblib')
    (d / 'meta.json').write_text(json.dumps({'numeric_features': dr.NUMERIC, 'categorical_features': dr.CATEGORICAL,
                                             'feature_names': pre.get_feature_names_out().tolist()}))
    X = np.asarray(pre.transform(df[dr.NUMERIC + dr.CATEGORICAL]), dtype=np.float32)
    dec = sg.Decoder(d / 'pre.joblib', d / 'meta.json')
    bmi = df['_BMI5'].to_numpy()
    bmi_imp = np.where(np.isnan(bmi), np.nanmedian(bmi), bmi)
    inc = df['INCOME3'].astype(float).to_numpy()
    mode = int(pd.Series(df['INCOME3'].dropna()).astype(int).mode().iloc[0])
    ok(np.array_equal(dec.age(X), df['_AGE80'].to_numpy().astype(int))
       and np.max(np.abs(dec.bmi(X) - np.round(bmi_imp * 100) / 100)) < 1e-9
       and np.array_equal(dec.sex(X), df['SEXVAR'].astype(int).to_numpy())
       and np.array_equal(dec.income(X), np.where(np.isnan(inc), mode, inc).astype(int)),
       'decoder: age, BMI (median-imputed), sex and income (mode-imputed) from the 38 features equal the raw variables')
    ok(sg.contiguous_groups(np.repeat([1, 2, 3, 4, 5, 6], [10, 10, 10, 10, 10, 10]), 3) == [(1, 2), (3, 4), (5, 6)]
       and sg.contiguous_groups(np.repeat([1, 2, 3], [5, 90, 5]), 3) == [(1, 1), (2, 2), (3, 3)],
       'contiguous_groups: minimax rule on toy counts')
    yy = (g.random(5000) < 0.15).astype(np.int64)
    clients = np.array_split(g.permutation(5000), 10)
    tr, cal, c5, c1 = mp.holdout_split(clients, yy, 502)
    mp.check_cell(clients, (tr, cal, c5, c1), yy, 5000)
    v3mp = load('make_v3_partitions_readonly', BRFSS / 'v3' / 'make_v3_partitions.py')
    tr3, cal3, _, _ = v3mp.holdout_split(clients, yy, '0.5', 312)
    tr4, cal4, _, _ = mp.holdout_split(clients, yy, 312, code=5)
    ok(all(np.array_equal(a, b) for a, b in zip(cal3, cal4)) and all(np.array_equal(a, b) for a, b in zip(tr3, tr4)),
       'D2 hold-out = the v3 rule (identical to v3 holdout_split for the same key)')
    ok(abs(mp.tau([100, 300], [10, 90]) - math.sqrt(0.25 * 0.75) * abs(math.log(1 / 9) - math.log(3 / 7))) < 1e-12,
       'tau: size-weighted SD of client log-odds prevalence (hand value, two clients)')
    n, p = [100, 300, 50, 400], [0.1, 0.3, 0.8, 0.05]
    allm = sum(nn / 850 * math.log(pp / (1 - pp)) for nn, pp in zip(n, p))
    pres = sum(nn / 450 * math.log(pp / (1 - pp)) for nn, pp in zip(n[:3], p[:3]))
    ok(abs(d4.m_of(n, p, [0, 1, 2]) - d4.m_of(n, p, [0, 1, 2, 3]) - (pres - allm)) < 1e-14, 'D4: dm = m(S_present) - m(All) by hand')
    dm = np.linspace(-0.5, 0.5, 24) + 0.01
    s_opp, s_same = d4.stats(dm, -0.8 * dm), d4.stats(dm, 0.8 * dm)
    mixed = -0.8 * dm.copy(); mixed[:5] *= -1
    s_mix = d4.stats(dm, mixed)
    ok(s_opp['n_cells_opposite_sign'] == 24 and s_same['n_cells_opposite_sign'] == 0 and s_mix['n_cells_opposite_sign'] == 19
       and abs(s_opp['ols_slope'] + 0.8) < 1e-12,
       'D4 rule (v4.1): counts cells with delta a1 opposite in sign to dm (24 / 0 / 19 of 24; 19 would fail the >= 20 rule)')
    ok(sg.group_labels({'age3': [(18, 44), (45, 64), (65, 80)], 'age5': [(18, 36)], 'income3': [(1, 6), (7, 7), (8, 11)],
                        'income_imputed_code': 7})['income3']
       == {0: '<$50k (codes 1-6)', 1: '$50-75k (code 7) or missing', 2: '>=$75k (codes 8-11)'},
       'income labels for the real-data rule: "<$50k", "$50-75k (code 7) or missing", ">=$75k" (clarification 3)')
    root = scratch / 'ro'
    ok(all(core.is_read_only(root, root / d / 'x') for d in ('results_v2', 'results_v3', 'results_validation',
                                                             'results_centralized_A3', 'results_alpha_confirm', 'gc2_logs_a1',
                                                             'gr12_absolute_calibration_2026-11-01', 'amendment_A2_random4_2026-10-31'))
       and not core.is_read_only(root, root / 'results_v4' / 'D2') and not core.is_read_only(root, root / 'v4'),
       'read-only list (v4.1 Section 10) includes gr*/ and amendment*/; results_v4/ is writable')
    import inspect as _insp
    cp = load('check_proposition', BRFSS / 'check_proposition.py')
    ok(core.sha256(BRFSS / 'check_proposition.py') == core.CHECK_PROPOSITION_SHA256, 'check_proposition.py SHA-256 equals protocol v4.1 Section 3')
    gg = np.random.default_rng(21)
    X, y = D1.sample_client(gg, 30000, np.zeros(4), 0.15)
    th_cp = cp.fit_lr(X, y.astype(float))
    th_v4, conv, _ = D1.newton_logreg(X, y)
    n1 = D1.design(7001)[0]
    ok(conv and np.max(np.abs(th_cp - th_v4)) < 1e-12 and D1.NEWTON_TOL == 1e-12 and n1.max() < 80000 and n1.min() >= 20000,
       f'D1 Newton fit equals check_proposition.fit_lr (max |diff| {np.max(np.abs(th_cp - th_v4)):.1e}); same stopping rule; '
       'sizes within 20,000-79,999')


# ============================================================== 6. copied code and smoke test
def body(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    f = tree.body[0]
    b = f.body[1:] if (f.body and isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant)) else f.body
    return ast.dump(ast.Module(body=b, type_ignores=[]))


def test_copied_code(scratch, smoke):
    sys.path.insert(0, str(BRFSS.parents[1]))
    t3 = load('train_C1_readonly', BRFSS / 'v3' / 'train_C1.py')
    t4 = load('train_D2', HERE / 'train_D2.py')
    same = all(body(getattr(t3, f)) == body(getattr(t4, f)) for f in ('mix_seed', 'aggregate', 'predict_logits', 'local_train'))
    ok(same, 'train_D2.py: mix_seed, aggregate, predict_logits and local_train bodies identical to v3/train_C1.py')
    if not smoke:
        return
    root = scratch / 'smoke' / 'brfss_2025'
    root.mkdir(parents=True)
    dr.build_world(root, None)
    r = subprocess.run([sys.executable, '-I', str(HERE / 'make_v4_covariate_partition.py'), '--dry-run', str(root)],
                       capture_output=True, text=True)
    ok(r.returncode == 0, f'make_v4_covariate_partition.py on the synthetic tree: exit {r.returncode}')
    r = subprocess.run([sys.executable, '-I', str(HERE / 'train_D2.py'), '--seed', '502', '--threads', '1', '--smoke-test',
                        '--dry-run', str(root)], capture_output=True, text=True)
    rd = root / 'results_v4' / 'D2' / 'runs' / 'seed_502'
    good = r.returncode == 0 and (rd / 'round_logits.npz').exists()
    if good:
        with np.load(rd / 'round_logits.npz') as z:
            keys, shp = set(z.files), z['logits_train'].shape
        cfg = json.loads((rd / 'config.json').read_text())
        good = ('logits_val' not in keys and shp[0] == 2 and cfg['smoke_test'] and cfg['inputs_unchanged']
                and cfg['val_and_E_loaded'] is False and sum(cfg['client_sizes']) == dr.N_TR)
    ok(good, f'train_D2.py --smoke-test (2 rounds, real MLP training on SYNTHETIC data): exit {r.returncode}; logits on '
             'calibration sets and training portions only; inputs unchanged')
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
    r2 = subprocess.run([sys.executable, '-I', str(HERE / 'train_D2.py'), '--seed', '502', '--smoke-test', '--dry-run', str(root)],
                        capture_output=True, text=True)
    ok(r2.returncode == 2 and 'REFUSED' in r2.stdout, 'train_D2.py refuses an existing run dir')


def main():
    scratch = Path(sys.argv[1]).resolve()
    if scratch.exists() or BRFSS in scratch.parents:
        print('REFUSED: scratch must be new and outside the project'); return 2
    scratch.mkdir(parents=True)
    test_recalibrators()
    test_stats()
    test_analyze_run_vs_v3()
    test_D1()
    test_decode_groups(scratch)
    test_copied_code(scratch, '--no-smoke' not in sys.argv)
    n_fail = sum(not x for x, _ in RES)
    print(f'\nTEST SUMMARY: {len(RES) - n_fail} PASS, {n_fail} FAIL')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
