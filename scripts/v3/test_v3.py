"""Pre-freeze tests for the v3 code. Never touches E, EVAL, the validation labels or the test split.
Reads only y_train (partition tests) and the v2 partition files (read-only, to confirm the v1 procedure is unchanged).
Usage:  python -I test_v3.py <scratch_dir>      (scratch_dir must be outside results_v3/ and must not exist)
"""
import ast
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
V2 = BRFSS / 'results_v2'
RESULTS = []


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ok(cond, msg):
    RESULTS.append((bool(cond), msg))
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)


rc = load('recalibrators', HERE / 'recalibrators.py')
an = load('analyze_C1', HERE / 'analyze_C1.py')
hv = load('holm_v3', HERE / 'holm_v3.py')
mp = load('make_v3_partitions', HERE / 'make_v3_partitions.py')


class SumOnly:
    """Server-side view of a client: exposes ONLY the sum methods; the arrays are unreachable from the server."""

    def __init__(self, client):
        self.count_sums = client.count_sums
        self.shift_sums = client.shift_sums
        self.platt_grad_hess = client.platt_grad_hess
        self.temp_score = client.temp_score


def synth(seed, n_clients=10, scale=1.0):
    g = np.random.default_rng(seed)
    sizes = g.integers(150, 4000, n_clients)
    zs, ys = [], []
    for k, n in enumerate(sizes):
        z = g.normal(-1.7 + 0.4 * g.normal(), 1.1, n) * scale
        y = (g.random(n) < rc.sigmoid(0.8 * z + 0.25 + 0.3 * g.normal())).astype(float)
        zs.append(z); ys.append(y)
    return zs, ys


# ============================================================== 1. recalibrators
def test_recalibrators():
    import statsmodels.api as sm
    worst = {}
    for seed in range(5):
        zs, ys = synth(100 + seed)
        z, y = np.concatenate(zs), np.concatenate(ys)
        fed = [SumOnly(rc.Client(a, b)) for a, b in zip(zs, ys)]
        one = [SumOnly(rc.Client(z, y))]
        # FIR = pooled intercept-only logistic recalibration with z as offset (MLE)
        fir = rc.fit_fir(fed)
        glm = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=z).fit(tol=1e-14, maxiter=200)
        worst['FIR vs pooled GLM intercept-only MLE'] = max(worst.get('FIR vs pooled GLM intercept-only MLE', 0),
                                                            abs(fir['delta'] - float(glm.params[0])))
        worst['FIR vs pooled brentq root'] = max(worst.get('FIR vs pooled brentq root', 0), abs(fir['delta'] - rc.pooled_fir(z, y)))
        worst['FIR federated vs single-client'] = max(worst.get('FIR federated vs single-client', 0),
                                                      abs(fir['delta'] - rc.fit_fir(one)['delta']))
        worst['FIR residual |mean p - mean y|'] = max(worst.get('FIR residual |mean p - mean y|', 0),
                                                      abs(rc.sigmoid(z + fir['delta']).mean() - y.mean()))
        # FPS = pooled logistic regression of y on (z, 1)
        fps = rc.fit_fps(fed)
        a_ref, b_ref = rc.pooled_logreg(z, y)
        worst['FPS (a, b) vs pooled statsmodels Logit'] = max(worst.get('FPS (a, b) vs pooled statsmodels Logit', 0),
                                                             abs(fps['a'] - a_ref), abs(fps['b'] - b_ref))
        f1 = rc.fit_fps(one)
        worst['FPS federated vs single-client'] = max(worst.get('FPS federated vs single-client', 0),
                                                      abs(fps['a'] - f1['a']), abs(fps['b'] - f1['b']))
        ok(fps['converged'], f'FPS converged (seed {seed}, {fps["iterations"]} Newton steps)')
        # FTS = MLE of T in sigmoid(z / T): equals 1 / slope of a no-intercept pooled logistic regression
        fts = rc.fit_fts(fed)
        u = float(sm.Logit(y, z.reshape(-1, 1)).fit(method='newton', tol=1e-14, maxiter=200, disp=0).params[0])
        worst['FTS T vs pooled 1/slope (no-intercept Logit)'] = max(worst.get('FTS T vs pooled 1/slope (no-intercept Logit)', 0),
                                                                   abs(fts['T'] - 1 / u))
        worst['FTS T vs pooled bounded NLL minimisation'] = max(worst.get('FTS T vs pooled bounded NLL minimisation', 0),
                                                               abs(fts['T'] - rc.pooled_temperature(z, y)))
        worst['FTS federated vs single-client'] = max(worst.get('FTS federated vs single-client', 0),
                                                      abs(fts['T'] - rc.fit_fts(one)['T']))
        # MMT = mean matching on (unlabelled) training rows to the counts-based pi_All
        target = 0.1513
        mmt = rc.fit_mmt([SumOnly(rc.Client(a)) for a in zs], target)
        from scipy.optimize import brentq
        ref = brentq(lambda d: rc.sigmoid(z + d).mean() - target, -5, 5, xtol=1e-15, rtol=1e-15)
        worst['MMT vs pooled brentq root'] = max(worst.get('MMT vs pooled brentq root', 0), abs(mmt['delta'] - ref))
        worst['MMT federated vs single-client'] = max(worst.get('MMT federated vs single-client', 0),
                                                      abs(mmt['delta'] - rc.fit_mmt([SumOnly(rc.Client(z))], target)['delta']))
    for k, v in worst.items():
        # A minimiser can locate an optimum only to ~sqrt(machine eps) (the NLL is flat there), so the bounded-
        # minimisation reference is checked at 1e-6; the exact FTS reference (1 / no-intercept slope) is checked at 1e-8.
        tol = 1e-6 if 'bounded NLL minimisation' in k else 1e-8
        ok(v < tol, f'{k}: max abs difference over 5 synthetic data sets = {v:.2e} (< {tol:g})')

    # LA: -g_a computed by hand on a toy partition
    n, pos = [100, 300, 50], [10, 90, 40]
    #   p = (0.1, 0.3, 0.8); N = 450; pi = 140/450
    #   m = (100/450) ln(0.1/0.9) + (300/450) ln(0.3/0.7) + (50/450) ln(0.8/0.2)
    m_hand = (100 / 450) * math.log(1 / 9) + (300 / 450) * math.log(3 / 7) + (50 / 450) * math.log(4)
    ga_hand = m_hand - math.log((140 / 450) / (310 / 450))
    ok(abs(rc.la_delta(n, pos) - (-ga_hand)) < 1e-14 and abs(-ga_hand - 0.104174787) < 5e-9,
       f'LA = -g_a on toy partition: code {rc.la_delta(n, pos):.10f}, hand {-ga_hand:.10f} (= +0.104174787)')
    ok(abs(rc.la_delta([100], [15])) < 1e-14 and abs(rc.la_delta([100, 300], [15, 45])) < 1e-14,
       'LA = 0 for one client and for equal-prevalence clients')
    ga0 = rc.g_a_all([100, 100], [0, 50])                  # zero positives -> p clipped to 1e-6
    hand0 = 0.5 * math.log(1e-6 / (1 - 1e-6)) + 0.5 * math.log(1.0) - math.log((0.5 * 1e-6 + 0.5 * 0.5) / (1 - (0.5 * 1e-6 + 0.5 * 0.5)))
    ok(abs(ga0 - hand0) < 1e-12, f'g_a clipping at p = 0 matches hand value ({ga0:.6f})')
    ok(abs(rc.pi_all(n, pos) - 140 / 450) < 1e-15, 'pi_All from counts = 140/450')

    # FIR-5 / FIR-1 on nested subsets through the hold-out split
    g = np.random.default_rng(7)
    y_toy = (g.random(5000) < 0.15).astype(np.int64)
    clients = np.array_split(g.permutation(5000), 10)
    tr, cal, c5, c1 = mp.holdout_split(clients, y_toy, '0.5', 302)
    mp.check_cell(clients, (tr, cal, c5, c1), y_toy, 5000)
    strat = all(abs(int(y_toy[cal[c]].sum()) - mp.round_half_up(0.1 * int(y_toy[clients[c]].sum()))) == 0 for c in range(10))
    ok(strat, 'hold-out: calibration positives = round_half_up(10% of client positives) in every client (stratified)')
    tr2, cal2, _, _ = mp.holdout_split(clients, y_toy, '0.5', 302)
    _, cal3, _, _ = mp.holdout_split(clients, y_toy, '0.5', 312)
    ok(all(np.array_equal(a, b) for a, b in zip(cal, cal2)) and not all(np.array_equal(a, b) for a, b in zip(cal, cal3)),
       'hold-out is deterministic per cell and differs between cells')


# ============================================================== 2. sign-flip
def brute_g1a(x):                                         # verbatim from g1a_lib.py / analyze_B2.py
    x = np.asarray(x, float)
    n = len(x)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    perm = np.abs((signs * x).mean(axis=1))
    return float((perm >= abs(x.mean()) - 1e-15).mean())


def mitm(x):                                              # independent meet-in-the-middle enumeration
    x = np.asarray(x, float)
    n = len(x)
    h = n // 2
    def sums(v):
        s = np.zeros(1)
        for xi in v:
            s = np.concatenate([s - xi, s + xi])
        return s
    tot = sums(x[:h])[:, None] + sums(x[h:])[None, :]
    return float((np.abs(tot / n) >= abs(x.mean()) - 1e-15).mean())


def test_signflip():
    g = np.random.default_rng(11)
    cases = [g.normal(-0.01, 0.02, 8) for _ in range(200)] + [np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035]),
             np.array([1, -1, 1, -1, 1, -1, 1, -1.0]), np.zeros(8) + 0.01, np.array([0.3, -0.1, 0.2, -0.2, 0.1, 0.0, -0.3, 0.05])]
    diffs = [abs(an.exact_signflip_p(c) - brute_g1a(c)) for c in cases]
    ok(max(diffs) == 0.0, f'sign-flip n = 8: equals brute force (g1a_lib) exactly in all {len(cases)} cases')
    for n in (12, 16):
        cs = [g.normal(0.0, 1.0, n) + g.normal() * 0.3 for _ in range(20)]
        ok(all(an.exact_signflip_p(c) == brute_g1a(c) for c in cs), f'sign-flip n = {n}: equals brute force in 20 cases')
    cs = [g.normal(0.002, 0.01, 20) for _ in range(5)] + [-np.arange(1, 21) / 100.0]
    ok(all(an.exact_signflip_p(c) == mitm(c) for c in cs), 'sign-flip n = 20: equals independent meet-in-the-middle enumeration (6 cases)')
    ok(an.exact_signflip_p(-np.arange(1, 21) / 100.0) == 2 / 2 ** 20, 'n = 20, all same sign: p = 2 / 2^20 (smallest attainable)')
    t0 = time.perf_counter()
    for c in cs[:5]:
        an.exact_signflip_p(c)
    dt = (time.perf_counter() - t0) / 5
    ok(dt < 10, f'n = 20 runs in {dt:.2f} s per test (2^20 = 1,048,576 assignments)')


# ============================================================== 3. partitions
def test_partitions(scratch):
    out = scratch / 'parts'
    ok(sha256(BRFSS / 'make_alpha_partitions.py') == mp.GEN_SHA256, 'make_alpha_partitions.py SHA-256 equals the value recorded before v2')
    r = subprocess.run([sys.executable, '-I', str(HERE / 'make_v3_partitions.py'), '--out-dir', str(out),
                        '--alphas', '0.2', '1', '--seeds', '202', '272'], capture_output=True, text=True)
    ok(r.returncode == 0, f'make_v3_partitions.py ran in scratch for v2 cells (a0.2, a1) x (202, 272): exit {r.returncode}')
    if r.returncode:
        print(r.stdout, r.stderr); return None
    same = True
    for a in ('0.2', '1'):
        for s in (202, 272):
            new = out / 'dirichlet' / f'a{a}' / f'brfss_client_partitions_seed{s}.npz'
            old = V2 / 'partitions' / f'a{a}' / f'brfss_client_partitions_seed{s}.npz'
            with np.load(new) as A, np.load(old) as B:
                same &= sorted(A.files) == sorted(B.files) and all(np.array_equal(A[k], B[k]) for k in A.files)
            same &= sha256(new) == sha256(old)
    ok(same, 'regenerated Dirichlet partitions equal the v2 files array-for-array and byte-for-byte (procedure unchanged)')
    rec = json.loads((out / 'partition_record.json').read_text())
    with np.load(BRFSS / 'results_validation' / 'brfss_processed.npz') as d:
        y = d['y_train'].astype(np.int64)
    good = True
    for key, cell in rec['cells'].items():
        with np.load(out / cell['dirichlet_file']) as P, np.load(out / cell['holdout_file']) as H:
            clients = [P[f'client_{c}_indices'] for c in range(10)]
            split = ([H[f'client_{c}_{k}_indices'] for c in range(10)] for k in ('train', 'cal', 'cal5', 'cal1'))
            mp.check_cell(clients, tuple(split), y, len(y))
        good &= cell['holdout_sha256'] == sha256(out / cell['holdout_file'])
        for c in cell['clients']:
            good &= c['train_n'] + c['cal_n'] == c['n'] and c['train_pos'] + c['cal_pos'] == c['pos']
            good &= c['cal1_n'] <= c['cal5_n'] <= c['cal_n']
    ok(good, 'hold-out files: cover each client exactly, nested CAL1 in CAL5 in CAL10, record counts and hashes consistent')
    smallest = min((c for cell in rec['cells'].values() for c in cell['clients']), key=lambda c: c['n'])
    print(f'     smallest client in these cells: n={smallest["n"]} pos={smallest["pos"]} -> cal {smallest["cal_n"]}/{smallest["cal_pos"]}, '
          f'cal5 {smallest["cal5_n"]}/{smallest["cal5_pos"]}, cal1 {smallest["cal1_n"]}/{smallest["cal1_pos"]}')
    tot = rec['cells']['a0.2/seed202']['totals']
    print(f'     a0.2 seed 202 totals: {tot}')
    r2 = subprocess.run([sys.executable, '-I', str(HERE / 'make_v3_partitions.py'), '--out-dir', str(out),
                         '--alphas', '0.2', '--seeds', '202'], capture_output=True, text=True)
    ok(r2.returncode == 2 and 'REFUSED' in r2.stdout, 'make_v3_partitions.py refuses to overwrite')
    return out


# ============================================================== 4. analysis and Holm on synthetic data
def test_analysis_synthetic():
    g = np.random.default_rng(5)
    ncl = 10
    tr_n = g.integers(500, 3000, ncl)
    cal_n = (tr_n * 0.11).astype(int)
    tr_pos = (tr_n * g.uniform(0.05, 0.4, ncl)).astype(int)
    R = 3
    base = g.normal(-1.9, 1.0, cal_n.sum())                  # calibration labels informative about z (a > 0)
    zc = (base + 0.05 * g.normal(size=(R, cal_n.sum()))).astype(np.float32)
    yc = (g.random(cal_n.sum()) < rc.sigmoid(base + 0.2)).astype(float)
    zt = g.normal(-1.9, 1.0, (R, tr_n.sum())).astype(np.float32)
    yE = (g.random(6000) < 0.14).astype(float)
    yV = (g.random(3000) < 0.15).astype(float)
    zE = (g.normal(-1.9, 1.0, (R, 6000)) + 0.9 * yE).astype(np.float32)
    zV = (g.normal(-1.9, 1.0, (R, 3000)) + 0.9 * yV).astype(np.float32)
    off = np.cumsum([0] + list(cal_n))
    sub = {k: [np.sort(g.choice(cal_n[c], max(1, int(cal_n[c] * f)), replace=False)) for c in range(ncl)]
           for k, f in (('cal5', 0.5), ('cal1', 0.1))}
    L = {'cal': zc, 'train': zt, 'E': zE, 'EVAL': zV, 'cal_offsets': off, 'train_offsets': np.cumsum([0] + list(tr_n))}
    run = an.analyze_run(L, yc, sub, list(tr_n), list(tr_pos), {'E': yE, 'EVAL': yV})
    dla = rc.la_delta(tr_n, tr_pos)
    i = 1
    raw = rc.sigmoid(zE[i].astype(float)).mean() - yE.mean()
    la = rc.sigmoid(zE[i].astype(float) + dla).mean() - yE.mean()
    ok(abs(run['per_round'][i]['metrics']['E']['RAW']['offset'] - raw) < 1e-15
       and abs(run['per_round'][i]['metrics']['E']['LA']['offset'] - la) < 1e-15, 'analyze_run: RAW and LA offsets equal direct computation')
    dfir = run['per_round'][i]['spec']['FIR'][1]
    ok(abs(rc.sigmoid(zc[i].astype(float) + dfir).mean() - yc.mean()) < 1e-10, 'analyze_run: FIR delta matches the calibration sets (|err| < 1e-10)')
    d5 = run['per_round'][i]['spec']['FIR-5'][1]
    z5 = np.concatenate([zc[i, off[c]:off[c + 1]][sub['cal5'][c]] for c in range(ncl)]).astype(float)
    y5 = np.concatenate([yc[off[c]:off[c + 1]][sub['cal5'][c]] for c in range(ncl)])
    ok(abs(d5 - rc.pooled_fir(z5, y5)) < 1e-8, 'analyze_run: FIR-5 fitted on exactly the CAL5 rows')
    Q = np.mean([abs(pr['metrics']['E']['LA']['offset']) - abs(pr['metrics']['E']['RAW']['offset']) for pr in run['per_round']])
    N = np.mean([abs(pr['metrics']['E']['LA']['offset']) - abs(pr['metrics']['E']['FIR']['offset']) for pr in run['per_round']])
    ok(abs(run['window']['E'][('H5', 'Q')] - Q) < 1e-15 and abs(run['window']['E'][('H6', 'N')] - N) < 1e-15,
       'analyze_run: Q and N equal mean over rounds of |C_LA|-|C_RAW| and |C_LA|-|C_FIR|')
    ok(all(run['window'][s][(m, 'max_abs_auroc_diff_vs_RAW')] < 1e-12 for s in ('E', 'EVAL') for m in an.AUROC_CHECKED),
       'AUROC check: all 7 corrected methods (LA, FIR, FPS, FTS, MMT, FIR-5, FIR-1) leave AUROC unchanged (|diff| < 1e-12)')
    Lneg = dict(L, cal=zc)                                    # labels DEcreasing in z -> Platt slope a < 0
    yneg = (g.random(len(yc)) < rc.sigmoid(-base - 3.6)).astype(float)
    runn = an.analyze_run(Lneg, yneg, sub, list(tr_n), list(tr_pos), {'E': yE})
    a_neg = [pr['spec']['FPS'][1][0] for pr in runn['per_round']]
    ok(any(x < 0 for x in a_neg) and runn['window']['E'][('FPS', 'max_abs_auroc_diff_vs_RAW')] > 0.1,
       f'AUROC check detects a non-monotone FPS (slopes {[round(x, 3) for x in a_neg]} -> |AUROC diff| '
       f'{runn["window"]["E"][("FPS", "max_abs_auroc_diff_vs_RAW")]:.2f})')
    h5x, h6x = an.hypotheses(g.normal(-0.03, 0.01, 20), g.normal(0, 0.002, 20), n_fir_failed_fits=3, n_fir_failed_runs=1)
    res, rows = hv.decide({'H5_primary_E': h5x, 'H6_primary_E': h6x})
    ok(h6x['evaluable'] is False and res['H6']['final_status'] == 'not met (not evaluable)'
       and abs(res['H5']['p_holm'] - min(1, 2 * h5x['signflip_p'])) < 1e-15,
       f'failed-fit rule: FIR failure -> H6 not evaluable / not met; Holm with H6 at p = 1 ({rows["H6"]})')
    fake_runs = {(a, s): {'window': {'E': {('FIR', 'offset'): (np.nan if (a, s) == ('0.5', 312) else 0.001 * s)}}}
                 for a in an.ALPHAS for s in an.SEEDS}
    sv = an.seed_values(fake_runs, 'E', ('FIR', 'offset'))
    ok(np.isnan(sv[an.SEEDS.index(312)]) and np.isfinite(np.delete(sv, an.SEEDS.index(312))).all()
       and an.describe(sv, exclude_nonfinite=True)['n'] == 19 and an.describe(sv, exclude_nonfinite=True)['n_excluded'] == 1,
       'clarification 16: a seed with one failed alpha run is dropped from the seed-level row (n = 19, 1 dropped)')
    d = an.describe(np.array([np.nan] + list(g.normal(0, 1, 19))), exclude_nonfinite=True)
    ok(d['n'] == 19 and d['n_excluded'] == 1 and np.isfinite(d['mean'])
       and an.describe(np.array([np.nan] + [0.1] * 19), with_p=True)['signflip_p'] == '',
       'descriptives exclude NaN (n = 19, 1 excluded); tests never run on incomplete data')
    zt1 = zt[i].astype(float) + run['per_round'][i]['spec']['MMT'][1]
    ok(abs(rc.sigmoid(zt1).mean() - rc.pi_all(tr_n, tr_pos)) < 1e-10, 'analyze_run: MMT matches pi_All on the training rows')
    # metrics against simple direct formulas
    zm = zE[0].astype(float)
    m = an.set_metrics(zm, yE)
    p = rc.sigmoid(zm)
    o = np.argsort(zm, kind='stable')
    bins = np.array_split(o, 10)
    ece = sum(len(b) / len(p) * abs(p[b].mean() - yE[b].mean()) for b in bins)
    t = 0.2
    tp = ((p >= t) & (yE == 1)).sum(); fp = ((p >= t) & (yE == 0)).sum()
    ok(abs(m['ece'] - ece) < 1e-14 and abs(m['brier'] - np.mean((p - yE) ** 2)) < 1e-15
       and abs(m['nb'][0.2] - (tp / len(p) - fp / len(p) * t / (1 - t))) < 1e-15
       and abs(m['top_decile_offset'] - (p[bins[-1]].mean() - yE[bins[-1]].mean())) < 1e-15,
       'set_metrics: ECE, Brier, net benefit, top-decile offset equal direct formulas')
    a_ref, _ = rc.pooled_logreg(zm, yE)
    ok(abs(m['cal_slope'] - a_ref) < 1e-8, 'set_metrics: calibration slope equals pooled logistic slope on logit(p)')
    # hypotheses + Holm
    Qs = g.normal(-0.03, 0.01, 20)
    Ns = g.normal(-0.001, 0.002, 20)
    h5, h6 = an.hypotheses(Qs, Ns)
    ok(h5['signflip_p'] == mitm(Qs) and h6['signflip_p'] == mitm(Ns - 0.005), 'hypotheses: H5 p on Q, H6 p on N - 0.005 (two-sided, 2^20)')
    from scipy import stats
    m_, sd_ = Qs.mean(), Qs.std(ddof=1)
    ok(abs(h5['t_hi'] - (m_ + stats.t.ppf(0.975, 19) * sd_ / math.sqrt(20))) < 1e-9, 't-interval uses t_0.975,19')
    res, rows = hv.decide({'H5_primary_E': h5, 'H6_primary_E': h6})
    ok(res['H5']['p_holm'] == min(1, 2 * min(h5['signflip_p'], h6['signflip_p'])) or res['H5']['holm_rank'] == 2,
       f'Holm m = 2 applied: {rows}')
    fake = {'H5_primary_E': {'signflip_p': 0.04, 'mean': -0.01, 't_hi': -0.001},
            'H6_primary_E': {'signflip_p': 0.01, 'N': {'t_hi': 0.001, 't_lo': -0.003}, 'N_minus_margin': {'mean': -0.004},
                             'margin': 0.005, 'interval_for_N': 'includes 0'}}
    res, rows = hv.decide(fake)
    ok(abs(res['H6']['p_holm'] - 0.02) < 1e-15 and abs(res['H5']['p_holm'] - 0.04) < 1e-15
       and rows == {'H5': 'H5 met', 'H6': 'H6 met, interval for N includes 0'}, 'holm_v3.decide: step-down values and Section 7 rows')
    fake['H5_primary_E']['signflip_p'] = 0.03
    fake['H6_primary_E']['signflip_p'] = 0.03
    res, rows = hv.decide(fake)
    ok(res['H5']['holm_rank'] == 1 and abs(res['H6']['p_holm'] - 0.06) < 1e-15 and rows['H6'] == 'H6 not met',
       'holm_v3.decide: tie in protocol order; adjusted 0.06 -> not met')


# ============================================================== 5. code copied from B2
def strip_doc(fn):
    tree = ast.parse(inspect.getsource(fn))
    f = tree.body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], 'value', None), ast.Constant):
        f.body = f.body[1:]
    return ast.dump(f)


def test_copied_code():
    tb2 = load('train_B2', V2 / 'B2' / 'train_B2.py')
    tc1 = load('train_C1', HERE / 'train_C1.py')
    for name in ('mix_seed', 'local_train', 'aggregate', 'predict_logits'):
        ok(strip_doc(getattr(tb2, name)) == strip_doc(getattr(tc1, name)), f'train_C1.{name} is identical to train_B2.{name} (AST, docstring ignored)')


# ============================================================== 6. smoke test of train_C1.py
def test_smoke(scratch, parts):
    out = scratch / 'smoke_runs'
    cmd = [sys.executable, '-I', str(HERE / 'train_C1.py'), '--alpha', '0.2', '--seed', '202', '--threads', '1',
           '--partition-root', str(parts), '--out-root', str(out), '--smoke-test']
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    ok(r.returncode == 0, f'train_C1.py --smoke-test (a0.2, seed 202 partition regenerated in scratch): exit {r.returncode}, '
                          f'{time.perf_counter() - t0:.0f} s')
    print('     ' + '\n     '.join(r.stdout.strip().splitlines()[-3:]))
    rd = out / 'a0.2' / 'seed_202'
    cfg = json.loads((rd / 'config.json').read_text())
    with np.load(rd / 'round_logits.npz') as z:
        keys = sorted(z.files)
        shapes = {k: z[k].shape for k in z.files}
        nc, nt = len(z['cal_index']), len(z['train_index'])
        fin = np.isfinite(z['logits_cal']).all() and np.isfinite(z['logits_train']).all()
        rounds = z['rounds'].tolist()
        dtype = (z['logits_cal'].dtype, z['logits_train'].dtype)
    with np.load(parts / 'holdout' / 'a0.2' / 'holdout_seed202.npz') as H:
        ncal = sum(len(H[f'client_{c}_cal_indices']) for c in range(10))
        ntr = sum(len(H[f'client_{c}_train_indices']) for c in range(10))
    ok('logits_val' not in keys and 'logits_E' not in keys and cfg['val_and_E_loaded'] is False
       and 'E_2023_processed.npz' not in cfg['input_files'], 'smoke test: no prediction on E or EVAL; E and validation features never loaded')
    ok(shapes['logits_cal'] == (2, ncal) and shapes['logits_train'] == (2, ntr) and nc == ncal and nt == ntr
       and ncal + ntr == 239777 and rounds == [1, 2] and fin and dtype == (np.float32, np.float32),
       f'smoke test shapes: logits_cal {shapes["logits_cal"]}, logits_train {shapes["logits_train"]}, rounds {rounds}, float32, finite')
    ok(cfg['smoke_test'] and cfg['inputs_unchanged'] and cfg['sha256_start'] == cfg['sha256_end'],
       'smoke test: config records smoke_test = true and identical input hashes at start and end')
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    ok(r2.returncode == 2 and 'REFUSED' in r2.stdout, 'train_C1.py refuses an existing run dir')


def main():
    scratch = Path(sys.argv[1])
    if scratch.exists():
        print('REFUSED: scratch dir exists'); return 2
    if 'results_v3' in scratch.parts:
        print('REFUSED: scratch must be outside results_v3'); return 2
    scratch.mkdir(parents=True)
    test_recalibrators()
    test_signflip()
    test_analysis_synthetic()
    test_copied_code()
    parts = test_partitions(scratch)
    if parts is not None and '--no-smoke' not in sys.argv:
        test_smoke(scratch, parts)
    n_fail = sum(not r for r, _ in RESULTS)
    print(f'\nSUMMARY: {len(RESULTS) - n_fail} PASS, {n_fail} FAIL')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
