"""Protocol v4 Section 3, Block D1: synthetic label / covariate / mixed shift with exact local fits. No BRFSS data.

Data-generating model (exact; protocol Section 3):
  base: x | y ~ N(mu_y, I_4), y in {0, 1}, prior pi0; true log-odds  beta.x + beta0, beta = mu_1 - mu_0,
        beta0 = logit(pi0) - (|mu_1|^2 - |mu_0|^2) / 2.
  client k: p_k(x, y) ∝ p(x | y) rho_k(y) exp(gamma_k . x), gamma_k = c_k beta / |beta|, rho_k(1)/rho_k(0) = exp(s_k).
    Tilting: class y gets weight ∝ prior(y) exp(gamma . mu_y + |gamma|^2 / 2) and x ~ N(mu_y + gamma, I) - sampled
    exactly. P(y | x) is unchanged by tilting (exp(gamma . x) cancels) and shifted only in its intercept by s_k.
    Client prevalence log-odds: logit(pi_k) = logit(pi0) + s_k + gamma_k . beta = logit(pi0) + s_k + c_k |beta|.
  Mixing: c_k = lambda d_k / |beta| (closed form: tilting alone moves the log-odds by lambda d_k), s_k = (1 - lambda) d_k,
    so the total shift is d_k. lambda in {0, 0.25, 0.5, 0.75, 1}.
  d_k: z_k ~ N(0, 1) iid, standardised with size weights to weighted mean 0 and weighted SD exactly 1 (tau = 1 in the
    population); pi0 solved so that the size-weighted population prevalence is exactly 0.15 (v4.1 Section 3; clar. 10).
  beta = (0.8, -0.6, 0.5, 0.4), mu_0 = 0 (|beta| = 1.187, population AUROC about 0.80) (v4.1 Section 3).
Base: check_proposition.py (project root; SHA-256 checked against protocol v4.1 Section 3 and the freeze record, and
  recorded in the output). Taken from it: four features, Gaussian class-conditionals with identity covariance, ten
  clients with sizes rng.integers(20000, 80000) (20,000-79,999), unregularised Newton logistic regression with the same
  stopping rule (max |step| < 1e-12, at most 100 iterations; test_v4 checks equality with its fit_lr), and the FedAvg
  fixed point = size-weighted average of the local solutions. Added for v4 (protocol Section 3): the tilting / prior
  mechanism, the calibration set, the fresh evaluation sample and the corrections.
Setup: ten clients; 10% labelled calibration set per client (stratified by label, counts rounded half-up, as v3);
  local fits on each client's other 90% (a fit not converged after 100 iterations is a failed local fit, reported);
  FedAvg fixed point with exact local solutions = training-size-weighted average of the local (coef, intercept).
  Evaluation: a fresh pooled sample of 200,000 rows from the same mixture (client drawn with probability n_k / N).
Corrections (recalibrators.py, unchanged from v3): RAW; LA = -g_a(All) from training-portion counts; MMT to pi_All on all
  training rows; FIR on the union of calibration sets.
Outputs per (seed, lambda): g_a, tau (training counts), delta_req (eval sample), delta_LA, delta_req / delta_LA, offsets
  after RAW, LA, MMT, FIR, E[q(1-q)] (q = RAW predicted risk on the eval sample), and the first-order prediction of LA's
  movement delta_LA * E[q(1-q)] (signed; D1-b compares it with offset_LA - offset_RAW). Per lambda: means with t-based
  95% intervals over the 50 seeds, and the D1-a/b/c descriptive checks (no tests).
Seeds 9001-9050 (protocol Section 6): sizes and d_k from SeedSequence([seed, 0]) (the same clients and d_k for every
  lambda within a seed; clarification 10); samples for lambda index j from SeedSequence([seed, 1 + j]).
Run once after the freeze (gate: own hash = v4_freeze_record.json); refuses if results_v4/D1/output exists.
--dry-run ROOT: seeds 8001-8003, client sizes / 10 and an eval sample of 20,000 (pipeline test only).
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)
rc = core.rc

SEEDS = list(range(9001, 9051))
DRY_SEEDS = [8001, 8002, 8003]
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BETA = np.array([0.8, -0.6, 0.5, 0.4])
MU0 = np.zeros(4)
TARGET_PREV = 0.15
N_CLIENTS = 10
SIZE_RANGE = (20_000, 80_000)
N_EVAL = 200_000
CAL_FRACTION = 0.10
NEWTON_TOL, NEWTON_MAX = 1e-12, 100                     # check_proposition.fit_lr (clarification 13)


def logit(p):
    return math.log(p / (1 - p))


def mu1():
    return MU0 + BETA


def beta0(pi0):
    return logit(pi0) - (mu1() @ mu1() - MU0 @ MU0) / 2.0


def solve_pi0(n, d, target=TARGET_PREV):
    """pi0 such that sum_k (n_k/N) sigmoid(logit(pi0) + d_k) = target (bisection on logit pi0)."""
    w = np.asarray(n, float) / np.sum(n)
    f = lambda l: float((w * rc.sigmoid(l + np.asarray(d))).sum()) - target
    lo, hi = -15.0, 15.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return float(rc.sigmoid(np.array([0.5 * (lo + hi)]))[0])


def design(seed, size_scale=1.0):
    """Client sizes, target shifts d_k (weighted mean 0, weighted SD 1) and pi0 for one seed (shared across lambda)."""
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 0])))
    lo, hi = (int(SIZE_RANGE[0] * size_scale), int(SIZE_RANGE[1] * size_scale))
    n = g.integers(lo, hi, N_CLIENTS)                   # as check_proposition.py: upper bound exclusive (clar. 14)
    z = g.normal(0.0, 1.0, N_CLIENTS)
    w = n / n.sum()
    zc = z - (w * z).sum()
    d = zc / math.sqrt((w * zc ** 2).sum())
    return n, d, solve_pi0(n, d)


def client_params(d_k, lam, pi0):
    """(gamma_k vector, s_k, class-1 probability) for one client."""
    bn = float(np.linalg.norm(BETA))
    c = lam * d_k / bn
    gamma = c * BETA / bn
    s = (1.0 - lam) * d_k
    # class weights: prior(y) * rho(y) * exp(gamma . mu_y + |gamma|^2 / 2); the |gamma|^2 / 2 term cancels in the ratio
    log_odds = logit(pi0) + s + gamma @ mu1() - gamma @ MU0
    return gamma, s, float(1.0 / (1.0 + math.exp(-log_odds)))


def sample_client(g, n, gamma, p1):
    y = (g.random(n) < p1).astype(np.int64)
    mu = np.where(y[:, None] == 1, mu1()[None, :], MU0[None, :])
    X = mu + gamma[None, :] + g.normal(0.0, 1.0, (n, len(BETA)))
    return X, y


def newton_logreg(X, y, tol=NEWTON_TOL, max_it=NEWTON_MAX):
    """Unregularised logistic regression with intercept; returns (theta [coef..., intercept], converged, iterations)."""
    A = np.column_stack([X, np.ones(len(X))])
    th = np.zeros(A.shape[1])
    for it in range(1, max_it + 1):
        p = rc.sigmoid(A @ th)
        g = A.T @ (y - p)
        H = (A * (p * (1 - p))[:, None]).T @ A
        step = np.linalg.solve(H, g)
        th = th + step
        if not np.all(np.isfinite(th)):
            return th, False, it
        if np.max(np.abs(step)) < tol:
            return th, True, it
    return th, False, max_it


def stratified_cal(g, y, frac=CAL_FRACTION):
    cal = []
    for cls in (0, 1):
        rows = np.flatnonzero(y == cls)
        perm = g.permutation(rows)
        cal.append(perm[:int(math.floor(frac * len(rows) + 0.5))])
    cal = np.sort(np.concatenate(cal))
    mask = np.zeros(len(y), bool)
    mask[cal] = True
    return mask


def one_setting(seed, j, lam, size_scale=1.0, n_eval=N_EVAL):
    n, d, pi0 = design(seed, size_scale)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1 + j])))
    params = [client_params(d[k], lam, pi0) for k in range(N_CLIENTS)]
    thetas, n_tr, pos_tr, cal_clients, tr_clients, conv = [], [], [], [], [], []
    for k in range(N_CLIENTS):
        X, y = sample_client(g, int(n[k]), params[k][0], params[k][2])
        cm = stratified_cal(g, y)
        Xt, yt = X[~cm], y[~cm]
        th, ok, it = newton_logreg(Xt, yt)
        conv.append({'converged': bool(ok), 'iterations': it})
        thetas.append(th)
        n_tr.append(len(yt)); pos_tr.append(int(yt.sum()))
        cal_clients.append((X[cm], y[cm])); tr_clients.append(Xt)
    if not all(c['converged'] for c in conv):
        return {'seed': seed, 'lambda': lam, 'failed_local_fit': True, 'local_fits': conv}
    w = np.asarray(n_tr, float) / np.sum(n_tr)
    theta = (w[:, None] * np.array(thetas)).sum(0)
    zfun = lambda X: X @ theta[:-1] + theta[-1]
    # evaluation sample from the mixture (client k with probability n_k / N)
    ks = g.choice(N_CLIENTS, size=n_eval, p=n / n.sum())
    Xe, ye = [], []
    for k in range(N_CLIENTS):
        m = int((ks == k).sum())
        X, y = sample_client(g, m, params[k][0], params[k][2])
        Xe.append(X); ye.append(y)
    Xe, ye = np.concatenate(Xe), np.concatenate(ye).astype(np.float64)
    ze = zfun(Xe)
    d_la = rc.la_delta(n_tr, pos_tr)
    pi_all = rc.pi_all(n_tr, pos_tr)
    res = {'seed': seed, 'lambda': lam, 'failed_local_fit': False, 'pi0': pi0, 'n_eval': n_eval,
           'eval_prevalence': float(ye.mean()), 'g_a': rc.g_a_all(n_tr, pos_tr), 'delta_LA': d_la,
           'tau': _tau(n_tr, pos_tr), 'tau_population': float(np.sqrt((n / n.sum() * d ** 2).sum())),
           'theta': theta.tolist(), 'true_beta': BETA.tolist(), 'true_beta0_base': beta0(pi0),
           'local_iterations_max': max(c['iterations'] for c in conv)}
    shifts = {'RAW': 0.0, 'LA': d_la}
    fails = {}
    try:
        shifts['MMT'] = rc.fit_mmt([rc.Client(zfun(X)) for X in tr_clients], pi_all)['delta']
    except Exception as ex:
        fails['MMT'] = repr(ex)
    try:
        shifts['FIR'] = rc.fit_fir([rc.Client(zfun(X), y) for X, y in cal_clients])['delta']
    except Exception as ex:
        fails['FIR'] = repr(ex)
    for m in ('RAW', 'LA', 'MMT', 'FIR'):
        res[f'offset_{m}'] = (float(rc.sigmoid(ze + shifts[m]).mean() - ye.mean()) if m in shifts else float('nan'))
        res[f'delta_{m}'] = shifts.get(m, float('nan'))
    res['failed_fits'] = fails
    res['delta_req'] = core.delta_req(ze, ye)
    res['delta_req_over_delta_LA'] = res['delta_req'] / d_la if d_la != 0 else float('nan')
    q = rc.sigmoid(ze)
    res['E_q1mq'] = float((q * (1 - q)).mean())
    res['predicted_LA_offset_first_order'] = d_la * res['E_q1mq']
    res['LA_movement'] = res['offset_LA'] - res['offset_RAW']
    return res


def _tau(n, pos):
    n = np.asarray(n, float)
    p = np.clip(np.asarray(pos, float) / n, rc.CLIP, 1 - rc.CLIP)
    lo = np.log(p / (1 - p))
    w = n / n.sum()
    return float(np.sqrt((w * (lo - (w * lo).sum()) ** 2).sum()))


def summarise(results):
    out = {}
    for lam in LAMBDAS:
        rs = [r for r in results if r['lambda'] == lam and not r['failed_local_fit']]
        s = {'n_seeds': len(rs), 'n_failed_local_fit': sum(r['failed_local_fit'] for r in results if r['lambda'] == lam)}
        for q in ('g_a', 'tau', 'delta_LA', 'delta_req', 'delta_req_over_delta_LA', 'offset_RAW', 'offset_LA',
                  'offset_MMT', 'offset_FIR', 'E_q1mq', 'predicted_LA_offset_first_order', 'LA_movement',
                  'eval_prevalence'):
            v = np.array([r[q] for r in rs], float)
            s[q] = core.describe(v, exclude_nonfinite=True) if len(v) >= 2 else {'mean': float(v.mean()) if len(v) else float('nan')}
        s['abs_offset_LA_mean'] = float(np.mean([abs(r['offset_LA']) for r in rs])) if rs else float('nan')
        out[str(lam)] = s
    m = lambda lam, q: out[str(lam)][q]['mean']
    checks = {
        'D1-a (lambda 0): RAW under-predicts; LA, MMT, FIR mean offsets within 0.002 of zero':
            {'RAW_mean': m(0.0, 'offset_RAW'), 'LA_mean': m(0.0, 'offset_LA'), 'MMT_mean': m(0.0, 'offset_MMT'),
             'FIR_mean': m(0.0, 'offset_FIR'),
             'holds': bool(m(0.0, 'offset_RAW') < 0 and all(abs(m(0.0, f'offset_{x}')) <= 0.002 for x in ('LA', 'MMT', 'FIR')))},
        'D1-b (lambda 1): RAW within 0.002; LA moves the mean prediction by about delta_LA * E[q(1-q)] (signed); '
        'MMT, FIR within 0.002':
            {'RAW_mean': m(1.0, 'offset_RAW'), 'LA_mean': m(1.0, 'offset_LA'),
             'LA_movement_mean (offset_LA - offset_RAW)': m(1.0, 'LA_movement'),
             'delta_LA_times_E_q1mq_mean (signed)': m(1.0, 'predicted_LA_offset_first_order'),
             'MMT_mean': m(1.0, 'offset_MMT'), 'FIR_mean': m(1.0, 'offset_FIR'),
             'RAW_MMT_FIR_within_0.002': bool(abs(m(1.0, 'offset_RAW')) <= 0.002 and abs(m(1.0, 'offset_MMT')) <= 0.002
                                              and abs(m(1.0, 'offset_FIR')) <= 0.002)},
        'D1-c: delta_req / delta_LA falls from about 1 (lambda 0) to about 0 (lambda 1); |LA offset| rises monotonically':
            {'ratio_by_lambda': {str(l): m(l, 'delta_req_over_delta_LA') for l in LAMBDAS},
             'abs_LA_offset_by_lambda': {str(l): out[str(l)]['abs_offset_LA_mean'] for l in LAMBDAS},
             'abs_LA_monotone_increasing': bool(all(out[str(a)]['abs_offset_LA_mean'] < out[str(b)]['abs_offset_LA_mean']
                                                    for a, b in zip(LAMBDAS, LAMBDAS[1:])))}}
    return out, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    OUT = P['D1'] / 'output'
    if OUT.exists():
        print('REFUSED: results_v4/D1/output exists (D1 is run once)'); return 2
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'synthetic_D1.py', gate)
    seeds, scale, n_eval = (DRY_SEEDS, 0.1, 20_000) if P['dry_run'] else (SEEDS, 1.0, N_EVAL)
    gate(not P['dry_run'] or not set(seeds) & set(SEEDS), 'dry run uses seeds outside 9001-9050')
    results = []
    import time
    t0 = time.perf_counter()
    for s in seeds:
        for j, lam in enumerate(LAMBDAS):
            results.append(one_setting(s, j, lam, scale, n_eval))
        print(f'seed {s} done ({time.perf_counter() - t0:.0f} s)', flush=True)
    summ, checks = summarise(results)
    OUT.mkdir(parents=True)
    core.write_csv(OUT / 'D1_per_setting.csv', [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                                 for k, v in r.items()} for r in results])
    res = {'script': 'synthetic_D1.py', 'script_sha256': me, 'run_at': core.now_ist(), 'dry_run': P['dry_run'],
           'protocol_sha256': frz['protocol_sha256'], 'check_proposition_sha256': core.sha256(P['check_prop']),
           'checks': gate.checks, 'seeds': seeds, 'lambdas': LAMBDAS,
           'size_scale': scale, 'n_eval': n_eval, 'beta': BETA.tolist(), 'mu0': MU0.tolist(), 'target_prevalence': TARGET_PREV,
           'n_failed_local_fits': sum(r['failed_local_fit'] for r in results),
           'n_failed_recalibrator_fits': sum(bool(r.get('failed_fits')) for r in results),
           'wall_seconds': round(time.perf_counter() - t0, 1), 'by_lambda': summ, 'descriptive_checks': checks}
    (OUT / 'D1_summary.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ('by_lambda', 'checks')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
