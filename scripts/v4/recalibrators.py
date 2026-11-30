"""Protocol v3, Section 2: post-training corrections RAW, LA, FIR, FPS, FTS, MMT (+ FIR on nested CAL5 / CAL1 subsets).

Federated structure. Each client holds its own arrays and exposes only aggregate SUMS (Client.* methods). The server
functions (fit_fir, fit_fps, fit_fts, fit_mmt) receive a list of Client objects and only ever see what those methods
return, summed across clients. No server function touches a client's rows.

Definitions (protocol v3 Section 2):
  LA   delta_LA = -g_a(All), g_a(S) = m(S) - logit(pi_S), m(S) = sum_k (n_k/N) logit(p_k), pi_S = sum_k n_k p_k / N,
       p_k clipped to [1e-6, 1 - 1e-6]; n_k, p_k from the clients' TRAINING PORTIONS (label counts only).
  FIR  z + delta; delta solves  sum_cal sigmoid(z_i + delta) = sum_cal y_i  over the union of calibration sets.
       Clients share the two sums for each candidate delta; bisection on [-5, 5] until |error| < 1e-10, where
       error = (sum sigmoid - sum y) / N_cal (implementation choice: error on the mean scale; see TOL_FIR).
  FPS  sigmoid(a z + b); (a, b) = logistic-regression MLE on the union of calibration sets, by Newton's method on
       aggregated gradients and Hessians; start (a, b) = (1, 0); stop when max|step| < 1e-10 or after 100 iterations.
  FTS  sigmoid(z / T); T = MLE on the union of calibration sets, by bisection on log T of the aggregated score
       d logL / d log T, bracket log T in [-5, 5] (T in [0.0067, 148]), until the bracket width < 1e-12.
  MMT  z + delta; delta solves  mean_train sigmoid(z_i + delta) = pi_All  over all client training rows, with pi_All
       from the training-portion counts. Clients share (sum sigmoid(z + delta), n) for each candidate delta;
       bisection on [-5, 5] until |error| < 1e-10 on the mean scale.
All arithmetic in float64. sigmoid computed stably.
"""
import math

import numpy as np

CLIP = 1e-6
BRACKET = (-5.0, 5.0)
TOL_FIR = 1e-10           # |mean sigmoid(z + delta) - mean y| on the union of calibration sets
TOL_MMT = 1e-10           # |mean sigmoid(z + delta) - pi_All| over all training rows
FPS_STEP_TOL, FPS_MAX_IT = 1e-10, 100
FTS_LOGT_BRACKET = (-5.0, 5.0)
FTS_WIDTH_TOL = 1e-12
MAX_BISECT = 400


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p):
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------- client side (each returns sums only)
class Client:
    """One client's private arrays: z (model logits on its rows) and y (labels, where the method uses them)."""

    def __init__(self, z, y=None):
        self._z = np.asarray(z, dtype=np.float64).reshape(-1)
        self._y = None if y is None else np.asarray(y, dtype=np.float64).reshape(-1)
        if self._y is not None and len(self._y) != len(self._z):
            raise ValueError('z and y lengths differ')

    def count_sums(self):                                  # (n, sum y)  - label counts
        return len(self._z), float(self._y.sum())

    def shift_sums(self, delta):                           # (sum sigmoid(z + delta), n)
        return float(sigmoid(self._z + delta).sum()), len(self._z)

    def platt_grad_hess(self, a, b):                       # gradient and Hessian of the log-likelihood in (a, b)
        p = sigmoid(a * self._z + b)
        r = self._y - p
        w = p * (1.0 - p)
        g = np.array([float((r * self._z).sum()), float(r.sum())])
        H = -np.array([[float((w * self._z * self._z).sum()), float((w * self._z).sum())],
                       [float((w * self._z).sum()), float(w.sum())]])
        return g, H

    def temp_score(self, T):                               # d logL / d log T  at temperature T
        u = self._z / T
        return float(-((self._y - sigmoid(u)) * u).sum())

    def nll_sums(self, a=1.0, b=0.0):                      # negative log-likelihood of sigmoid(a z + b) (tests only)
        s = a * self._z + b
        return float((np.logaddexp(0.0, s) - self._y * s).sum())


def _sum(parts):
    parts = list(parts)
    return tuple(sum(x[i] for x in parts) for i in range(len(parts[0])))


# ---------------------------------------------------------------- counts-only
def g_a_all(n, pos):
    n = np.asarray(n, dtype=np.float64)
    p = np.clip(np.asarray(pos, dtype=np.float64) / n, CLIP, 1 - CLIP)
    N = n.sum()
    pi = float((n * p).sum() / N)
    return float(((n / N) * np.log(p / (1 - p))).sum() - logit(pi))


def la_delta(n, pos):
    return -g_a_all(n, pos)


def pi_all(n, pos):
    n = np.asarray(n, dtype=np.float64)
    p = np.clip(np.asarray(pos, dtype=np.float64) / n, CLIP, 1 - CLIP)
    return float((n * p).sum() / n.sum())


# ---------------------------------------------------------------- server side
def _bisect_shift(f, tol):
    """f(delta) increasing in delta; returns (delta, f(delta), iterations). Raises if [-5, 5] does not bracket 0."""
    lo, hi = BRACKET
    flo, fhi = f(lo), f(hi)
    if not (flo < 0 < fhi):
        raise ValueError(f'no root in [-5, 5]: f(-5)={flo}, f(5)={fhi}')
    for it in range(1, MAX_BISECT + 1):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < tol:
            return mid, fm, it
        if fm < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:                                # bracket exhausted in float64
            break
    raise RuntimeError(f'bisection did not reach |error| < {tol}: last |error| = {abs(fm)}')


def fit_fir(clients):
    """Federated intercept recalibration. Returns dict(delta, error, iterations, n, sum_y)."""
    n, sy = _sum(c.count_sums() for c in clients)

    def f(d):
        s, m = _sum(c.shift_sums(d) for c in clients)
        return (s - sy) / m
    d, err, it = _bisect_shift(f, TOL_FIR)
    return {'delta': d, 'error': err, 'iterations': it, 'n': n, 'sum_y': sy}


def fit_mmt(clients_train, target_pi):
    """Mean matching on training rows: mean sigmoid(z + delta) = target_pi over all training rows (no labels used)."""
    def f(d):
        s, m = _sum(c.shift_sums(d) for c in clients_train)
        return s / m - target_pi
    d, err, it = _bisect_shift(f, TOL_MMT)
    return {'delta': d, 'error': err, 'iterations': it}


def fit_fps(clients):
    """Federated Platt scaling: Newton on summed gradients/Hessians. Returns dict(a, b, iterations, converged, step)."""
    a, b = 1.0, 0.0
    step = float('inf')
    for it in range(1, FPS_MAX_IT + 1):
        gh = [c.platt_grad_hess(a, b) for c in clients]
        g = sum(x[0] for x in gh)
        H = sum(x[1] for x in gh)
        delta = -np.linalg.solve(H, g)
        a, b = a + float(delta[0]), b + float(delta[1])
        step = float(np.max(np.abs(delta)))
        if not (np.isfinite(a) and np.isfinite(b)):
            raise RuntimeError('FPS Newton diverged')
        if step < FPS_STEP_TOL:
            return {'a': a, 'b': b, 'iterations': it, 'converged': True, 'last_step': step}
    return {'a': a, 'b': b, 'iterations': FPS_MAX_IT, 'converged': False, 'last_step': step}


def fit_fts(clients):
    """Federated temperature scaling: bisection on log T of the summed score. Returns dict(T, log_T, score, iterations)."""
    S = lambda lt: sum(c.temp_score(math.exp(lt)) for c in clients)   # decreasing in log T at the MLE
    lo, hi = FTS_LOGT_BRACKET
    slo, shi = S(lo), S(hi)
    if not (slo > 0 > shi):
        raise ValueError(f'FTS: score does not change sign on log T in [-5, 5] (S(lo)={slo}, S(hi)={shi})')
    it = 0
    while hi - lo > FTS_WIDTH_TOL and it < MAX_BISECT:
        it += 1
        mid = 0.5 * (lo + hi)
        if S(mid) > 0:
            lo = mid
        else:
            hi = mid
    lt = 0.5 * (lo + hi)
    return {'T': math.exp(lt), 'log_T': lt, 'score': S(lt), 'iterations': it}


# ---------------------------------------------------------------- application
def apply_shift(z, delta):
    return np.asarray(z, dtype=np.float64) + delta


def apply_platt(z, a, b):
    return a * np.asarray(z, dtype=np.float64) + b


def apply_temp(z, T):
    return np.asarray(z, dtype=np.float64) / T


# ---------------------------------------------------------------- pooled references (tests only; never federated)
def pooled_fir(z, y):
    from scipy.optimize import brentq
    z, y = np.asarray(z, np.float64), np.asarray(y, np.float64)
    return brentq(lambda d: sigmoid(z + d).mean() - y.mean(), -5, 5, xtol=1e-15, rtol=1e-15, maxiter=500)


def pooled_logreg(z, y):
    """Unpenalised logistic regression of y on (z, 1) by statsmodels (pooled reference)."""
    import statsmodels.api as sm
    X = np.column_stack([np.asarray(z, np.float64), np.ones(len(z))])
    r = sm.Logit(np.asarray(y, np.float64), X).fit(method='newton', tol=1e-14, maxiter=200, disp=0)
    return float(r.params[0]), float(r.params[1])


def pooled_temperature(z, y):
    """Pooled MLE of T in sigmoid(z / T) by bounded scalar minimisation of the NLL over log T (independent route)."""
    from scipy.optimize import minimize_scalar
    z, y = np.asarray(z, np.float64), np.asarray(y, np.float64)

    def nll(lt):
        s = z / math.exp(lt)
        return float((np.logaddexp(0.0, s) - y * s).sum())
    r = minimize_scalar(nll, bounds=FTS_LOGT_BRACKET, method='bounded', options={'xatol': 1e-12, 'maxiter': 2000})
    return math.exp(r.x)
