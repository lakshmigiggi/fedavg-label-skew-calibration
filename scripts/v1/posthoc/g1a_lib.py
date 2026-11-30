"""G1a calibration diagnostics: metric, statistics and recovery functions (independent implementations).

Written fresh for G1a; nothing is imported from the project's training or analysis scripts, so agreement with the
existing outputs is an independent check. Pure functions only: no file access, no randomness except where a
generator is passed in explicitly.

Definitions (fixed before any trajectory was computed, 2026-10-31):
  C(r)       = mean_i p_i(r) - mean_i y_i                    signed calibration-in-the-large (CITL), probability scale
  |C(r)|     = absolute CITL of one arm
  ECE        = 10 equal-mass bins; edges = np.quantile(p, linspace(0,1,11)) (linear); bin = clip(searchsorted(edges, p,
               'right') - 1, 0, 9); empty bins skipped; sum_b n_b/n |mean p_b - mean y_b|   (same rule as the training script)
  Brier      = mean (p - y)^2
  log-loss   = -mean[y log p + (1-y) log(1-p)], p clipped to [1e-7, 1-1e-7]
  slope fit  = P(y=1) = sigmoid(a + b z), z = logit(clip(p, 1e-7, 1-1e-7)) in float64; Newton-Raphson with step halving,
               start (0, 1), stop when max|grad|/n < 1e-10, at most 100 iterations; a1 = intercept of sigmoid(a1 + z)
  D(r)       = metric_outage(r) - metric_control(r) for the same (alpha, seed)
Recovery (exploratory), on the CITL paired difference d(r) = D_citl(r), r = 40..60, margin M = 0.003 (protocol value):
  t_enter    = first r >= 41 with |d(r)| <= M
  t_sustain  = first r >= 41 with |d(r')| <= M for every r' in [r, 60]
  t_half     = first r >= 41 with |d(r)| <= 0.5 |d(40)|
  t_rel10    = first r >= 41 with |d(r)| <= 0.1 |mean d over 21..40|   (sensitivity criterion)
  n_up       = number of steps r -> r+1 (r = 40..59) with |d(r+1)| > |d(r)|   (0 = monotone non-increasing |d|)
  n_cross    = number of sign changes of d over rounds 41..60 (zeros ignored)
  overshoot  = max over 41..60 of -sign(d_OUT) * d(r), floored at 0 (movement past the control in the opposite direction)
  undefined times are reported as missing (never imputed); 'not reached by round 60' is counted separately.
"""
import math
from itertools import product

import numpy as np

EPS = 1e-7
GRAD_TOL = 1e-10
MAX_ITER = 100
MAX_HALVINGS = 50
F_TOL = 1e-12
T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
        7: 2.364624252, 8: 2.306004135, 9: 2.262157163, 10: 2.228138852, 11: 2.200985160, 12: 2.178812830,
        13: 2.160368656, 14: 2.144786688, 15: 2.131449546, 16: 2.119905299, 17: 2.109815578, 18: 2.100922040,
        19: 2.093024054}


# ----------------------------------------------------------------------------- calibration metrics
def citl(p, y):
    return float(np.mean(np.asarray(p, np.float64)) - np.mean(np.asarray(y, np.float64)))


def brier(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    y = np.asarray(y, np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def equal_mass_bins(p, bins=10):
    p = np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    return np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)


def reliability(p, y, bins=10):
    """List of (bin, count, mean_pred, obs_rate); empty bins have NaN means."""
    p, y = np.asarray(p), np.asarray(y, np.float64)
    idx = equal_mass_bins(p, bins)
    out = []
    for b in range(bins):
        m = idx == b
        out.append((b, int(m.sum()), float(np.mean(p[m], dtype=np.float64)) if m.any() else math.nan,
                    float(y[m].mean()) if m.any() else math.nan))
    return out


def ece(p, y, bins=10):
    n = len(p)
    return float(sum(cnt / n * abs(mp - orr) for _, cnt, mp, orr in reliability(p, y, bins) if cnt))


def logit_clip(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _nll(a, b, z, y):
    eta = a + b * z
    # log(1 + e^eta) - y*eta, computed stably
    return float(np.sum(np.logaddexp(0.0, eta) - y * eta))


def slope_intercept(p, y):
    """Joint fit of sigmoid(a + b z). Returns (status, a, b, iterations)."""
    y = np.asarray(y, np.float64)
    z = logit_clip(p)
    n = len(y)
    if y.min() == y.max():
        return 'one_class', math.nan, math.nan, 0
    if np.ptp(z) == 0:
        return 'constant_z', math.nan, math.nan, 0
    th = np.array([0.0, 1.0])
    f = _nll(th[0], th[1], z, y)
    for it in range(MAX_ITER + 1):
        mu = 1.0 / (1.0 + np.exp(-(th[0] + th[1] * z)))
        r = mu - y
        g = np.array([r.sum(), (r * z).sum()])
        if np.max(np.abs(g)) / n < GRAD_TOL:
            return 'ok', float(th[0]), float(th[1]), it
        if it == MAX_ITER:
            break
        w = mu * (1 - mu)
        H = np.array([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z).sum()]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return 'singular_hessian', math.nan, math.nan, it
        s, moved = 1.0, False
        for _ in range(MAX_HALVINGS):
            cand = th - s * step
            fc = _nll(cand[0], cand[1], z, y)
            if math.isfinite(fc) and fc <= f + F_TOL * (1.0 + abs(f)):
                th, f, moved = cand, fc, True
                break
            s *= 0.5
        if not moved:
            return 'stalled', math.nan, math.nan, it
    return 'nonconverged', math.nan, math.nan, MAX_ITER


def intercept_slope1(p, y):
    """Fit sigmoid(a1 + z) with the slope fixed at 1. Returns (status, a1)."""
    y = np.asarray(y, np.float64)
    z = logit_clip(p)
    n = len(y)
    if y.min() == y.max():
        return 'one_class', math.nan
    a = 0.0
    f = _nll(a, 1.0, z, y)
    for it in range(MAX_ITER + 1):
        mu = 1.0 / (1.0 + np.exp(-(a + z)))
        g = float((mu - y).sum())
        if abs(g) / n < GRAD_TOL:
            return 'ok', a
        h = float((mu * (1 - mu)).sum())
        if it == MAX_ITER or not h > 0:
            break
        step, s, moved = g / h, 1.0, False
        for _ in range(MAX_HALVINGS):
            cand = a - s * step
            fc = _nll(cand, 1.0, z, y)
            if math.isfinite(fc) and fc <= f + F_TOL * (1.0 + abs(f)):
                a, f, moved = cand, fc, True
                break
            s *= 0.5
        if not moved:
            return 'stalled', math.nan
    return 'nonconverged', math.nan


def all_metrics(p, y):
    """Every per-round metric for one arm, one split, one round (p is promoted to float64 first)."""
    p = np.asarray(p, np.float64)
    st, a, b, it = slope_intercept(p, y)
    st1, a1 = intercept_slope1(p, y)
    c = citl(p, y)
    return {'citl': c, 'abs_citl': abs(c), 'ece': ece(p, y), 'brier': brier(p, y), 'logloss': logloss(p, y),
            'slope_b': b, 'intercept_a': a, 'intercept_a1': a1, 'fit_status': st, 'fit_iters': it, 'a1_status': st1}


# ----------------------------------------------------------------------------- statistics (unit = seed)
def exact_signflip_p(x):
    x = np.asarray(x, float)
    n = len(x)
    if not 1 <= n <= 20:
        raise ValueError('exact sign-flip needs 1..20 values')
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    perm = np.abs((signs * x).mean(axis=1))
    return float((perm >= abs(x.mean()) - 1e-15).mean())


def t_interval(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return m, sd, m - h, m + h


def boot_interval(x, rng, n_boot=10000):
    x = np.asarray(x, float)
    bm = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(x, rng=None, n_boot=10000):
    """mean, sd, t95, optional bootstrap95, sign counts, exact sign-flip p. Requires finite values."""
    x = np.asarray(x, float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(f'need >= 2 finite values, got {x}')
    m, sd, tlo, thi = t_interval(x)
    out = {'n': len(x), 'mean': m, 'sd': sd, 't_lo': tlo, 't_hi': thi, 'n_neg': int((x < 0).sum()),
           'n_pos': int((x > 0).sum()), 'signflip_p': exact_signflip_p(x)}
    if rng is not None:
        out['boot_lo'], out['boot_hi'] = boot_interval(x, rng, n_boot)
    return out


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


# ----------------------------------------------------------------------------- recovery (exploratory)
def _first(rounds, cond):
    for r, c in zip(rounds, cond):
        if c:
            return int(r)
    return None


def recovery(d, margin=0.003):
    """d: length-60 array of paired CITL differences for rounds 1..60. Returns the recovery descriptors."""
    d = np.asarray(d, float)
    if d.shape != (60,):
        raise ValueError('d must have 60 rounds')
    post = d[40:60]                      # rounds 41..60
    rounds = np.arange(41, 61)
    d40 = d[39]
    d_out = float(d[20:40].mean())
    absd = np.abs(post)
    sustained = [bool(np.all(absd[i:] <= margin)) for i in range(20)]
    seq = np.abs(d[39:60])               # rounds 40..60, 21 values, 20 steps
    nz = post[post != 0]
    crossings = int(np.sum(np.sign(nz[1:]) != np.sign(nz[:-1]))) if len(nz) > 1 else 0
    direction = -np.sign(d_out) if d_out != 0 else 0.0
    return {
        'd_out_mean': d_out, 'd40': float(d40), 'd41': float(d[40]), 'd45': float(d[44]), 'd50': float(d[49]),
        'd60': float(d[59]),
        'frac_remaining_41': float(d[40] / d40) if d40 != 0 else math.nan,
        't_enter': _first(rounds, absd <= margin),
        't_sustain': _first(rounds, sustained),
        't_half': _first(rounds, absd <= 0.5 * abs(d40)),
        't_rel10': _first(rounds, absd <= 0.1 * abs(d_out)),
        'n_up': int(np.sum(seq[1:] > seq[:-1])),
        'n_cross': crossings,
        'overshoot': float(max(0.0, np.max(direction * post))) if direction != 0 else 0.0,
        'max_abs_post': float(absd.max()),
        'mean_abs_41_60': float(absd.mean()),
    }
