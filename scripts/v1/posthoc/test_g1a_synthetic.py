"""Synthetic validation of g1a_lib (run before any real data is processed). Reads and writes no project file.

Run:  venv\\Scripts\\python.exe -B test_g1a_synthetic.py      (exit code 0 only if every test passes)
Each test compares a g1a_lib function with a known answer, a brute-force re-implementation or scipy.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1a_lib as L  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((bool(cond), name, detail))


def test_basic_metrics():
    p = np.array([0.1, 0.2, 0.3, 0.4]); y = np.array([0, 0, 1, 1])
    check('citl known value', abs(L.citl(p, y) - (0.25 - 0.5)) < 1e-15)
    check('brier known value', abs(L.brier(p, y) - np.mean([0.01, 0.04, 0.49, 0.36])) < 1e-15)
    ll = -np.mean([math.log(0.9), math.log(0.8), math.log(0.3), math.log(0.4)])
    check('logloss known value', abs(L.logloss(p, y) - ll) < 1e-12)
    check('logloss clips p=0 and p=1', math.isfinite(L.logloss(np.array([0.0, 1.0]), np.array([1, 0]))))


def brute_ece(p, y, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    tot = 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi) if b < bins - 1 else (p >= lo)
        if b == 0:
            m = p < hi
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return tot


def test_ece():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.99, 5000); y = (rng.uniform(size=5000) < p).astype(float)
    check('ECE equals brute-force equal-mass binning (continuous p)', abs(L.ece(p, y) - brute_ece(p, y)) < 1e-12,
          f'{L.ece(p, y)} vs {brute_ece(p, y)}')
    check('ECE small for perfectly calibrated draws (n=5000)', L.ece(p, y) < 0.03, f'{L.ece(p, y):.4f}')
    q = np.clip(p - 0.1, 0.001, 0.999)
    check('ECE grows under a uniform -0.1 shift', L.ece(q, y) > 0.08, f'{L.ece(q, y):.4f}')
    pc = np.full(100, 0.3); yc = np.r_[np.ones(30), np.zeros(70)]
    check('ECE zero for constant p equal to prevalence', abs(L.ece(pc, yc)) < 1e-15)
    rel = L.reliability(p, y)
    check('reliability counts sum to n', sum(r[1] for r in rel) == len(p))
    check('reliability bins are equal mass (+/-1)', max(r[1] for r in rel) - min(r[1] for r in rel) <= 1)


def test_slope_fits():
    rng = np.random.default_rng(2)
    n = 20000
    z = rng.normal(-1.7, 1.2, n)
    for a_true, b_true in ((0.4, 0.8), (-0.3, 1.25), (0.0, 1.0)):
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(a_true + b_true * z)))).astype(float)
        p = 1 / (1 + np.exp(-z))
        st, a, b, it = L.slope_intercept(p, y)
        res = optimize.minimize(lambda t: np.sum(np.logaddexp(0, t[0] + t[1] * z) - y * (t[0] + t[1] * z)),
                                x0=[0.0, 1.0], method='BFGS', options={'gtol': 1e-10})
        check(f'slope fit ok (a={a_true}, b={b_true})', st == 'ok', st)
        check(f'slope fit matches scipy BFGS to 1e-5 (a={a_true}, b={b_true})',
              abs(a - res.x[0]) < 1e-5 and abs(b - res.x[1]) < 1e-5, f'{a:.7f},{b:.7f} vs {res.x}')
        check(f'slope fit recovers truth within 0.08 (a={a_true}, b={b_true})',
              abs(a - a_true) < 0.08 and abs(b - b_true) < 0.08, f'{a:.4f},{b:.4f}')
        st1, a1 = L.intercept_slope1(p, y)
        r1 = optimize.minimize_scalar(lambda c: np.sum(np.logaddexp(0, c + z) - y * (c + z)),
                                      bounds=(-5, 5), method='bounded', options={'xatol': 1e-12})
        check(f'a1 fit matches scipy to 1e-6 (a={a_true}, b={b_true})', st1 == 'ok' and abs(a1 - r1.x) < 1e-6,
              f'{a1} vs {r1.x}')
    check('slope fit refuses one class', L.slope_intercept(np.array([0.2, 0.3]), np.array([1, 1]))[0] == 'one_class')
    check('slope fit refuses constant z', L.slope_intercept(np.full(10, 0.2), np.r_[np.ones(5), np.zeros(5)])[0] == 'constant_z')
    # perfectly calibrated -> a ~ 0, b ~ 1, a1 ~ 0
    p = 1 / (1 + np.exp(-z)); y = (rng.uniform(size=n) < p).astype(float)
    st, a, b, _ = L.slope_intercept(p, y)
    check('calibrated data give slope near 1 and intercept near 0', abs(b - 1) < 0.06 and abs(a) < 0.1, f'{a:.4f},{b:.4f}')


def test_stats():
    x = -np.arange(1, 9) / 1000.0
    check('sign-flip p for 8/8 negative equals 2/256', abs(L.exact_signflip_p(x) - 2 / 256) < 1e-15)
    check('sign-flip p equals 1 for a zero-mean symmetric vector', L.exact_signflip_p(np.array([1., -1, 2, -2])) == 1.0)
    rng = np.random.default_rng(3)
    v = rng.normal(0.01, 0.02, 8)
    m, sd, lo, hi = L.t_interval(v)
    tlo, thi = sps.t.interval(0.95, 7, loc=v.mean(), scale=sps.sem(v))
    check('t interval matches scipy', abs(lo - tlo) < 1e-9 and abs(hi - thi) < 1e-9)
    b1 = L.boot_interval(v, np.random.default_rng(7)); b2 = L.boot_interval(v, np.random.default_rng(7))
    check('bootstrap reproducible with the same generator', b1 == b2)
    check('bootstrap interval brackets the mean', b1[0] <= v.mean() <= b1[1])
    check('holm known values', np.allclose(L.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))


def test_recovery():
    r = np.arange(1, 61)
    d = np.zeros(60)
    d[20:40] = -0.03
    d[40:] = -0.03 * np.exp(-(r[40:] - 40) / 2.0)          # monotone exponential return
    rec = L.recovery(d, 0.003)
    first = int(r[40:][np.abs(d[40:]) <= 0.003][0])
    check('t_enter = first round within margin (monotone decay)', rec['t_enter'] == first, f"{rec['t_enter']} vs {first}")
    check('t_sustain = t_enter for monotone decay', rec['t_sustain'] == first)
    check('n_up = 0 for monotone decay', rec['n_up'] == 0)
    check('no crossings for one-sided decay', rec['n_cross'] == 0)
    check('t_half for e^(-t/2): first round with ratio <= 0.5 is 42', rec['t_half'] == 42, str(rec['t_half']))
    d2 = d.copy(); d2[45] = -0.01                            # re-excursion at round 46
    rec2 = L.recovery(d2, 0.003)
    check('re-excursion delays t_sustain past it', rec2['t_sustain'] == 47 and rec2['t_enter'] == first,
          f"{rec2['t_enter']},{rec2['t_sustain']}")
    check('re-excursion counted in n_up', rec2['n_up'] >= 1)
    d3 = np.zeros(60); d3[20:40] = -0.03; d3[40:] = 0.002 * (-1) ** np.arange(20)   # oscillation inside the margin
    rec3 = L.recovery(d3, 0.003)
    check('oscillation: immediate entry at 41', rec3['t_enter'] == 41 and rec3['t_sustain'] == 41)
    check('oscillation: 19 crossings', rec3['n_cross'] == 19, str(rec3['n_cross']))
    check('oscillation: overshoot = 0.002 (opposite side of a negative effect)', abs(rec3['overshoot'] - 0.002) < 1e-15)
    d4 = np.zeros(60); d4[20:] = -0.03                      # never returns
    rec4 = L.recovery(d4, 0.003)
    check('never returns -> times are None', rec4['t_enter'] is None and rec4['t_sustain'] is None and rec4['t_half'] is None)
    check('d_out_mean correct', abs(rec4['d_out_mean'] + 0.03) < 1e-15)


def test_all_metrics_pairing():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.02, 0.6, 3000).astype(np.float32); y = (rng.uniform(size=3000) < p).astype(np.float32)
    m1, m2 = L.all_metrics(p, y), L.all_metrics(p.copy(), y)
    check('identical inputs give exactly identical metrics (pairing check basis)',
          all((m1[k] == m2[k]) or (isinstance(m1[k], float) and math.isnan(m1[k]) and math.isnan(m2[k])) for k in m1))
    check('abs_citl = |citl|', m1['abs_citl'] == abs(m1['citl']))


def main():
    for t in (test_basic_metrics, test_ece, test_slope_fits, test_stats, test_recovery, test_all_metrics_pairing):
        try:
            t()
        except Exception as e:  # a crashing test is a failed test
            RESULTS.append((False, f'{t.__name__} raised', repr(e)))
    for ok, name, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  [{detail}]' if detail and not ok else ''))
    nfail = sum(1 for ok, _, _ in RESULTS if not ok)
    print(f'\n{len(RESULTS)} tests, {nfail} failed')
    return 0 if nfail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
