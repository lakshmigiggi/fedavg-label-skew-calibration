"""Corollary A.3 check: closed-form g_a ~ -(1/2 - pi) tau^2 against the exact
logit-normal many-client reference, and the tau threshold rule.
No BRFSS data; pure computation. Usage: python3 -I corollary_a3.py <out_json>"""
import json, math, sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

z, w = np.polynomial.hermite_e.hermegauss(120); w = w / w.sum()

def exact_ga(pi, tau):
    if tau == 0: return 0.0
    mu = brentq(lambda m: float((w * expit(m + tau * z)).sum()) - pi, -30, 30)
    return mu - float(logit(pi))

def approx_ga(pi, tau):
    return -(0.5 - pi) * tau * tau

out = {"error_curve": {}, "thresholds": []}
for pi in (0.05, 0.10, 0.151, 0.30):
    taus = np.round(np.arange(0.05, 2.51, 0.05), 2)
    errs = [(float(t), exact_ga(pi, t), approx_ga(pi, t)) for t in taus]
    cross = next((t for t, e, a in errs if abs(a - e) / abs(e) > 0.10), None)
    out["error_curve"][str(pi)] = {"tau_rel_err_exceeds_10pct": cross,
        "rel_err": {f"{t:.2f}": abs(a - e) / abs(e) for t, e, a in errs if t in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)}}
for eps in (0.005, 0.01, 0.02):
    for pi in (0.05, 0.10, 0.15, 0.30):
        t_approx = math.sqrt(eps / ((0.5 - pi) * pi * (1 - pi)))
        t_exact = brentq(lambda t: abs(exact_ga(pi, t)) * pi * (1 - pi) - eps, 1e-3, 6)
        out["thresholds"].append({"eps": eps, "pi": pi, "tau_approx": t_approx, "tau_exact_logitnormal": t_exact})
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out["error_curve"].items():
    print("pi", k, "rel err >10% from tau", v["tau_rel_err_exceeds_10pct"], {a: round(b, 3) for a, b in v["rel_err"].items()})
for r in out["thresholds"]:
    print(f"eps {r['eps']:.3f} pi {r['pi']:.2f} tau* approx {r['tau_approx']:.2f} exact {r['tau_exact_logitnormal']:.2f}")
