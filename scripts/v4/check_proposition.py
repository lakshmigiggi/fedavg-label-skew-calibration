"""Numerical check of Proposition A.1 (FedAvg fixed point under label shift).

Synthetic data only; no BRFSS data or v2 outputs are read.
Case 1 (assumptions hold): Gaussian class-conditionals with shared covariance,
so the pooled log-odds is exactly linear and p(x|y) is identical across clients.
Case 2 (assumption broken): class-conditional means differ by client
(covariate shift within class), so label counts alone do not determine the shift.
"""
import json
import sys

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    return np.log(p / (1.0 - p))


def fit_lr(X, y, iters=100, tol=1e-12):
    """Unregularised logistic regression by Newton's method; returns [w..., b]."""
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    th = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = sigmoid(Xb @ th)
        g = Xb.T @ (y - p)
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb
        step = np.linalg.solve(H, g)
        th += step
        if np.max(np.abs(step)) < tol:
            break
    return th


def make_client(rng, n, prev, d, mu1, shift=None):
    n1 = rng.binomial(n, prev)
    n0 = n - n1
    m0 = np.zeros(d) if shift is None else shift
    m1 = mu1 if shift is None else mu1 + shift
    X = np.vstack([rng.normal(m0, 1.0, (n0, d)), rng.normal(m1, 1.0, (n1, d))])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    return X, y


def fedsgd(clients, steps=4000, lr=0.5):
    """Gradient averaging with size weights = gradient descent on the pooled loss."""
    d = clients[0][0].shape[1]
    th = np.zeros(d + 1)
    N = sum(len(y) for _, y in clients)
    for _ in range(steps):
        g = np.zeros_like(th)
        for X, y in clients:
            Xb = np.hstack([X, np.ones((len(y), 1))])
            g += Xb.T @ (y - sigmoid(Xb @ th))
        th += lr * g / N
    return th


def run(case, seed):
    rng = np.random.default_rng(seed)
    d, K = 4, 10
    mu1 = np.array([1.0, 0.6, 0.3, 0.0])
    prevs = rng.uniform(0.03, 0.45, K)
    sizes = rng.integers(20000, 80000, K)
    clients = []
    for k in range(K):
        shift = None
        if case == "covariate_shift":
            shift = rng.normal(0.0, 0.4, d)
        clients.append(make_client(rng, int(sizes[k]), prevs[k], d, mu1, shift))
    n = np.array([len(y) for _, y in clients], float)
    w = n / n.sum()
    p_k = np.array([y.mean() for _, y in clients])
    pi = float((w * p_k).sum())
    g_a = float((w * logit(p_k)).sum() - logit(pi))

    local = np.array([fit_lr(X, y) for X, y in clients])
    th_avg = (w[:, None] * local).sum(0)          # FedAvg fixed point with full local convergence
    Xp = np.vstack([X for X, _ in clients])
    yp = np.concatenate([y for _, y in clients])
    th_pool = fit_lr(Xp, yp)
    th_sgd = fedsgd(clients)

    Xb = np.hstack([Xp, np.ones((len(yp), 1))])
    mean_avg = float(sigmoid(Xb @ th_avg).mean())
    mean_la = float(sigmoid(Xb @ th_avg - g_a).mean())
    mean_pool = float(sigmoid(Xb @ th_pool).mean())
    mean_sgd = float(sigmoid(Xb @ th_sgd).mean())
    return {
        "case": case, "seed": seed, "pi": pi, "g_a": g_a,
        "intercept_gap_avg_minus_pool": float(th_avg[-1] - th_pool[-1]),
        "max_abs_slope_gap": float(np.max(np.abs(th_avg[:-1] - th_pool[:-1]))),
        "offset_fedavg": mean_avg - pi,
        "offset_fedavg_LA": mean_la - pi,
        "offset_pooled": mean_pool - pi,
        "offset_fedsgd": mean_sgd - pi,
    }


if __name__ == "__main__":
    out = [run(c, s) for c in ("label_shift", "covariate_shift") for s in range(5)]
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for r in out:
        print(f"{r['case']:15s} s={r['seed']} g_a={r['g_a']:+.4f} "
              f"b_avg-b_pool={r['intercept_gap_avg_minus_pool']:+.4f} "
              f"slope_gap={r['max_abs_slope_gap']:.4f} "
              f"off_avg={r['offset_fedavg']:+.4f} off_LA={r['offset_fedavg_LA']:+.4f} "
              f"off_pool={r['offset_pooled']:+.5f} off_sgd={r['offset_fedsgd']:+.5f}")
