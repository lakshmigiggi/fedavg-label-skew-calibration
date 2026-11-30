"""Baseline A: centralised temperature scaling, fitted on the validation FIT half and scored on the EVAL half. Read-only.

This is a CENTRALISED CEILING (it uses pooled validation labels), not a federated calibrator.
Reads, per run folder <root>/seed_<S>/ :  config.json, standard/history.csv, standard/labels_and_split.npz
(keys y_val, fit_idx, ev_idx), standard/round_probs.npz (keys probs_eval, probs_fit, rounds).
It takes NO data directory and opens NO checkpoint, NO brfss_processed.npz, NO X_* array, NO test array.
It trains nothing, runs no forward pass, and writes ONLY into --out-dir, which must not exist (created exclusively).

Per checkpoint round R in 20,40,41,45,50,60 (and only those):
  z = logit(raw probability); fit one scalar a = 1/T > 0 by minimising the FIT-half log-loss of sigmoid(a*z) against FIT
  labels (convex in a; deterministic golden-section search); score sigmoid(a*z) on the EVAL half with the same
  calibration_metrics as run_fedavg_control_v8.py. No intercept is fitted (that would be Platt scaling, which is NOT
  included). A temperature rescales the logit around zero (probability 0.5). It is a confidence correction, not an
  intercept correction: with a low prevalence (most logits below 0) it can move the mean prediction as a side effect,
  in either direction, but it does not remove a prior (intercept) shift; synthetic test T5 quantifies this.
Rows: raw (a=1), TS, and the existing o/g families copied from history.csv for side-by-side comparison.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CKPT_ROUNDS = (20, 40, 41, 45, 50, 60)
EPS = 1e-7
A_LO, A_HI = 1e-2, 1e2
ALLOWED_NPZ = {'labels_and_split.npz': {'y_val', 'fit_idx', 'ev_idx', 'heldout'},
               'round_probs.npz': {'probs_eval', 'probs_fit', 'rounds'}}


def logit_clip(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logloss(z, y):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def calibration_metrics(y, probs, bins=10):
    """Identical to run_fedavg_control_v8.calibration_metrics."""
    y = np.asarray(y).astype(np.float64)
    edges = np.quantile(probs, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, probs, side='right') - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - y[m].mean())
    return {'brier': float(np.mean((probs - y) ** 2)), 'ece': float(ece),
            'mean_pred': float(probs.mean()), 'prevalence': float(y.mean())}


def fit_scale(probs_fit, y_fit, iters=200):
    """a = 1/T minimising FIT log-loss of sigmoid(a*z). Uses ONLY the two arguments (the leakage tests rely on this)."""
    y_fit = np.asarray(y_fit, dtype=np.float64)
    if not set(np.unique(y_fit)) <= {0.0, 1.0}:
        raise ValueError('labels must be 0/1')
    if y_fit.min() == y_fit.max():
        raise ValueError('FIT labels contain a single class; temperature is not identifiable')
    z = logit_clip(probs_fit)
    if np.ptp(z) < 1e-9:
        raise ValueError('FIT probabilities are constant; temperature is not identifiable')
    f = lambda a: logloss(a * z, y_fit)
    lo, hi = A_LO, A_HI
    g = (np.sqrt(5) - 1) / 2
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
    a = 0.5 * (lo + hi)
    if a < A_LO * 1.001 or a > A_HI / 1.001:
        raise ValueError(f'scale a={a} at the search boundary [{A_LO},{A_HI}]')
    return float(a), f(a), f(1.0)


def score(probs_eval, y_eval, a):
    pe = sigmoid(a * logit_clip(probs_eval))
    m = calibration_metrics(y_eval, pe)
    return {'citl': m['mean_pred'] - m['prevalence'], 'ece': m['ece'], 'brier': m['brier'], 'mean_pred': m['mean_pred'],
            'eval_logloss': logloss(a * logit_clip(probs_eval), np.asarray(y_eval, dtype=np.float64))}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def read_npz(path, allowed):
    """Reads only the named allowed keys."""
    out = {}
    with np.load(path, allow_pickle=False) as d:
        for k in d.files:
            if k not in allowed:
                raise KeyError(f'{path}: unexpected key {k}')
        for k in allowed:
            if k in d.files:
                out[k] = d[k]
    return out


def process_run(arm, seed, run_dir):
    run_dir = Path(run_dir)
    mode_dir = run_dir / 'standard'
    checks = []

    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        if not ok:
            raise RuntimeError(f'CHECK FAILED [{arm} seed {seed}] {name} {detail}')
    cfg = json.loads((run_dir / 'config.json').read_text())
    chk('config test_data_loaded is False', cfg.get('test_data_loaded') is False)
    chk('seed matches', int(cfg['args']['seed']) == seed, str(cfg['args'].get('seed')))
    ls = read_npz(mode_dir / 'labels_and_split.npz', ALLOWED_NPZ['labels_and_split.npz'])
    chk('labels_and_split has no test keys', not any('test' in k for k in ls))
    rp = read_npz(mode_dir / 'round_probs.npz', ALLOWED_NPZ['round_probs.npz'])
    y_val, fit_idx, ev_idx = ls['y_val'].astype(np.float64), ls['fit_idx'], ls['ev_idx']
    chk('FIT and EVAL halves are disjoint', len(np.intersect1d(fit_idx, ev_idx)) == 0)
    chk('FIT and EVAL indices in range', fit_idx.min() >= 0 and ev_idx.min() >= 0 and max(fit_idx.max(), ev_idx.max()) < len(y_val))
    chk('saved shapes match the split', rp['probs_eval'].shape[1] == len(ev_idx) and rp['probs_fit'].shape[1] == len(fit_idx)
        and rp['probs_eval'].shape[0] == rp['probs_fit'].shape[0] == len(rp['rounds']))
    chk('probabilities finite and in [0,1]', np.isfinite(rp['probs_eval']).all() and np.isfinite(rp['probs_fit']).all()
        and rp['probs_eval'].min() >= 0 and rp['probs_eval'].max() <= 1)
    y_fit, y_ev = y_val[fit_idx], y_val[ev_idx]            # the ONLY place labels are split
    with open(mode_dir / 'history.csv', newline='', encoding='utf-8') as f:
        hist = {int(h['round']): h for h in csv.DictReader(f)}
    rounds = [int(x) for x in rp['rounds']]
    rows = []
    for R in CKPT_ROUNDS:
        chk(f'round {R} in saved arrays and history', R in rounds and R in hist)
        i = rounds.index(R)
        a, nll_ts, nll_raw = fit_scale(rp['probs_fit'][i], y_fit)
        base = {'arm': arm, 'seed': seed, 'round': R, 'T': 1.0 / a, 'a_inv_T': a, 'fit_logloss_raw': nll_raw,
                'fit_logloss_ts': nll_ts, 'pi_FIT': float(y_fit.mean()), 'pi_EVAL': float(y_ev.mean())}
        for variant, aa in (('raw', 1.0), ('TS', a)):
            s = score(rp['probs_eval'][i], y_ev, aa)
            rows.append({**base, 'variant': variant, **s})
        h = hist[R]
        for fam in ('o', 'g'):
            if f'pc{fam}_mean_pred' in h:
                rows.append({**base, 'variant': f'existing_{fam}', 'citl': float(h[f'pc{fam}_mean_pred']) - float(y_ev.mean()),
                             'ece': float(h[f'pc{fam}_ece']), 'brier': float('nan'), 'mean_pred': float('nan'),
                             'eval_logloss': float('nan')})
    hashes = {str(p): sha256(p) for p in (mode_dir / 'labels_and_split.npz', mode_dir / 'round_probs.npz',
                                           mode_dir / 'history.csv', run_dir / 'config.json')}
    return rows, checks, hashes


COLS = ['arm', 'seed', 'round', 'variant', 'T', 'a_inv_T', 'citl', 'ece', 'brier', 'mean_pred', 'eval_logloss',
        'fit_logloss_raw', 'fit_logloss_ts', 'pi_FIT', 'pi_EVAL']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True, metavar='NAME=RUN_ROOT')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 52, 62, 72, 82])
    ap.add_argument('--out-dir', required=True, help='must NOT exist; created exclusively')
    ap.add_argument('--dry-check', action='store_true', help='run every check, write nothing')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f'refusing: {out} already exists')
    if not out.parent.is_dir():
        sys.exit(f'parent folder missing: {out.parent}')
    all_rows, all_checks, all_hashes = [], [], {}
    for spec in a.arm:
        name, _, root = spec.partition('=')
        for s in a.seeds:
            rows, checks, hashes = process_run(name, s, Path(root) / f'seed_{s}')
            all_rows += rows
            all_checks += [(name, s) + c for c in checks]
            all_hashes.update(hashes)
    if a.dry_check:
        print(f'dry check passed: {len(all_checks)} checks, {len(all_rows)} rows; nothing written')
        return 0
    out.mkdir(parents=False, exist_ok=False)
    with open(out / 'baseline_a_scores.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS, restval='')
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, '') for k in COLS})
    with open(out / 'baseline_a_checks.txt', 'x', encoding='utf-8') as f:
        for c in all_checks:
            f.write(f'{"PASS" if c[3] else "FAIL"}  arm={c[0]} seed={c[1]}  {c[2]} {c[4]}\n')
        f.write(f'\nscript_sha256 {sha256(__file__)}\nrounds scored (only these): {list(CKPT_ROUNDS)}\n'
                f'method: one scalar temperature per round, fitted on FIT labels only, scored on EVAL; no intercept (no Platt)\n'
                f'files read (sha256):\n')
        for p, h in sorted(all_hashes.items()):
            f.write(f'  {h}  {p}\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
