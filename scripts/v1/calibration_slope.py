"""Calibration slope and intercept-at-slope-1 (confirmatory protocol v1, section 6). Read-only on all inputs.

WHAT IT ESTIMATES (per arm x seed x round, EVAL half only)
  z = logit(clip(p, 1e-7, 1-1e-7)) in float64 (as Baseline A).
  slope fit      : maximum-likelihood fit of  P(y=1) = sigmoid(a + b*z)  on the EVAL rows  -> b (calibration slope),
                   a (intercept given the fitted slope), Hessian standard errors se_b, se_a, covariance cov_ab.
  intercept fit  : maximum-likelihood fit of  P(y=1) = sigmoid(a1 + z)  (slope fixed at 1)  -> a1 ("calibration-in-the-large"
                   on the logit scale), se_a1. a1 is the logit shift that makes the mean prediction equal the EVAL prevalence.
  Reading: b < 1 means the model's logits are too extreme (over-confident); b > 1 too moderate. a1 > 0 means the model
  under-predicts on average; a1 < 0 over-predicts. (These are the usual logistic-recalibration definitions.)

WHAT IT DOES NOT ESTABLISH
  * It is DESCRIPTIVE. The standard errors treat the EVAL rows as independent draws with the model and the FIT/EVAL split
    held fixed. They do not include variation over seeds, partitions or initialisation, and the split is one fixed constant
    (20251014), so validation-sampling variance is not captured. Inference across seeds uses the per-seed values, in the
    analysis defined by the protocol, not these standard errors.
  * b and a1 are NOT the share-removed or CITL metrics of the protocol and are not a significance test.
  * A single slope does not show where in the probability range miscalibration occurs (see the reliability tables / ECE).
  * Pure logit-shift corrections (families o, j, v, f, g, B1, B2) leave b UNCHANGED (b is invariant to adding a constant to
    z; only a changes by -b*shift). So for those families the slope equals the raw slope; they are not scored here.
    A temperature (Baseline A) rescales z by A, so b becomes b/A. Only raw and TS are scored by this script; any other
    corrected prediction must be scored by calling slope_fit / intercept_fit on the corrected probabilities, with its
    parameters fitted on FIT only.
  * Non-identifiable or non-convergent cases (one class, constant z, separation) return status != 'ok' and NaN values.
    They are reported, never imputed.

NUMERICS (deterministic; no randomness anywhere)
  Newton-Raphson with step halving on the log-likelihood, start (a, b) = (0, 1) (the identity), gradient tolerance 1e-10 on
  the MEAN log-likelihood gradient (sum / n; the protocol does not say sum or mean, this is the stated reading), at most
  100 iterations, at most 50 halvings per step. The Hessian at the solution is the observed information (sum scale).
  Constant z means np.ptp(z) < 1e-9 (same threshold as Baseline A's fit_scale). Separation (all negatives' z <= all
  positives' z, or the reverse) means the MLE does not exist: status 'separation'. Steps are accepted if the NLL does not
  rise by more than a 1e-12 relative rounding allowance.

INPUTS (nothing else is opened): <arm root>/seed_<S>/config.json, standard/labels_and_split.npz (y_val, fit_idx, ev_idx,
  heldout), standard/round_probs.npz (probs_eval, probs_fit, rounds). baseline_a_temperature_scaling.py is IMPORTED after a
  SHA-256 check (read_npz and fit_scale are reused, not copied). It never opens brfss_processed.npz, any X_* / y_train array,
  any checkpoint (*.pt) or any test-named file or key. It trains nothing.
OUTPUT: --out-dir must not exist; created exclusively; every file opened with mode 'x':
  slope_scores.csv, slope_checks.txt, slope_report.txt.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EPS = 1e-7
GRAD_TOL = 1e-10
MAX_ITER = 100
MAX_HALVINGS = 50
F_TOL = 1e-12          # rounding allowance when accepting a step (relative to 1 + |NLL|); without it float noise in the
                       # NLL near the optimum rejects valid Newton steps
PTP_MIN = 1e-9
ROUNDS_ALL = 60
CKPT_ROUNDS = (20, 40, 41, 45, 50, 60)
EXPECTED_SHA = {'baseline_a_temperature_scaling.py': 'd75b4b3cada458fd2ea37ebd681447578751ccaeef929214e61181a4513cffa3'}
FORBIDDEN_NAME_PARTS = ('test', 'ckpt', 'brfss_processed', '.pt')
COLS = ['alpha', 'arm', 'seed', 'round', 'variant', 'n_eval', 'n_pos', 'status', 'b', 'se_b', 'a', 'se_a', 'cov_ab', 'iters',
        'a1', 'se_a1', 'status_a1', 'ts_A']
NAN = float('nan')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def guard(path):
    name = Path(path).name.lower()
    bad = [p for p in FORBIDDEN_NAME_PARTS if p in name]
    if bad:
        raise PermissionError(f'refusing to open {path}: forbidden name part {bad}')
    return Path(path)


def load_module(name, expected_sha, folder):
    path = guard(Path(folder) / name)
    got = sha256(path)
    if got != expected_sha:
        raise RuntimeError(f'{name}: sha256 {got} != expected {expected_sha}; refusing to import a changed file')
    spec = importlib.util.spec_from_file_location(f'_slope_{Path(name).stem}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, got


# ----------------------------------------------------------------------------- core estimators
def logit64(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _validate(p, y):
    p = np.asarray(p)
    y = np.asarray(y)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y):
        raise ValueError('p and y must be 1-D arrays of equal length')
    if len(p) == 0:
        raise ValueError('empty input')
    p = p.astype(np.float64)
    y = y.astype(np.float64)
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError('probabilities must be finite and in [0, 1]')
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError('labels must be 0/1')
    return p, y


def _nll(t, X, y):
    eta = X @ t
    return float(np.sum(np.logaddexp(0.0, eta) - y * eta))


def _sigmoid(eta):
    return 0.5 * (1.0 + np.tanh(0.5 * eta))      # overflow-free


def _newton(X, y, theta0):
    """Newton-Raphson with step halving. Returns (theta, hessian, iters, ok)."""
    n = len(y)
    th = np.array(theta0, dtype=np.float64)
    f = _nll(th, X, y)
    for it in range(MAX_ITER + 1):
        mu = _sigmoid(X @ th)
        g = X.T @ (mu - y)                       # gradient of the NLL (sum scale)
        W = mu * (1.0 - mu)
        H = (X * W[:, None]).T @ X
        if np.max(np.abs(g)) / n < GRAD_TOL:
            return th, H, it, True
        if it == MAX_ITER:
            break
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return th, H, it, False
        if not np.isfinite(step).all():
            return th, H, it, False
        s = 1.0
        for _ in range(MAX_HALVINGS + 1):
            new = th - s * step
            fn = _nll(new, X, y)
            if np.isfinite(fn) and fn <= f + F_TOL * (1.0 + abs(f)):
                break
            s /= 2.0
        else:
            return th, H, it, False              # no improving step: stalled
        th, f = new, fn
    return th, H, MAX_ITER, False


def _degenerate(y, z):
    if y.min() == y.max():
        return 'one_class'
    if np.ptp(z) < PTP_MIN:
        return 'constant_z'
    z0, z1 = z[y == 0], z[y == 1]
    if z0.max() <= z1.min() or z1.max() <= z0.min():
        return 'separation'          # the 1-D logistic MLE does not exist (complete or quasi-complete separation)
    return None


def slope_fit(p, y):
    """Fit sigmoid(a + b z). Returns dict(status, b, se_b, a, se_a, cov_ab, iters). Never imputes."""
    p, y = _validate(p, y)
    z = logit64(p)
    bad = _degenerate(y, z)
    out = {'status': bad or 'ok', 'b': NAN, 'se_b': NAN, 'a': NAN, 'se_a': NAN, 'cov_ab': NAN, 'iters': 0}
    if bad:
        return out
    X = np.stack([np.ones_like(z), z], axis=1)
    th, H, it, ok = _newton(X, y, [0.0, 1.0])
    out['iters'] = it
    if not ok:
        out['status'] = 'nonconverged'
        return out
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        out['status'] = 'singular_hessian'
        return out
    if not (np.diag(cov) > 0).all():
        out['status'] = 'singular_hessian'
        return out
    out.update(a=float(th[0]), b=float(th[1]), se_a=float(math.sqrt(cov[0, 0])), se_b=float(math.sqrt(cov[1, 1])),
               cov_ab=float(cov[0, 1]))
    return out


def intercept_fit(p, y):
    """Fit sigmoid(a1 + z) (slope fixed at 1). Returns dict(status_a1, a1, se_a1)."""
    p, y = _validate(p, y)
    z = logit64(p)
    out = {'status_a1': 'ok', 'a1': NAN, 'se_a1': NAN}
    if y.min() == y.max():
        out['status_a1'] = 'one_class'
        return out
    if np.ptp(z) < PTP_MIN:                      # constant z is still identifiable for the intercept alone, but the
        out['status_a1'] = 'constant_z'          # protocol says stop on constant z; kept consistent with slope_fit
        return out
    # offset model: reuse Newton on the 1-parameter problem with eta = a1 + z
    n = len(y)
    a = 0.0
    f = float(np.sum(np.logaddexp(0.0, a + z) - y * (a + z)))
    for it in range(MAX_ITER + 1):
        mu = _sigmoid(a + z)
        g = float(np.sum(mu - y))
        h = float(np.sum(mu * (1.0 - mu)))
        if abs(g) / n < GRAD_TOL:
            if h <= 0:
                out['status_a1'] = 'singular_hessian'
                return out
            out['a1'] = float(a)
            out['se_a1'] = float(math.sqrt(1.0 / h))
            return out
        if it == MAX_ITER or h <= 0 or not math.isfinite(h):
            break
        step = g / h
        s = 1.0
        for _ in range(MAX_HALVINGS + 1):
            new = a - s * step
            fn = float(np.sum(np.logaddexp(0.0, new + z) - y * (new + z)))
            if math.isfinite(fn) and fn <= f + F_TOL * (1.0 + abs(f)):
                break
            s /= 2.0
        else:
            break
        a, f = new, fn
    out['status_a1'] = 'nonconverged'
    return out


# ----------------------------------------------------------------------------- run processing
def load_run(arm, seed, run_dir, bmod, chk):
    run_dir = Path(run_dir)
    mode = run_dir / 'standard'
    cfg = json.loads(guard(run_dir / 'config.json').read_text(encoding='utf-8'))
    chk(f'{arm} {seed}: config test_data_loaded is False', cfg.get('test_data_loaded') is False)
    chk(f'{arm} {seed}: config no_test is True', cfg['args'].get('no_test') is True)
    chk(f'{arm} {seed}: seed matches', int(cfg['args']['seed']) == seed, str(cfg['args'].get('seed')))
    ls = bmod.read_npz(guard(mode / 'labels_and_split.npz'), bmod.ALLOWED_NPZ['labels_and_split.npz'])
    rp = bmod.read_npz(guard(mode / 'round_probs.npz'), bmod.ALLOWED_NPZ['round_probs.npz'])
    chk(f'{arm} {seed}: no test keys in npz', not any('test' in k for k in list(ls) + list(rp)))
    y_val = np.asarray(ls['y_val'], dtype=np.float64)
    fit_idx, ev_idx = np.asarray(ls['fit_idx']), np.asarray(ls['ev_idx'])
    chk(f'{arm} {seed}: labels binary', bool(np.isin(y_val, (0.0, 1.0)).all()))
    chk(f'{arm} {seed}: FIT and EVAL disjoint', len(np.intersect1d(fit_idx, ev_idx)) == 0)
    chk(f'{arm} {seed}: split indices inside y_val', fit_idx.min() >= 0 and ev_idx.min() >= 0
        and max(fit_idx.max(), ev_idx.max()) < len(y_val))
    chk(f'{arm} {seed}: rounds array is 1..{ROUNDS_ALL}', np.array_equal(rp['rounds'], np.arange(1, ROUNDS_ALL + 1)))
    chk(f'{arm} {seed}: shapes match the split', rp['probs_eval'].shape == (ROUNDS_ALL, len(ev_idx))
        and rp['probs_fit'].shape == (ROUNDS_ALL, len(fit_idx)), f'{rp["probs_eval"].shape} {rp["probs_fit"].shape}')
    for k in ('probs_eval', 'probs_fit'):
        a = rp[k]
        chk(f'{arm} {seed}: {k} finite and in [0,1]', bool(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1))
    files = [run_dir / 'config.json', mode / 'labels_and_split.npz', mode / 'round_probs.npz']
    return {'cfg': cfg, 'y_val': y_val, 'fit_idx': fit_idx, 'ev_idx': ev_idx, 'rp': rp, 'files': files}


def score_run(alpha, arm, seed, run, bmod):
    y_fit, y_ev = run['y_val'][run['fit_idx']], run['y_val'][run['ev_idx']]
    rows = []
    for i in range(ROUNDS_ALL):
        R = i + 1
        pe = run['rp']['probs_eval'][i].astype(np.float64)
        base = {'alpha': alpha, 'arm': arm, 'seed': seed, 'round': R, 'n_eval': len(y_ev), 'n_pos': int(y_ev.sum())}
        rows.append({**base, 'variant': 'raw', 'ts_A': '', **slope_fit(pe, y_ev), **intercept_fit(pe, y_ev)})
        if R in CKPT_ROUNDS:
            pf = run['rp']['probs_fit'][i].astype(np.float64)
            try:
                A, _, _ = bmod.fit_scale(pf, y_fit)               # FIT only
            except ValueError as e:
                rows.append({**base, 'variant': 'TS', 'ts_A': NAN, 'status': f'ts_fit_failed: {e}'[:80], 'b': NAN,
                             'se_b': NAN, 'a': NAN, 'se_a': NAN, 'cov_ab': NAN, 'iters': 0, 'a1': NAN, 'se_a1': NAN,
                             'status_a1': 'ts_fit_failed'})
                continue
            pc = bmod.sigmoid(A * bmod.logit_clip(pe))
            rows.append({**base, 'variant': 'TS', 'ts_A': A, **slope_fit(pc, y_ev), **intercept_fit(pc, y_ev)})
    return rows


def fmt_cell(v):
    return repr(v) if isinstance(v, float) else v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', required=True, type=float, help='label recorded in the output (one alpha per invocation)')
    ap.add_argument('--arm', action='append', required=True, metavar='NAME=RUN_ROOT', help='outage or control')
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--out-dir', required=True, help='must NOT exist; created exclusively')
    ap.add_argument('--module-dir', default=str(HERE), help='folder holding baseline_a_temperature_scaling.py')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f'refusing: {out} already exists')
    if not out.parent.is_dir():
        sys.exit(f'parent folder missing: {out.parent}')
    bmod, bsha = load_module('baseline_a_temperature_scaling.py', EXPECTED_SHA['baseline_a_temperature_scaling.py'], a.module_dir)
    checks = []

    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        if not ok:
            raise RuntimeError(f'CHECK FAILED {name} {detail}')
    arms = {}
    for spec in a.arm:
        name, _, root = spec.partition('=')
        chk(f'arm name {name} allowed', name in ('outage', 'control'))
        chk(f'arm {name} given once', name not in arms)
        arms[name] = Path(root)
    chk('seeds are unique', len(set(a.seeds)) == len(a.seeds))
    all_rows, files = [], []
    for s in a.seeds:
        runs = {}
        for arm in arms:
            runs[arm] = load_run(arm, s, arms[arm] / f'seed_{s}', bmod, chk)
            files += runs[arm]['files']
        if len(runs) == 2:
            o, c = runs['outage'], runs['control']
            chk(f'seed {s}: y_val, fit_idx, ev_idx identical across arms', np.array_equal(o['y_val'], c['y_val'])
                and np.array_equal(o['fit_idx'], c['fit_idx']) and np.array_equal(o['ev_idx'], c['ev_idx']))
        for arm in arms:
            all_rows += score_run(a.alpha, arm, s, runs[arm], bmod)
    out.mkdir(parents=False, exist_ok=False)
    with open(out / 'slope_scores.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS, restval='')
        w.writeheader()
        for r in all_rows:
            w.writerow({k: fmt_cell(r[k]) for k in COLS})
    bad = [r for r in all_rows if r['status'] != 'ok' or r['status_a1'] != 'ok']
    with open(out / 'slope_report.txt', 'x', encoding='utf-8') as f:
        f.write(f'Calibration slope / intercept-at-slope-1, alpha {a.alpha:g}, arms {sorted(arms)}, seeds {a.seeds}.\n'
                f'{len(all_rows)} rows ({len(bad)} with a non-ok status; they are kept as NaN, never imputed).\n'
                'Descriptive only: standard errors condition on the model and the fixed FIT/EVAL split and treat EVAL rows as '
                'independent; they do not capture seed, partition, initialisation or split variance. Pure logit-shift '
                'corrections leave the slope unchanged; only raw and TS are scored here.\n')
        for r in bad[:50]:
            f.write(f"  non-ok: {r['arm']} seed {r['seed']} round {r['round']} {r['variant']}: {r['status']} / {r['status_a1']}\n")
    with open(out / 'slope_checks.txt', 'x', encoding='utf-8') as f:
        for name, ok, detail in checks:
            f.write(f'{"PASS" if ok else "FAIL"}  {name} {detail}\n')
        f.write(f'\nscript_sha256 {sha256(__file__)}\nimported baseline_a_temperature_scaling.py {bsha}\n'
                f'python {platform.python_version()} numpy {np.__version__}\n'
                f'settings eps={EPS} grad_tol={GRAD_TOL} (mean-gradient scale) max_iter={MAX_ITER} max_halvings={MAX_HALVINGS} '
                f'ptp_min={PTP_MIN} ckpt_rounds_for_TS={CKPT_ROUNDS}\nalpha {a.alpha:g}; seeds {a.seeds}\nfiles read (sha256):\n')
        for p in sorted({str(x) for x in files}):
            f.write(f'  {sha256(p)}  {p}\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
