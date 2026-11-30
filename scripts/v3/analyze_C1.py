"""Protocol v3, Block C1 analysis. Written and hashed before any C1 run; executed ONCE, after all 60 runs exit 0.

Implements protocol v3:
  Section 2  corrections RAW, LA, FIR, FPS, FTS, MMT and FIR-5 / FIR-1, each fitted separately at every round
             r = 41..60 on the saved predictions (recalibrators.py; FIR/FPS/FTS/MMT through per-client sums only).
             LA and MMT's target use the training-portion label counts; FIR/FPS/FTS use the calibration sets only.
             Offset C(r) = mean_i sigmoid(z_i(r)) - mean_i y_i on the evaluation set.
  Section 5  H5: per run Q = mean_{r=41..60} (|C_LA(r)| - |C_RAW(r)|) on E; seed value = mean of Q over alpha (n = 20).
             H6: per run N = mean_{r=41..60} (|C_LA(r)| - |C_FIR(r)|) on E; seed value = mean over alpha; margin 0.005;
                 test statistic N - 0.005.
             Exact two-sided sign-flip tests over all 2^20 assignments; t-based 95% intervals (t_0.975,19).
             Unadjusted p values and unadjusted criteria are reported here; the Holm step is holm_v3.py.
             Pre-specified sensitivity: H5 and H6 on the 2025 EVAL half, same definitions.
  Failed fits (v3.1 Section 5): H5 uses no fitted recalibrator. If FIR fails in any round of any run, H6 (and its EVAL
             sensitivity) is "not evaluable" and treated as not met, with the number of failed FIR fits and of runs
             affected; in the Holm step H6 then enters with p = 1 (holm_v3.py). For descriptives a failed fit makes
             that method NaN for that run. Seed-level (mean over alpha) rows drop the whole seed for that method if
             any of its alpha runs is NaN, and report the number of seeds dropped (clarification 16); per-alpha rows
             use every run that has a value and report the number excluded. No re-fitting with other settings.
  Descriptive (E and EVAL; seed means with t-intervals, no tests), all eight methods: offsets; ECE (10 equal-mass bins
             by sorted predicted risk), Brier, calibration slope (logistic slope of y on the method's own logit),
             top-decile offset (top equal-mass bin); net benefit (p >= t positive) at 0.10/0.20/0.30 and over
             0.05-0.40 (step 0.01); AUROC, with every corrected method checked against RAW (all monotone in z; FPS
             when a > 0); delta_LA vs delta_FIR per run; correlation of g_a with the RAW offset across the 60 runs;
             results by alpha.
Refuses unless the protocol matches v3_freeze_record.json, every script/input hash equals C1_prelaunch_record.json,
and run_log.json shows all 60 runs complete with exit code 0, unchanged scripts and inputs. Refuses if analysis/ exists.
Reads: run outputs, y_train, y_val (to select the v1 EVAL half), E labels. Never the test split. Fits nothing on E/EVAL.
--dry-run ROOT (pre-freeze dry run only): all project-root paths re-based to ROOT (synthetic layout outside the project,
with dry_run_manifest.json giving the synthetic E / validation sizes); requires run_log and run configs that are
marked dry-run, and the real (default) mode refuses anything marked dry-run.
"""
import csv
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent              # .../brfss_2025/v3
BRFSS = HERE.parent
V2 = BRFSS / 'results_v2'
V3 = BRFSS / 'results_v3'
C1 = V3 / 'C1'
FREEZE = BRFSS / 'v3_freeze_record.json'
PRELAUNCH = C1 / 'C1_prelaunch_record.json'
RUN_LOG = C1 / 'run_log.json'
OUT = C1 / 'analysis'
PART_RECORD = V3 / 'partitions' / 'partition_record.json'
DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
E_FILE = V2 / 'data' / 'E_2023_processed.npz'
V1_SPLIT = BRFSS / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz'
SEEDS = list(range(302, 493, 10))
ALPHAS = ['0.2', '0.5', '1']
ROUNDS = list(range(41, 61))
METHODS = ['RAW', 'LA', 'FIR', 'FPS', 'FTS', 'MMT', 'FIR-5', 'FIR-1']
FITTED = ['FIR', 'FPS', 'FTS', 'MMT', 'FIR-5', 'FIR-1']
AUROC_CHECKED = METHODS[1:]                          # every corrected method is checked against RAW
MARGIN = 0.005
THRESHOLDS = [round(k / 100, 2) for k in range(5, 41)]
NB_REPORT = (0.10, 0.20, 0.30)
T975 = {7: 2.364624252, 19: 2.093024054}          # scipy.stats.t.ppf(0.975, df); other df (descriptives with
                                                   # excluded seeds) via scipy
N_CLIENTS = 10
N_E, POS_E, N_VAL = 418492, 59786, 34254
DRY_RUN = False
IST = timezone(timedelta(hours=5, minutes=30))
CHECKS = []


def rebase(root):
    """Pre-freeze dry run only: point every project-root path at ROOT (outside the project)."""
    global BRFSS, V2, V3, C1, FREEZE, PRELAUNCH, RUN_LOG, OUT, PART_RECORD, DATA_FILE, E_FILE, V1_SPLIT
    global N_E, POS_E, N_VAL, DRY_RUN
    root = Path(root).resolve()
    real = HERE.parent
    if 'results_v3' in root.parts or root == real or real in root.parents:
        raise SystemExit('REFUSED: --dry-run root must be outside the project root')
    BRFSS, V2, V3 = root, root / 'results_v2', root / 'results_v3'
    C1 = V3 / 'C1'
    FREEZE, PRELAUNCH, RUN_LOG, OUT = BRFSS / 'v3_freeze_record.json', C1 / 'C1_prelaunch_record.json', \
        C1 / 'run_log.json', C1 / 'analysis'
    PART_RECORD = V3 / 'partitions' / 'partition_record.json'
    DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
    E_FILE = V2 / 'data' / 'E_2023_processed.npz'
    V1_SPLIT = BRFSS / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz'
    man = json.loads((BRFSS / 'dry_run_manifest.json').read_text())
    N_E, POS_E, N_VAL = man['N_E'], man['POS_E'], man['N_VAL']
    DRY_RUN = True


def _load_recalibrators():
    spec = importlib.util.spec_from_file_location('recalibrators', HERE / 'recalibrators.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load_recalibrators()


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def check(cond, msg):
    CHECKS.append(('PASS' if cond else 'FAIL', msg))
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond:
        raise SystemExit(f'GATE FAILED: {msg}')


# ------------------------------------------------------------------------------------------------ statistics
def exact_signflip_p(x, chunk_bits=16):
    """Exact two-sided sign-flip p over all 2^n assignments (n <= 22): share of assignments whose |mean| is
    >= |observed mean| - 1e-15 (same rule as g1a_lib.exact_signflip_p, enumerated in chunks)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if not 1 <= n <= 22:
        raise ValueError('exact sign-flip needs 1..22 values')
    obs = abs(x.mean()) - 1e-15
    total = 1 << n
    shifts = np.arange(n, dtype=np.uint32)
    count = 0
    step = 1 << min(chunk_bits, n)
    for start in range(0, total, step):
        ints = np.arange(start, min(start + step, total), dtype=np.uint32)
        signs = 1.0 - 2.0 * ((ints[:, None] >> shifts) & 1).astype(np.float64)
        count += int((np.abs(signs @ x / n) >= obs).sum())
    return count / total


def t975(df):
    if df in T975:
        return T975[df]
    from scipy.stats import t
    return float(t.ppf(0.975, df))


def t_interval(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    h = t975(n - 1) * sd / math.sqrt(n)
    return m, sd, m - h, m + h


def describe(x, with_p=False, exclude_nonfinite=False):
    """Seed-level summary. Tests (with_p) require all values finite. With exclude_nonfinite (descriptives only),
    non-finite seed values are dropped and counted in n_excluded."""
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    n_exc = int((~fin).sum())
    nan_row = {'n': int(fin.sum()), 'n_excluded': n_exc, 'mean': float('nan'), 'sd': float('nan'), 't_lo': float('nan'),
               't_hi': float('nan'), 'n_neg': '', 'n_pos': '', 'min': float('nan'), 'max': float('nan'),
               'signflip_p': ''}
    if n_exc and (with_p or not exclude_nonfinite):
        return {**nan_row, 'note': f'{n_exc} non-finite value(s)'}
    x = x[fin]
    if len(x) < 2:
        return {**nan_row, 'note': 'fewer than 2 finite values'}
    m, sd, lo, hi = t_interval(x)
    d = {'n': len(x), 'n_excluded': n_exc, 'mean': m, 'sd': sd, 't_lo': lo, 't_hi': hi, 'n_neg': int((x < 0).sum()),
         'n_pos': int((x > 0).sum()), 'min': float(x.min()), 'max': float(x.max())}
    d['signflip_p'] = exact_signflip_p(x) if with_p else ''
    if n_exc:
        d['note'] = f'{n_exc} value(s) excluded because of failed fits'
    return d


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float('nan')


# ------------------------------------------------------------------------------------------------ metrics
def set_metrics(zm, y):
    """Metrics of predictions sigmoid(zm) against labels y (float64). zm are the method's (transformed) logits."""
    zm = np.asarray(zm, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N = len(y)
    p = rc.sigmoid(zm)
    order = np.argsort(zm, kind='stable')
    ps, ys = p[order], y[order]
    bins = np.array_split(np.arange(N), 10)                       # 10 equal-mass bins by predicted risk
    ece = float(sum(len(b) / N * abs(ps[b].mean() - ys[b].mean()) for b in bins))
    top = bins[-1]
    tail_pos = np.concatenate([np.cumsum(ys[::-1])[::-1], [0.0]])  # tail_pos[k] = sum(ys[k:])
    nb = {}
    for t in THRESHOLDS:
        k = int(np.searchsorted(ps, t, side='left'))              # treated: predicted risk >= t
        tp = float(tail_pos[k])
        fp = float(N - k - tp)
        nb[t] = tp / N - fp / N * t / (1 - t)
    try:
        fit = rc.fit_fps([rc.Client(zm, y)])
        slope = fit['a'] if fit['converged'] else float('nan')
    except Exception:
        slope = float('nan')
    return {'offset': float(p.mean() - y.mean()), 'ece': ece, 'brier': float(np.mean((p - y) ** 2)),
            'cal_slope': slope, 'top_decile_offset': float(ps[top].mean() - ys[top].mean()),
            'auroc': float(roc_auc_score(y, zm)), 'nb': nb}


def fit_round(z_cal, y_cal, cal_offsets, sub_pos, z_train, train_offsets, delta_la, target_pi):
    """All recalibrators for one round. z_cal/y_cal concatenated over clients (cal_offsets); sub_pos[name][c] = positions
    of client c's CAL5/CAL1 rows inside its calibration slice. Returns {method: transform spec}, diagnostics."""
    cl = [rc.Client(z_cal[cal_offsets[c]:cal_offsets[c + 1]], y_cal[cal_offsets[c]:cal_offsets[c + 1]])
          for c in range(N_CLIENTS)]
    spec, diag = {'RAW': ('shift', 0.0), 'LA': ('shift', delta_la)}, {}
    fits = {
        'FIR': lambda: rc.fit_fir(cl),
        'FPS': lambda: rc.fit_fps(cl),
        'FTS': lambda: rc.fit_fts(cl),
        'MMT': lambda: rc.fit_mmt([rc.Client(z_train[train_offsets[c]:train_offsets[c + 1]]) for c in range(N_CLIENTS)],
                                  target_pi)}
    for name, key in (('FIR-5', 'cal5'), ('FIR-1', 'cal1')):
        sub = []
        for c in range(N_CLIENTS):
            zc = z_cal[cal_offsets[c]:cal_offsets[c + 1]]
            yc = y_cal[cal_offsets[c]:cal_offsets[c + 1]]
            pos = sub_pos[key][c]
            sub.append(rc.Client(zc[pos], yc[pos]))
        fits[name] = (lambda s=sub: rc.fit_fir(s))
    for name, f in fits.items():
        try:
            r = f()
            diag[name] = r
            if name == 'FPS':
                spec[name] = ('platt', (r['a'], r['b'])) if r['converged'] else ('fail', None)
            elif name == 'FTS':
                spec[name] = ('temp', r['T'])
            else:
                spec[name] = ('shift', r['delta'])
        except Exception as ex:                                  # recorded, never silently dropped
            diag[name] = {'failed': repr(ex)}
            spec[name] = ('fail', None)
    return spec, diag


def transform(z, sp):
    kind, v = sp
    if kind == 'shift':
        return rc.apply_shift(z, v)
    if kind == 'platt':
        return rc.apply_platt(z, *v)
    if kind == 'temp':
        return rc.apply_temp(z, v)
    return None


def analyze_run(L, y_cal, sub_pos, train_n, train_pos, eval_sets):
    """One run. L: dict of logits arrays (rounds x rows) 'cal', 'train', and one per evaluation set; y_cal: labels of
    the concatenated calibration rows; train_n/train_pos: training-portion counts per client; eval_sets: {name: y}.
    Returns per-round records and run-level window means (rounds 41-60)."""
    delta_la = rc.la_delta(train_n, train_pos)
    target = rc.pi_all(train_n, train_pos)
    R = L['cal'].shape[0]
    per_round, fits = [], []
    for i in range(R):
        spec, diag = fit_round(L['cal'][i].astype(np.float64), y_cal, L['cal_offsets'], sub_pos,
                               L['train'][i].astype(np.float64), L['train_offsets'], delta_la, target)
        fits.append({'round_index': i, **{k: v for k, v in diag.items()}})
        rec = {}
        for sname, y in eval_sets.items():
            z = L[sname][i].astype(np.float64)
            rec[sname] = {}
            for m in METHODS:
                zm = transform(z, spec[m])
                rec[sname][m] = set_metrics(zm, y) if zm is not None else None
        per_round.append({'spec': spec, 'metrics': rec})
    run = {'g_a': rc.g_a_all(train_n, train_pos), 'delta_LA': delta_la, 'pi_All_train': target, 'fits': fits,
           'per_round': per_round,
           'n_failed_rounds': {m: sum(pr['spec'][m][0] == 'fail' for pr in per_round) for m in FITTED}}
    nanm = lambda v: float(np.mean(v)) if all(np.isfinite(v)) else float('nan')
    for key in ('FIR', 'FIR-5', 'FIR-1', 'MMT'):
        run[f'delta_{key}'] = nanm([pr['spec'][key][1] if pr['spec'][key][0] == 'shift' else np.nan for pr in per_round])
    run['FPS_a'] = nanm([pr['spec']['FPS'][1][0] if pr['spec']['FPS'][0] == 'platt' else np.nan for pr in per_round])
    run['FPS_b'] = nanm([pr['spec']['FPS'][1][1] if pr['spec']['FPS'][0] == 'platt' else np.nan for pr in per_round])
    run['FTS_T'] = nanm([pr['spec']['FTS'][1] if pr['spec']['FTS'][0] == 'temp' else np.nan for pr in per_round])
    run['window'] = {}
    for sname in eval_sets:
        w = {}
        for m in METHODS:
            ok = all(pr['metrics'][sname][m] is not None for pr in per_round)
            for met in ('offset', 'ece', 'brier', 'cal_slope', 'top_decile_offset', 'auroc'):
                w[(m, met)] = (float(np.mean([pr['metrics'][sname][m][met] for pr in per_round])) if ok else float('nan'))
            for t in THRESHOLDS:
                w[(m, f'nb_{t:.2f}')] = (float(np.mean([pr['metrics'][sname][m]['nb'][t] for pr in per_round]))
                                         if ok else float('nan'))
            w[(m, 'abs_offset')] = (float(np.mean([abs(pr['metrics'][sname][m]['offset']) for pr in per_round]))
                                    if ok else float('nan'))
        absC = lambda m: np.array([abs(pr['metrics'][sname][m]['offset']) if pr['metrics'][sname][m] is not None
                                   else np.nan for pr in per_round])
        w[('H5', 'Q')] = float(np.mean(absC('LA') - absC('RAW')))
        w[('H6', 'N')] = float(np.mean(absC('LA') - absC('FIR')))
        for m in AUROC_CHECKED:
            d = [abs(pr['metrics'][sname][m]['auroc'] - pr['metrics'][sname]['RAW']['auroc'])
                 for pr in per_round if pr['metrics'][sname][m] is not None]
            w[(m, 'max_abs_auroc_diff_vs_RAW')] = float(np.max(d)) if len(d) == len(per_round) else float('nan')
        run['window'][sname] = w
    return run


def seed_values(runs, sname, key):
    """Seed value = mean over alpha of the run-level window mean. If any alpha run of the seed is NaN (failed fit),
    the seed value is NaN, i.e. the whole seed is dropped for that method (clarification 16)."""
    return np.array([float(np.mean([runs[(a, s)]['window'][sname][key] for a in ALPHAS])) for s in SEEDS])


def n_runs_nan(runs, sname, key):
    return int(sum(not np.isfinite(runs[c]['window'][sname][key]) for c in runs))


def hypotheses(Q, N, n_fir_failed_fits=0, n_fir_failed_runs=0):
    """H5 and H6 quantities from seed values (n = 20). Unadjusted p; Holm is applied in holm_v3.py.
    v3.1 Section 5: if FIR failed in any run, H6 is not evaluable (treated as not met) and no test is computed."""
    h5 = describe(Q, with_p=True)
    h5['unadjusted_criteria'] = {'mean_lt_0': bool(h5['mean'] < 0), 't_hi_lt_0': bool(h5['t_hi'] < 0)}
    fails = {'n_failed_FIR_fits': int(n_fir_failed_fits), 'n_runs_with_failed_FIR': int(n_fir_failed_runs)}
    if n_fir_failed_fits > 0:
        h6 = {'evaluable': False, 'status': 'not evaluable (treated as not met)', **fails, 'margin': MARGIN,
              'signflip_p': None, 'N': None, 'N_minus_margin': None, 'unadjusted_criteria': None, 'interval_for_N': None}
        return h5, h6
    nd = describe(N)
    nm = describe(np.asarray(N) - MARGIN, with_p=True)
    h6 = {'evaluable': True, **fails, 'N': nd, 'N_minus_margin': nm, 'margin': MARGIN,
          'unadjusted_criteria': {'N_t_hi_lt_margin': bool(nd['t_hi'] < MARGIN),
                                  'mean_N_minus_margin_lt_0': bool(nm['mean'] < 0)},
          'signflip_p': nm['signflip_p'],
          'interval_for_N': ('below 0' if nd['t_hi'] < 0 else 'above 0' if nd['t_lo'] > 0 else 'includes 0')}
    return h5, h6


def ev_index(y_val):
    rs = np.random.default_rng(20251014)
    ei = []
    for cls in (0, 1):
        ix = np.flatnonzero(y_val.astype(int) == cls)
        rs.shuffle(ix)
        ei.append(ix[len(ix) // 2:])
    return np.sort(np.concatenate(ei))


def self_test():
    x = np.array([-0.05, -0.04, -0.06, -0.03, -0.05, -0.045, -0.055, -0.035])
    assert abs(exact_signflip_p(x) - 2 / 256) < 1e-15
    assert exact_signflip_p(np.array([1, -1, 1, -1, 1, -1, 1, -1.0])) == 1.0
    assert abs(exact_signflip_p(-np.arange(1, 21) / 100.0) - 2 / 2 ** 20) < 1e-18
    m, sd, lo, hi = t_interval(np.arange(20.0))
    assert abs((hi - m) - 2.093024054 * sd / math.sqrt(20)) < 1e-12
    print('self-test PASS', flush=True)


# ------------------------------------------------------------------------------------------------ main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    if a.dry_run is not None:
        rebase(a.dry_run)
    if OUT.exists():
        print('REFUSED: analysis/ exists (the C1 analysis is executed once)')
        return 2
    self_test()
    me = sha256(Path(__file__))
    pre = json.loads(PRELAUNCH.read_text(encoding='utf-8'))
    check(pre['scripts']['analyze_C1.py'] == me, f'analyze_C1.py unchanged since pre-launch record ({me[:12]})')
    check(pre['scripts']['recalibrators.py'] == sha256(HERE / 'recalibrators.py'), 'recalibrators.py unchanged')
    frz = json.loads(FREEZE.read_text(encoding='utf-8'))
    proto = BRFSS / frz['protocol_file']
    check(sha256(proto) == frz['sha256'] == pre['protocol_sha256'], f'{frz["protocol_file"]} matches v3_freeze_record.json')
    log = json.loads(RUN_LOG.read_text(encoding='utf-8'))
    jobs = sorted((r['alpha'], r['seed']) for r in log['runs'])
    check(log['n_runs'] == 60 and jobs == sorted((a, s) for a in ALPHAS for s in SEEDS),
          'run_log: 60 runs, every (alpha, seed) exactly once')
    check(log['all_exit_zero'] and all(r['exit_code'] == 0 for r in log['runs']), 'run_log: all 60 runs exit code 0')
    check(log['all_script_unchanged'] and log['inputs_unchanged'] and all(r['inputs_unchanged'] for r in log['runs']),
          'run_log: training script and inputs unchanged before/after every run and across the batch')
    check(log['train_script_sha256_at_start'] == pre['scripts']['train_C1.py']
          and log['driver_sha256'] == pre['scripts']['run_C1_batch.py'], 'run_log: train and driver hashes = pre-launch')
    check(log['smoke'] == {'rounds': None, 'jobs': None} and not log.get('smoke_test_flag_used', False),
          'run_log: full batch, --smoke-test never used')
    check(log['input_sha256'] == pre['inputs'], 'run_log: batch input hashes equal pre-launch record')
    check(bool(log.get('dry_run', False)) == DRY_RUN and bool(pre.get('dry_run', False)) == DRY_RUN,
          f'run_log and pre-launch record are {"dry-run" if DRY_RUN else "real (not dry-run)"} records, as this mode requires')

    with np.load(DATA_FILE, allow_pickle=False) as d:
        y_val = d['y_val'].astype(np.float64).reshape(-1)
        y_train = d['y_train'].astype(np.float64).reshape(-1)
    with np.load(E_FILE, allow_pickle=False) as d:
        y_E = d['y_E'].astype(np.float64).reshape(-1)
    ev = ev_index(y_val)
    with np.load(V1_SPLIT, allow_pickle=False) as z:
        check(np.array_equal(z['ev_idx'], ev), 'EVAL half re-derived (rng 20251014) equals protocol-v1 ev_idx')
    check(len(y_E) == N_E and int(y_E.sum()) == POS_E and len(y_val) == N_VAL,
          f'E n = {N_E:,} ({POS_E:,} positive); validation split n = {N_VAL:,}')
    y_EV = y_val[ev]
    eval_sets = {'E': y_E, 'EVAL': y_EV}
    prec = json.loads(PART_RECORD.read_text())

    runs = {}
    for a in ALPHAS:
        for s in SEEDS:
            tag = f'a{a} s{s}'
            rd = C1 / 'runs' / f'a{a}' / f'seed_{s}'
            cfg = json.loads((rd / 'config.json').read_text())
            cell = prec['cells'][f'a{a}/seed{s}']
            check(not cfg['smoke_test'] and cfg['rounds'] == 60 and cfg['saved_rounds'] == [41, 60]
                  and cfg['torch_threads'] == 1 and not cfg['test_data_loaded'] and cfg['inputs_unchanged']
                  and cfg['sha256_start'] == cfg['sha256_end'] and bool(cfg.get('dry_run_stub', False)) == DRY_RUN,
                  f'{tag}: full run, 1 thread, no test, inputs unchanged, {"dry-run stub" if DRY_RUN else "real training"} output')
            check(cfg['sha256_start']['train_C1.py'] == pre['scripts']['train_C1.py']
                  and cfg['sha256_start']['brfss_processed.npz'] == pre['inputs']['brfss_processed.npz']
                  and cfg['sha256_start']['E_2023_processed.npz'] == pre['inputs']['E_2023_processed.npz']
                  and cfg['sha256_start']['model.py'] == pre['inputs']['model.py']
                  and cfg['sha256_start']['partition'] == cell['dirichlet_sha256'] == pre['inputs'][f'dirichlet a{a}/seed{s}']
                  and cfg['sha256_start']['holdout'] == cell['holdout_sha256'] == pre['inputs'][f'holdout a{a}/seed{s}'],
                  f'{tag}: script, data, E, model, partition and hold-out hashes equal pre-launch record')
            hold = V3 / 'partitions' / cell['holdout_file']
            with np.load(hold, allow_pickle=False) as h:
                tr = [h[f'client_{c}_train_indices'] for c in range(N_CLIENTS)]
                cal = [h[f'client_{c}_cal_indices'] for c in range(N_CLIENTS)]
                c5 = [h[f'client_{c}_cal5_indices'] for c in range(N_CLIENTS)]
                c1 = [h[f'client_{c}_cal1_indices'] for c in range(N_CLIENTS)]
            sub_pos = {'cal5': [np.searchsorted(cal[c], c5[c]) for c in range(N_CLIENTS)],
                       'cal1': [np.searchsorted(cal[c], c1[c]) for c in range(N_CLIENTS)]}
            check(all(np.array_equal(cal[c][sub_pos[k][c]], (c5 if k == 'cal5' else c1)[c])
                      for k in sub_pos for c in range(N_CLIENTS)), f'{tag}: CAL5 and CAL1 located inside the calibration sets')
            train_n = [len(t) for t in tr]
            train_pos = [int(y_train[t].sum()) for t in tr]
            check(train_n == cfg['train_portion_sizes'] and train_pos == cfg['train_portion_positives']
                  and train_n == [x['train_n'] for x in cell['clients']], f'{tag}: training-portion counts reproduce')
            with np.load(rd / 'round_logits.npz', allow_pickle=False) as z:
                L = {'cal': z['logits_cal'], 'train': z['logits_train'], 'E': z['logits_E'],
                     'EVAL': z['logits_val'][:, ev], 'cal_offsets': z['cal_offsets'], 'train_offsets': z['train_offsets']}
                rounds, cal_index, train_index = z['rounds'], z['cal_index'], z['train_index']
            check(np.array_equal(rounds, np.arange(41, 61)) and L['cal'].shape == (20, len(cal_index))
                  and L['train'].shape == (20, len(train_index)) and L['E'].shape == (20, N_E)
                  and L['EVAL'].shape == (20, len(ev)) and all(np.isfinite(L[k]).all() for k in ('cal', 'train', 'E', 'EVAL'))
                  and np.array_equal(cal_index, np.concatenate(cal)) and np.array_equal(train_index, np.concatenate(tr)),
                  f'{tag}: rounds 41-60 of finite logits on calibration sets, training portions, E and EVAL')
            runs[(a, s)] = analyze_run(L, y_train[cal_index], sub_pos, train_n, train_pos, eval_sets)
            for sname in eval_sets:
                for m in METHODS:
                    for r in runs[(a, s)]['per_round']:
                        r['metrics'][sname][m] = (None if r['metrics'][sname][m] is None else
                                                  {k: v for k, v in r['metrics'][sname][m].items() if k != 'nb'} |
                                                  {f'nb_{t:.2f}': r['metrics'][sname][m]['nb'][t] for t in NB_REPORT})
            print(f'{tag}: analysed', flush=True)
            del L

    write_outputs(runs, eval_sets, me, frz, y_train)
    return 0


def write_outputs(runs, eval_sets, me, frz, y_train):
    fail_fits = {m: int(sum(r['n_failed_rounds'][m] for r in runs.values())) for m in FITTED}
    fail_runs = {m: int(sum(r['n_failed_rounds'][m] > 0 for r in runs.values())) for m in FITTED}
    H = {}
    for sname in eval_sets:
        H[sname] = hypotheses(seed_values(runs, sname, ('H5', 'Q')), seed_values(runs, sname, ('H6', 'N')),
                              fail_fits['FIR'], fail_runs['FIR'])
    rows = []
    for sname in eval_sets:
        groups = [('mean over alpha', None)] + [(f'alpha={a}', a) for a in ALPHAS]
        keys = [(m, met) for m in METHODS for met in ('offset', 'abs_offset', 'ece', 'brier', 'cal_slope',
                                                       'top_decile_offset', 'auroc')]
        keys += [(m, f'nb_{t:.2f}') for m in METHODS for t in THRESHOLDS]
        keys += [(m, 'max_abs_auroc_diff_vs_RAW') for m in AUROC_CHECKED] + [('H5', 'Q'), ('H6', 'N')]
        for gname, a in groups:
            for key in keys:
                if a is None:
                    v = seed_values(runs, sname, key)              # seeds with a failed alpha run are dropped
                    nr = n_runs_nan(runs, sname, key)
                else:
                    v = np.array([runs[(a, s)]['window'][sname][key] for s in SEEDS])
                    nr = int((~np.isfinite(v)).sum())
                rows.append({'set': sname, 'group': gname, 'method': key[0], 'quantity': key[1],
                             'role': 'descriptive', 'n_runs_failed_fit': nr,
                             **describe(v, exclude_nonfinite=True)})
    run_rows = []
    for (a, s), r in runs.items():
        row = {'alpha': a, 'seed': s, 'g_a_all_train': r['g_a'], 'delta_LA': r['delta_LA'], 'pi_All_train': r['pi_All_train'],
               'delta_FIR_mean': r['delta_FIR'], 'delta_FIR5_mean': r['delta_FIR-5'], 'delta_FIR1_mean': r['delta_FIR-1'],
               'delta_MMT_mean': r['delta_MMT'], 'FPS_a_mean': r['FPS_a'], 'FPS_b_mean': r['FPS_b'],
               'FTS_T_mean': r['FTS_T'],
               **{f'n_failed_rounds_{m}': r['n_failed_rounds'][m] for m in FITTED},
               'FPS_not_converged': sum(1 for f in r['fits'] if isinstance(f.get('FPS'), dict) and f['FPS'].get('converged') is False)}
        for sname in eval_sets:
            row[f'{sname}_Q'] = r['window'][sname][('H5', 'Q')]
            row[f'{sname}_N'] = r['window'][sname][('H6', 'N')]
            for m in METHODS:
                row[f'{sname}_offset_{m}'] = r['window'][sname][(m, 'offset')]
        run_rows.append(row)
    cells = [(a, s) for a in ALPHAS for s in SEEDS]
    corr = {f'g_a vs RAW offset, {k} (60 runs)': pearson([runs[c]['g_a'] for c in cells],
                                                          [runs[c]['window'][k][('RAW', 'offset')] for c in cells])
            for k in eval_sets}
    corr['delta_LA vs delta_FIR (60 runs)'] = pearson([runs[c]['delta_LA'] for c in cells], [runs[c]['delta_FIR'] for c in cells])
    dla = [float(np.mean([runs[(a, s)]['delta_LA'] - runs[(a, s)]['delta_FIR'] for a in ALPHAS])) for s in SEEDS]
    dla_fir = describe(np.array(dla), exclude_nonfinite=True)      # seeds with a failed FIR run dropped
    OUT.mkdir(parents=True)
    flds = ['set', 'group', 'method', 'quantity', 'role', 'n_runs_failed_fit', 'n', 'n_excluded', 'mean', 'sd', 't_lo',
            't_hi', 'n_neg', 'n_pos', 'min', 'max', 'signflip_p', 'note']
    with open(OUT / 'C1_results.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=flds)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / 'C1_per_run.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(run_rows[0]))
        w.writeheader()
        for r in run_rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / 'C1_per_round.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        mets = ['offset', 'ece', 'brier', 'cal_slope', 'top_decile_offset', 'auroc'] + [f'nb_{t:.2f}' for t in NB_REPORT]
        w.writerow(['alpha', 'seed', 'set', 'round', 'method'] + mets)
        for (a, s), r in runs.items():
            for i, pr in enumerate(r['per_round']):
                for sname in eval_sets:
                    for m in METHODS:
                        d = pr['metrics'][sname][m]
                        w.writerow([a, s, sname, ROUNDS[i], m] + ([repr(float(d[k])) for k in mets] if d else ['nan'] * len(mets)))
    with open(OUT / 'C1_fits_per_round.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['alpha', 'seed', 'round', 'method', 'parameters_or_failure'])
        for (a, s), r in runs.items():
            for i, fit in enumerate(r['fits']):
                for m, v in fit.items():
                    if m != 'round_index':
                        w.writerow([a, s, ROUNDS[i], m, json.dumps(v)])
    with open(OUT / 'C1_per_seed.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['seed'] + [f'{k}_{q}' for k in eval_sets for q in ('Q', 'N')])
        sv = {k: (seed_values(runs, k, ('H5', 'Q')), seed_values(runs, k, ('H6', 'N'))) for k in eval_sets}
        for i, s in enumerate(SEEDS):
            w.writerow([s] + [repr(float(sv[k][j][i])) for k in eval_sets for j in (0, 1)])
    prev = {k: float(v.mean()) for k, v in eval_sets.items()}
    res = {'script': 'analyze_C1.py', 'script_sha256': me, 'recalibrators_sha256': sha256(HERE / 'recalibrators.py'),
           'run_at': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), 'protocol_file': frz['protocol_file'],
           'protocol_sha256': frz['sha256'], 'checks_passed': sum(c[0] == 'PASS' for c in CHECKS), 'checks': CHECKS,
           'H5_primary_E': H['E'][0], 'H6_primary_E': H['E'][1],
           'sensitivity_EVAL': {'H5': H['EVAL'][0], 'H6': H['EVAL'][1]},
           'note': 'p values are unadjusted; success requires Holm-adjusted p <= 0.05 (holm_v3.py).',
           'dry_run': DRY_RUN,
           'failed_fits': {'rule': 'v3.1 Section 5 and clarifications 15-16: FIR failure in any run -> H6 not evaluable '
                                   '(not met; p = 1 in Holm); descriptives: seed dropped for that method if any alpha '
                                   'run failed (count reported), per-alpha rows use every run with a value; no re-fitting',
                           'n_failed_round_fits_by_method': fail_fits, 'n_runs_with_a_failed_fit_by_method': fail_runs},
           'delta_LA_minus_delta_FIR_seed_level': dla_fir, 'correlations': corr,
           'prevalence': {'training_2025_all_rows': float(y_train.mean()), 'EVAL_2025': prev['EVAL'], 'E_2023': prev['E']}}
    (OUT / 'C1_H5_H6_and_decision.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != 'checks'}, indent=1))


if __name__ == '__main__':
    sys.exit(main())
