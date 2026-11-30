"""Protocol v4: shared code for the v4 scripts (paths, gates, statistics, metrics, per-round corrections).

Statistics, metrics and the per-round correction code are copied from v3/analyze_C1.py (frozen v3.1 implementation:
exact two-sided sign-flip over 2^n, t-based 95% intervals, ECE with 10 equal-mass bins, Brier, calibration slope,
top-decile offset, net benefit with p >= t positive, AUROC; corrections RAW, LA, FIR, FPS, FTS, MMT, FIR-5, FIR-1 fitted
at every saved round through recalibrators.py). The only generalisation: analyze_run() records the paired quantities
mean_r(|C_LA(r)| - |C_X(r)|) for X in RAW, FIR, MMT (v3 recorded LA-RAW and LA-FIR), the shift delta_req(r) that brings
the mean prediction on each evaluation set to its prevalence (protocol v4 Section 2; descriptive only), and optional
per-group offsets (D2 per-client offsets).

Paths: project_paths(root) gives every project-root path; dry runs pass a synthetic root outside the project.
Read-only (protocol v4.1 Section 10): results_v2/, results_v3/, results_validation/, results_centralized_A3/,
results_alpha*/, gc2_logs*/, gr*/ and amendment*/. Every v4 output path lies under results_v4/; project_paths() checks
that none of them falls inside a read-only folder.
freeze_gate() also checks that clarification_log_v4.md and check_proposition.py equal their hashes in the freeze record.
"""
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent                  # .../brfss_2025/v4
REAL_ROOT = HERE.parent
IST = timezone(timedelta(hours=5, minutes=30))
PROTOCOL_FILE = 'protocol_v4.1_FINAL.md'                 # the freeze record names the file actually frozen
CHECK_PROPOSITION_SHA256 = '8cda2ba9207d972269d59cbf6e72e5d3275a74dd24695dc4611741c9f4902d3b'   # protocol v4.1 S3
READ_ONLY = ('results_v2', 'results_v3', 'results_validation', 'results_centralized_A3', 'results_alpha*', 'gc2_logs*',
             'gr*', 'amendment*')
METHODS = ['RAW', 'LA', 'FIR', 'FPS', 'FTS', 'MMT', 'FIR-5', 'FIR-1']
FITTED = ['FIR', 'FPS', 'FTS', 'MMT', 'FIR-5', 'FIR-1']
AUROC_CHECKED = METHODS[1:]
THRESHOLDS = [round(k / 100, 2) for k in range(5, 41)]
NB_REPORT = (0.10, 0.20, 0.30)
PAIRS = ('RAW', 'FIR', 'MMT')                            # |C_LA| - |C_X|
T975 = {7: 2.364624252, 19: 2.093024054}
N_CLIENTS = 10
V4_SCRIPTS = ('core_v4.py', 'recalibrators.py', 'subgroups_v4.py', 'make_v4_covariate_partition.py', 'train_D2.py',
              'run_D2_batch.py', 'write_prelaunch_D2.py', 'write_v4_outputs_record.py', 'analyze_D2.py', 'holm_v4.py',
              'synthetic_D1.py', 'analyze_D3_subgroups.py', 'analyze_D4_outage.py', 'redraw_fig3.py', 'dryrun_v4.py',
              'test_v4.py')


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = load_module('recalibrators')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def now_ist():
    return datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


# ------------------------------------------------------------------------------------------------ paths
def project_paths(dry_root=None):
    """All project-root paths. dry_root: synthetic tree for --dry-run (must be outside the real project root)."""
    if dry_root is None:
        root, dry = REAL_ROOT, False
    else:
        root = Path(dry_root).resolve()
        if root == REAL_ROOT or REAL_ROOT in root.parents or any(p.startswith('results_v') for p in root.parts):
            raise SystemExit('REFUSED: --dry-run root must be outside the project root and outside results_v*/')
        dry = True
    v4 = root / 'results_v4'
    p = {'root': root, 'dry_run': dry, 'v4': v4,
         'freeze': root / 'v4_freeze_record.json', 'clarif': root / 'clarification_log_v4.md',
         'data': root / 'results_validation' / 'brfss_processed.npz',
         'preprocessor': root / 'results_validation' / 'preprocessor.joblib',
         'metadata': root / 'results_validation' / 'metadata.json',
         'E': root / 'results_v2' / 'data' / 'E_2023_processed.npz',
         'v1_split': root / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz',
         'model': root.parents[1] / 'src' / 'model.py' if not dry else root / 'src' / 'model.py',
         'parts': v4 / 'partitions', 'D1': v4 / 'D1', 'D2': v4 / 'D2', 'D3': v4 / 'D3', 'D4': v4 / 'D4', 'D5': v4 / 'D5',
         'v3_C1': root / 'results_v3' / 'C1', 'v3_parts': root / 'results_v3' / 'partitions',
         'v1_slope': root / 'results_alpha' / 'confirm_analysis',
         'v1_runs': root / 'results_alpha',
         'r4_per_cell': root / 'gr4_random4_analysis_2026-10-31' / 'random4_per_cell.csv',
         'gr12_series': root / 'gr12_absolute_calibration_2026-11-01' / 'out' / 'per_cell_round_series.csv',
         'check_prop': root / 'check_proposition.py'}
    for k in ('v4', 'parts', 'D1', 'D2', 'D3', 'D4', 'D5'):
        if is_read_only(root, p[k]):
            raise SystemExit(f'REFUSED: output path {p[k]} lies in a read-only folder')
    if dry:
        man = root / 'dry_run_manifest.json'
        p['manifest'] = json.loads(man.read_text()) if man.exists() else {}
    return p


def is_read_only(root, path):
    """True if path lies inside one of the read-only folders (READ_ONLY patterns, first level below root)."""
    import fnmatch
    try:
        rel = Path(path).resolve().relative_to(Path(root).resolve())
    except ValueError:
        return False
    return bool(rel.parts) and any(fnmatch.fnmatch(rel.parts[0], pat) for pat in READ_ONLY)


class Gate:
    """PASS/FAIL checks; the first FAIL stops the script."""

    def __init__(self):
        self.checks = []

    def __call__(self, cond, msg):
        self.checks.append(('PASS' if cond else 'FAIL', msg))
        print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
        if not cond:
            raise SystemExit(f'GATE FAILED: {msg}')

    @property
    def n_pass(self):
        return sum(c[0] == 'PASS' for c in self.checks)


def freeze_gate(P, script_name, gate):
    """Every v4 analysis script: its own hash and the protocol hash equal v4_freeze_record.json; dry-run flags agree."""
    frz = json.loads(P['freeze'].read_text(encoding='utf-8'))
    me = sha256(HERE / script_name)
    gate(frz['scripts_sha256'].get(script_name) == me, f'{script_name} unchanged since the v4 freeze ({me[:12]})')
    gate(frz['scripts_sha256'].get('core_v4.py') == sha256(HERE / 'core_v4.py')
         and frz['scripts_sha256'].get('recalibrators.py') == sha256(HERE / 'recalibrators.py'),
         'core_v4.py and recalibrators.py unchanged since the v4 freeze')
    gate(sha256(P['root'] / frz['protocol_file']) == frz['protocol_sha256'], f'{frz["protocol_file"]} matches the v4 freeze record')
    gate(sha256(P['clarif']) == frz['clarification_log_sha256'], 'clarification_log_v4.md matches the v4 freeze record')
    gate(sha256(P['check_prop']) == frz['check_proposition_sha256'] == CHECK_PROPOSITION_SHA256,
         'check_proposition.py matches the v4 freeze record and protocol Section 3')
    gate(bool(frz.get('dry_run', False)) == P['dry_run'],
         f'freeze record is a {"dry-run" if P["dry_run"] else "real"} record, as this mode requires')
    return frz, me


# ------------------------------------------------------------------------------------------------ statistics (v3)
def exact_signflip_p(x, chunk_bits=16):
    """Exact two-sided sign-flip p over all 2^n assignments (n <= 22) - verbatim from v3/analyze_C1.py."""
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
    """Verbatim from v3/analyze_C1.py."""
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


def ev_index(y_val):
    """v1 EVAL rule (rng 20251014), verbatim from v3/analyze_C1.py."""
    rs = np.random.default_rng(20251014)
    ei = []
    for cls in (0, 1):
        ix = np.flatnonzero(y_val.astype(int) == cls)
        rs.shuffle(ix)
        ei.append(ix[len(ix) // 2:])
    return np.sort(np.concatenate(ei))


# ------------------------------------------------------------------------------------------------ metrics (v3)
def set_metrics(zm, y):
    """Verbatim from v3/analyze_C1.py: metrics of sigmoid(zm) against y."""
    zm = np.asarray(zm, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N = len(y)
    p = rc.sigmoid(zm)
    order = np.argsort(zm, kind='stable')
    ps, ys = p[order], y[order]
    bins = np.array_split(np.arange(N), 10)
    ece = float(sum(len(b) / N * abs(ps[b].mean() - ys[b].mean()) for b in bins))
    top = bins[-1]
    tail_pos = np.concatenate([np.cumsum(ys[::-1])[::-1], [0.0]])
    nb = {}
    for t in THRESHOLDS:
        k = int(np.searchsorted(ps, t, side='left'))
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


def fit_round(z_cal, y_cal, cal_offsets, sub_pos, z_train, train_offsets, delta_la, target_pi, methods=None):
    """Verbatim from v3/analyze_C1.py, with an optional subset of methods (D3 uses LA, FIR, MMT only)."""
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
    if methods is not None:
        fits = {k: v for k, v in fits.items() if k in methods}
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


def delta_req(z, y):
    """Logit shift that brings mean sigmoid(z + delta) to mean y on an evaluation set (descriptive; v4 Section 2)."""
    try:
        return rc.fit_mmt([rc.Client(z)], float(np.mean(y)))['delta']
    except Exception:
        return float('nan')


def analyze_run(L, y_cal, sub_pos, train_n, train_pos, eval_sets, groups=None, group_methods=('RAW', 'LA', 'MMT'),
                methods=None):
    """One run (v3 analyze_run, generalised). groups: optional {set name: (labels array, list of group ids)}; for those
    sets the per-group offset of each method in group_methods is recorded per round (D2 per-client offsets).
    Window values are means over the saved rounds; a failed fit in any round makes that window value NaN."""
    methods = methods or METHODS
    delta_la = rc.la_delta(train_n, train_pos)
    target = rc.pi_all(train_n, train_pos)
    R = L['cal'].shape[0]
    per_round, fits = [], []
    for i in range(R):
        spec, diag = fit_round(L['cal'][i].astype(np.float64), y_cal, L['cal_offsets'], sub_pos,
                               L['train'][i].astype(np.float64), L['train_offsets'], delta_la, target,
                               methods=[m for m in methods if m in FITTED])
        fits.append({'round_index': i, **diag})
        rec, grp, dreq = {}, {}, {}
        for sname, y in eval_sets.items():
            z = L[sname][i].astype(np.float64)
            rec[sname] = {}
            dreq[sname] = delta_req(z, y)
            for m in methods:
                zm = transform(z, spec[m])
                rec[sname][m] = set_metrics(zm, y) if zm is not None else None
            if groups and sname in groups:
                lab, ids = groups[sname]
                grp[sname] = {}
                for m in group_methods:
                    zm = transform(z, spec[m])
                    grp[sname][m] = ({g: float(rc.sigmoid(zm[lab == g]).mean() - y[lab == g].mean()) for g in ids}
                                     if zm is not None else None)
        per_round.append({'spec': spec, 'metrics': rec, 'groups': grp, 'delta_req': dreq})
    fitted_here = [m for m in methods if m in FITTED]
    run = {'g_a': rc.g_a_all(train_n, train_pos), 'delta_LA': delta_la, 'pi_All_train': target, 'fits': fits,
           'per_round': per_round,
           'n_failed_rounds': {m: sum(pr['spec'][m][0] == 'fail' for pr in per_round) for m in fitted_here}}
    nanm = lambda v: float(np.mean(v)) if all(np.isfinite(v)) else float('nan')
    for key in [k for k in ('FIR', 'FIR-5', 'FIR-1', 'MMT') if k in methods]:
        run[f'delta_{key}'] = nanm([pr['spec'][key][1] if pr['spec'][key][0] == 'shift' else np.nan for pr in per_round])
    run['window'] = {}
    for sname in eval_sets:
        w = {}
        for m in methods:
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
        for x in PAIRS:
            if x in methods:
                w[('LA-' + x, 'paired')] = float(np.mean(absC('LA') - absC(x)))
        for m in [m for m in AUROC_CHECKED if m in methods]:
            d = [abs(pr['metrics'][sname][m]['auroc'] - pr['metrics'][sname]['RAW']['auroc'])
                 for pr in per_round if pr['metrics'][sname][m] is not None]
            w[(m, 'max_abs_auroc_diff_vs_RAW')] = float(np.max(d)) if len(d) == len(per_round) else float('nan')
        w[('RAW', 'delta_req')] = nanm([pr['delta_req'][sname] for pr in per_round])
        w[('RAW', 'delta_req_over_delta_LA')] = (w[('RAW', 'delta_req')] / delta_la if delta_la != 0 else float('nan'))
        if groups and sname in groups:
            lab, ids = groups[sname]
            for m in group_methods:
                for g in ids:
                    vals = [pr['groups'][sname][m][g] if pr['groups'][sname][m] is not None else np.nan for pr in per_round]
                    w[(m, f'group_offset_{g}')] = nanm(vals)
        run['window'][sname] = w
    return run


def run_input_counts_check(cell_clients_record, train_n):
    return train_n == [c['train_n'] for c in cell_clients_record]


def write_csv(path, rows, fields=None):
    import csv
    fields = fields or list(rows[0])
    with open(path, 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
