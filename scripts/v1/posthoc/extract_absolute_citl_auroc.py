"""G-R12 (plan v9.5, WP-C1/C2): absolute CITL and AUROC by arm and window. Read-only; trains nothing.

Authorised 2026-11-01 (decisions D1, D2 of v9_5_revision_plan_2026-11-01.md). Post-hoc and descriptive; not prespecified.
Inputs are the saved record-level EVAL arrays of the 72 runs (24 cells x {control, H, R}), bound and hash-checked through
the frozen A2 cell manifest (r4_common.load_cells). No test split, no training, no new model outcome beyond C and AUROC.

Definitions
  C_X(r)     = mean_i p_i(r) - mean_i y_i on EVAL (validated G1a citl), arm X in {control, H, R}
  AUROC_X(r) = sklearn roc_auc_score(y_EVAL, p(r)) (same library as the training script's ranking metric)
  windows    = PRE 1-20, OUT 21-40, ER 41-50, LR 51-60; plus single rounds 20 and 40
  seed value = mean over the three alpha levels within seed (as in protocol v1); per-alpha rows are also written
  summaries  = mean, SD, t-based 95% interval, min/max and sign counts over the 8 seed values (descriptive only;
               no p-values are reported for these post-hoc quantities)
Reproduction gates (fail closed): H - control and R - control CITL window means per cell must equal the frozen
  random4_per_cell.csv values, and the seed-averaged H - control values must equal primary_summary.csv per_seed values
  (max abs diff <= 1e-12); EVAL labels identical in all runs; rounds 1-20 bit-identical across the three arms.
Writes only into a NEW --out-dir.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
sys.path.insert(0, str(BRFSS / 'gr2_random4_prep_2026-10-31'))
import r4_common as C  # noqa: E402

G1A_LIB = BRFSS / 'g1a_calibration_diagnostics_2026-10-31' / 'g1a_lib.py'
G1A_LIB_SHA = '446d08b7713a02966364cc72e19065c5ddb7ebaa3e8999eaa7d1842eb8cbe8e4'
PER_CELL = BRFSS / 'gr4_random4_analysis_2026-10-31' / 'random4_per_cell.csv'
PER_CELL_SHA = 'aea4b8ce9aa1782edaaa5ff12faeef9f00fea7b06ec16be67769ba3797a1da27'
PRIMARY = BRFSS / 'results_alpha' / 'confirm_analysis' / 'primary_confirmatory' / 'primary_summary.csv'
PRIMARY_SHA = '16b19328e0ec35863ecf7da767aa93af6c818135be3aaae0e102f2505866003e'
WINDOWS = {'PRE': (1, 20), 'OUT': (21, 40), 'ER': (41, 50), 'LR': (51, 60), 'R20': (20, 20), 'R40': (40, 40)}
ARMS = ('control', 'H', 'R')
TOL = 1e-12


def load_lib():
    if C.sha256(G1A_LIB) != G1A_LIB_SHA:
        raise C.Refuse('g1a_lib.py hash differs from the validated G1a library')
    spec = importlib.util.spec_from_file_location('g1a_lib', G1A_LIB)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wmean(x, w):
    lo, hi = WINDOWS[w]
    return float(np.mean(np.asarray(x, float)[lo - 1:hi]))


def describe(L, x):
    x = np.asarray(x, float)
    m, sd, lo, hi = L.t_interval(x)
    return {'n': len(x), 'mean': m, 'sd': sd, 't_lo': lo, 't_hi': hi, 'min': float(x.min()), 'max': float(x.max()),
            'n_neg': int((x < 0).sum()), 'n_pos': int((x > 0).sum())}


def per_round(L, pe, y):
    return np.array([L.citl(pe[t], y) for t in range(60)]), np.array([roc_auc_score(y, pe[t]) for t in range(60)])


def self_test(L):
    """Synthetic check of the window logic, CITL sign and AUROC before any real file is opened."""
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.15).astype(np.float64)
    base = np.clip(0.15 + 0.2 * (y - 0.15) + rng.normal(0, 0.05, 4000), 0.001, 0.999)
    pe = np.stack([base - (0.03 if 21 <= r <= 40 else 0.0) for r in range(1, 61)])
    c, a = per_round(L, pe, y)
    assert abs(wmean(c, 'OUT') - (c[0] - 0.03)) < 1e-9 and abs(wmean(c, 'PRE') - c[0]) < 1e-12
    assert np.allclose(a, a[0]) and 0.5 < a[0] <= 1.0          # a uniform shift leaves AUROC unchanged
    assert wmean(c, 'R40') == c[39] and wmean(c, 'R20') == c[19]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True, help='must NOT exist')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        print(f'refusing: out-dir exists: {out}')
        return 2
    checks = []

    def chk(cond, msg):
        checks.append(('PASS' if cond else 'FAIL', msg))
        if not cond:
            raise C.Refuse(msg)

    try:
        L = load_lib()
        self_test(L)
        chk(True, 'synthetic self-test passed (window means, CITL shift, AUROC invariance to a uniform shift)')
        cfg = C.real_config()
        C.verify_frozen_files(cfg)
        cells = C.load_cells(cfg)
        chk(True, 'A2 frozen files and 24 cell bindings verified (r4_common)')
        for nm, p, h in (('random4_per_cell.csv', PER_CELL, PER_CELL_SHA), ('primary_summary.csv', PRIMARY, PRIMARY_SHA)):
            chk(C.sha256(p) == h, f'{nm} SHA-256 equals the recorded value')
        ref_cell = {(r['alpha'], int(r['seed'])): r for r in csv.DictReader(open(PER_CELL, newline='', encoding='utf-8'))}
        ref_seed = {}
        for r in csv.DictReader(open(PRIMARY, newline='', encoding='utf-8')):
            if r['scope'] == 'seed_avg' and r['metric'] == 'citl':
                ref_seed[r['window']] = {int(k): float(v) for k, v in (kv.split(':') for kv in r['per_seed'].split(';'))}

        started = datetime.now(timezone.utc).isoformat()
        inputs, labels, series = {}, None, {}
        for c in cells:
            runs = {'control': c.control_run, 'H': c.h_run, 'R': C.seed_dir(cfg, c)}
            pes = {}
            for arm, d in runs.items():
                for f in ('standard/round_probs.npz', 'standard/labels_and_split.npz'):
                    inputs[cfg.rel(d / f)] = C.sha256(d / f)
                with np.load(d / 'standard' / 'labels_and_split.npz', allow_pickle=False) as z:
                    lab = (z['y_val'].copy(), z['ev_idx'].copy())
                with np.load(d / 'standard' / 'round_probs.npz', allow_pickle=False) as z:
                    pes[arm] = z['probs_eval'].copy()
                if labels is None:
                    labels = lab
                chk(all(np.array_equal(u, v) for u, v in zip(labels, lab)), f'{c.tag} {arm}: EVAL labels/split identical')
            chk(np.array_equal(pes['H'][:20], pes['control'][:20]) and np.array_equal(pes['R'][:20], pes['control'][:20]),
                f'{c.tag}: rounds 1-20 EVAL predictions bit-identical across control, H and R')
            y = labels[0][labels[1]].astype(np.float64)
            series[c.key] = {arm: per_round(L, pes[arm], y) for arm in ARMS}

        # reproduction gates
        worst = 0.0
        for c in cells:
            s, r = series[c.key], ref_cell[c.key]
            for w in ('OUT', 'ER', 'LR'):
                for arm in ('H', 'R'):
                    d = wmean(s[arm][0] - s['control'][0], w)
                    worst = max(worst, abs(d - float(r[f'D_{arm}_citl_{w}'])))
        chk(worst <= TOL, f'per-cell D_H and D_R CITL (OUT/ER/LR) reproduce random4_per_cell.csv (max |diff| {worst:.2e})')
        worst = 0.0
        for w in ('OUT', 'ER', 'LR'):
            for sd in C.SEEDS:
                d = np.mean([wmean(series[(al, sd)]['H'][0] - series[(al, sd)]['control'][0], w) for al in C.ALPHAS])
                worst = max(worst, abs(d - ref_seed[w][sd]))
        chk(worst <= TOL, f'seed-averaged D_H CITL (OUT/ER/LR) reproduces primary_summary.csv per_seed (max |diff| {worst:.2e})')

        # summaries
        rows = []
        quantities = [(f'abs_citl_{arm}', lambda s, arm=arm: s[arm][0]) for arm in ARMS] + \
                     [(f'auroc_{arm}', lambda s, arm=arm: s[arm][1]) for arm in ARMS] + \
                     [('auroc_H_minus_control', lambda s: s['H'][1] - s['control'][1]),
                      ('auroc_R_minus_control', lambda s: s['R'][1] - s['control'][1]),
                      ('auroc_H_minus_R', lambda s: s['H'][1] - s['R'][1])]
        for qname, fn in quantities:
            for w in WINDOWS:
                for scope in ('seed_avg',) + tuple(f'alpha={al}' for al in C.ALPHAS):
                    if scope == 'seed_avg':
                        x = [np.mean([wmean(fn(series[(al, sd)]), w) for al in C.ALPHAS]) for sd in C.SEEDS]
                    else:
                        al = scope.split('=')[1]
                        x = [wmean(fn(series[(al, sd)]), w) for sd in C.SEEDS]
                    st = describe(L, x) if not np.all(np.asarray(x) == x[0]) else {'n': 8, 'mean': float(x[0]), 'note': 'constant'}
                    rows.append({'quantity': qname, 'window': w, 'scope': scope, **st,
                                 'per_seed': ';'.join(f'{sd}:{v!r}' for sd, v in zip(C.SEEDS, x))})
        out.mkdir(parents=True)
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / 'absolute_citl_auroc_summary.csv', 'x', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=cols, restval='')
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
        with open(out / 'per_cell_round_series.csv', 'x', newline='', encoding='utf-8') as f:
            wr = csv.writer(f)
            wr.writerow(['alpha', 'seed', 'round'] + [f'{m}_{arm}' for m in ('citl', 'auroc') for arm in ARMS])
            for c in cells:
                s = series[c.key]
                for t in range(60):
                    wr.writerow([c.alpha, c.seed, t + 1] + [repr(float(s[arm][i][t])) for i in (0, 1) for arm in ARMS])
        prov = {'script': cfg.rel(Path(__file__)), 'script_sha256': C.sha256(Path(__file__)), 'started_utc': started,
                'finished_utc': datetime.now(timezone.utc).isoformat(), 'numpy': np.__version__,
                'sklearn': __import__('sklearn').__version__, 'g1a_lib_sha256': G1A_LIB_SHA,
                'references': {'random4_per_cell.csv': PER_CELL_SHA, 'primary_summary.csv': PRIMARY_SHA},
                'inputs_sha256': inputs, 'checks': checks,
                'status': 'post-hoc descriptive extraction (plan v9.5 WP-C1/C2); not prespecified; no p-values reported'}
        with open(out / 'provenance_and_checks.json', 'x', encoding='utf-8') as f:
            json.dump(prov, f, indent=1)
    except (C.Refuse, AssertionError) as e:
        print(f'REFUSED: {e}')
        for s, m in checks:
            print(s, m)
        return 2
    for s, m in checks:
        if not m.endswith('identical') and 'bit-identical' not in m:
            print(s, m)
    print(f'PASS lines: {sum(1 for s, _ in checks if s == "PASS")}; FAIL lines: {sum(1 for s, _ in checks if s == "FAIL")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
