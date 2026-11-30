"""Baseline A, paired analysis: outage (and placebo) minus the matched no-outage control, per seed. Read-only.

Reads ONLY:
  --scores        baseline_a_scores.csv written by baseline_a_temperature_scaling.py
  --crosscheck-b  (optional) a Baseline B results folder; reads seed_<S>/*_scores.csv to confirm the raw rows agree
It opens NO .npz, NO checkpoint, NO data array, NO test file; it trains nothing and runs no forward pass.
It writes ONLY into --out-dir, which must not exist (created exclusively).

Unit of analysis = seed (n = 5 by default). Rounds 20,40,41,45,50,60; round 20 is a pairing check (every difference
must be exactly 0 because the arms share seed, data and schedule until the outage starts). Per round:
  D_H = outage - control, D_P = placebo - control          (per seed, per variant, per metric)
  TS effect on the paired offset = D_H(TS) - D_H(raw)
  share of the paired CITL offset removed = 1 - |D_H(variant)| / |D_H(raw)|   (round 40 only; a seed is excluded
      when |D_H(raw)| < --min-denom, because the ratio is unstable there)
  outage vs placebo = outage - placebo  (= D_H - D_P)
  dT = T(arm) - T(control)
Statistics per contrast: mean, SD, t-interval (df = n-1), percentile bootstrap over seeds (fixed RNG seed), sign
counts, exact two-sided sign-flip p over all 2^n sign patterns (minimum 2/2^n = 0.0625 for n = 5), and Holm across the
five post-outage rounds within each contrast/variant/metric (exploratory). No threshold is used for any decision.
Temperature scaling here is a CENTRALISED, label-using ceiling, not a federated calibrator.
"""
import argparse
import csv
import hashlib
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROUNDS = (20, 40, 41, 45, 50, 60)
PRE_ROUND = 20
POST_ROUNDS = (40, 41, 45, 50, 60)
SHARE_ROUND = 40
VARIANTS = ('raw', 'TS', 'existing_o', 'existing_g')
METRICS = {'raw': ('citl', 'ece', 'brier', 'eval_logloss'), 'TS': ('citl', 'ece', 'brier', 'eval_logloss'),
           'existing_o': ('citl', 'ece'), 'existing_g': ('citl', 'ece')}
REQUIRED_ARMS = ('outage', 'control')
OPTIONAL_ARMS = ('placebo',)
NUM_COLS = ('T', 'a_inv_T', 'citl', 'ece', 'brier', 'mean_pred', 'eval_logloss', 'fit_logloss_raw', 'fit_logloss_ts',
            'pi_FIT', 'pi_EVAL')
SCORE_COLS = ('arm', 'seed', 'round', 'variant') + NUM_COLS
PAIR_TOL = 1e-12
# two-sided 95% Student t critical values, df 1..19
T975 = {1: 12.706204736174703, 2: 4.302652729749464, 3: 3.182446305284263, 4: 2.7764451051977987,
        5: 2.570581835636314, 6: 2.4469118511449692, 7: 2.3646242515927844, 8: 2.306004135204166,
        9: 2.2621571627982053, 10: 2.2281388519649385, 11: 2.200985160082949, 12: 2.1788128296634177,
        13: 2.1603686564610127, 14: 2.1447866879169273, 15: 2.131449545559323, 16: 2.1199052992210112,
        17: 2.1098155778331806, 18: 2.10092204024096, 19: 2.093024054408263}
OUT_COLS = ['contrast', 'variant', 'metric', 'round', 'n', 'mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi',
            'n_pos', 'n_neg', 'p_signflip', 'p_holm_post_rounds', 'per_seed', 'note']


def load_scores(path):
    with open(path, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        missing = [c for c in SCORE_COLS if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f'{path}: missing columns {missing}')
        table = {}
        for row in rd:
            key = (row['arm'], int(row['seed']), int(row['round']), row['variant'])
            if key in table:
                raise ValueError(f'duplicate row {key}')
            table[key] = {c: (float(row[c]) if row[c] != '' else float('nan')) for c in NUM_COLS}
    return table


def validate(table, seeds):
    checks = []

    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        if not ok:
            raise RuntimeError(f'CHECK FAILED {name} {detail}')
    present = {k[0] for k in table}
    for a in REQUIRED_ARMS:
        chk(f'arm {a} present', a in present)
    unknown = present - set(REQUIRED_ARMS) - set(OPTIONAL_ARMS)
    chk('no unknown arms', not unknown, str(sorted(unknown)))
    arms = [a for a in ('outage', 'placebo', 'control') if a in present]
    expected = {(a, s, r, v) for a in arms for s in seeds for r in ROUNDS for v in VARIANTS}
    chk('every arm x seed x round x variant has exactly one row, and no other rows exist', set(table) == expected,
        f'missing {sorted(expected - set(table))[:5]} extra {sorted(set(table) - expected)[:5]}')
    bad = [(k, m) for k in table for m in METRICS[k[3]] if not math.isfinite(table[k][m])]
    chk('metrics finite where defined (raw/TS: citl, ece, brier, eval_logloss; o/g: citl, ece)', not bad, str(bad[:5]))
    bad = [(a, s, r) for a in arms for s in seeds for r in ROUNDS
           if len({table[(a, s, r, v)]['T'] for v in VARIANTS}) != 1 or not math.isfinite(table[(a, s, r, 'raw')]['T'])]
    chk('T identical across variants within each arm x seed x round', not bad, str(bad[:5]))
    for c in ('pi_FIT', 'pi_EVAL'):
        vals = {table[k][c] for k in table}
        chk(f'{c} identical in every row', len(vals) == 1, str(sorted(vals)[:5]))
    bad = []
    for a in arms:
        if a == 'control':
            continue
        for s in seeds:
            for v in VARIANTS:
                for m in METRICS[v] + ('T',):
                    if abs(table[(a, s, PRE_ROUND, v)][m] - table[('control', s, PRE_ROUND, v)][m]) > PAIR_TOL:
                        bad.append((a, s, v, m))
    chk(f'round {PRE_ROUND}: every arm equals the matched control (pairing; tol {PAIR_TOL})', not bad, str(bad[:5]))
    return arms, checks


def signflip_p(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n > 20:
        raise ValueError('exact sign-flip enumeration limited to n <= 20')
    obs = abs(x.mean())
    cnt = sum(1 for sg in itertools.product((1.0, -1.0), repeat=n) if abs((x * np.array(sg)).mean()) >= obs - 1e-15)
    return cnt / 2 ** n


def paired_stats(x, n_boot, boot_seed):
    x = np.asarray(x, dtype=np.float64)
    v = x[np.isfinite(x)]
    n = len(v)
    out = {'n': n, 'mean': float('nan'), 'sd': float('nan'), 't_lo': float('nan'), 't_hi': float('nan'),
           'boot_lo': float('nan'), 'boot_hi': float('nan'), 'n_pos': int((v > 0).sum()), 'n_neg': int((v < 0).sum()),
           'p_signflip': float('nan')}
    if n < 2:
        return out
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    half = T975[n - 1] * sd / math.sqrt(n)
    rng = np.random.default_rng(boot_seed)
    bm = v[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    out.update(mean=mean, sd=sd, t_lo=mean - half, t_hi=mean + half, boot_lo=float(lo), boot_hi=float(hi),
               p_signflip=signflip_p(v))
    return out


def holm(ps):
    ps = np.asarray(ps, dtype=np.float64)
    out = np.full(len(ps), np.nan)
    idx = [i for i in range(len(ps)) if np.isfinite(ps[i])]
    m = len(idx)
    run = 0.0
    for k, i in enumerate(sorted(idx, key=lambda j: ps[j])):
        run = max(run, min(1.0, (m - k) * ps[i]))
        out[i] = run
    return out


def build_contrasts(table, arms, seeds, min_denom):
    """Returns (contrast, variant, metric, round, per-seed list, note) tuples."""
    def val(a, s, r, v, m):
        return table[(a, s, r, v)][m]

    def d(a, s, r, v, m):
        return val(a, s, r, v, m) - val('control', s, r, v, m)
    items = []
    others = [a for a in arms if a != 'control']
    for a in others:
        name = 'D_H = outage - control' if a == 'outage' else 'D_P = placebo - control'
        for v in VARIANTS:
            for m in METRICS[v]:
                for r in ROUNDS:
                    items.append((name, v, m, r, [d(a, s, r, v, m) for s in seeds], ''))
    for m in METRICS['TS']:
        for r in ROUNDS:
            items.append(('TS effect on D_H = D_H(TS) - D_H(raw)', 'TS', m, r,
                          [d('outage', s, r, 'TS', m) - d('outage', s, r, 'raw', m) for s in seeds], ''))
    for v in ('TS', 'existing_o', 'existing_g'):
        vals, excluded = [], []
        for s in seeds:
            raw = d('outage', s, SHARE_ROUND, 'raw', 'citl')
            if abs(raw) < min_denom:
                vals.append(float('nan'))
                excluded.append(str(s))
            else:
                vals.append(1.0 - abs(d('outage', s, SHARE_ROUND, v, 'citl')) / abs(raw))
        items.append(('share of paired CITL offset removed = 1 - |D_H(v)|/|D_H(raw)|', v, 'citl', SHARE_ROUND, vals,
                      f'seeds excluded (|D_H raw| < {min_denom}): {" ".join(excluded) if excluded else "none"}'))
    if 'placebo' in arms:
        for v in ('raw', 'TS'):
            for m in ('citl', 'ece'):
                for r in ROUNDS:
                    items.append(('outage - placebo (= D_H - D_P)', v, m, r,
                                  [val('outage', s, r, v, m) - val('placebo', s, r, v, m) for s in seeds], ''))
    for a in others:
        for r in ROUNDS:
            items.append((f'dT = T({a}) - T(control)', 'TS', 'T', r, [d(a, s, r, 'TS', 'T') for s in seeds], ''))
    return items


def analyse(items, seeds, n_boot, boot_seed):
    rows = []
    for c, v, m, r, x, note in items:
        st = paired_stats(x, n_boot, boot_seed)
        rows.append({'contrast': c, 'variant': v, 'metric': m, 'round': r, **st, 'p_holm_post_rounds': float('nan'),
                     'per_seed': ';'.join(f'{s}:{xi!r}' for s, xi in zip(seeds, x)), 'note': note})
    fams = {}
    for i, row in enumerate(rows):
        if row['round'] in POST_ROUNDS:
            fams.setdefault((row['contrast'], row['variant'], row['metric']), []).append(i)
    for idx in fams.values():
        adj = holm([rows[i]['p_signflip'] for i in idx])
        for i, a in zip(idx, adj):
            rows[i]['p_holm_post_rounds'] = float(a)
    return rows


def crosscheck_b(b_dir, table, seeds, tol=1e-9):
    checks = []
    files = []

    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        if not ok:
            raise RuntimeError(f'CHECK FAILED {name} {detail}')
    matched, mism = {s: 0 for s in seeds}, []
    for s in seeds:
        fs = sorted((Path(b_dir) / f'seed_{s}').glob('*_scores.csv'))
        chk(f'Baseline B seed {s}: exactly one *_scores.csv', len(fs) == 1, str([f.name for f in fs]))
        files.append(fs[0])
        with open(fs[0], newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['variant'] != 'raw':
                    continue
                key = (row['arm'], int(row['seed']), int(row['round']), 'raw')
                if key not in table:
                    continue
                matched[s] += 1
                for m in ('citl', 'ece'):
                    if abs(float(row[m]) - table[key][m]) > tol:
                        mism.append((key, m))
    chk('Baseline B raw rows agree with Baseline A raw rows (citl, ece)', not mism, str(mism[:5]))
    chk('Baseline B cross-check matched at least one raw row per seed', all(matched[s] > 0 for s in seeds), str(matched))
    return checks, files, matched


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def fmt(x, nd=5):
    return 'nan' if not math.isfinite(x) else f'{x:+.{nd}f}'


def pick(rows, contrast, variant, metric, rnd):
    hit = [r for r in rows if r['contrast'] == contrast and r['variant'] == variant and r['metric'] == metric
           and r['round'] == rnd]
    return hit[0] if hit else None


def line(r, nd=5):
    return (f"mean {fmt(r['mean'], nd)}  t95 [{fmt(r['t_lo'], nd)}, {fmt(r['t_hi'], nd)}]  "
            f"boot95 [{fmt(r['boot_lo'], nd)}, {fmt(r['boot_hi'], nd)}]  pos/neg {r['n_pos']}/{r['n_neg']} of {r['n']}  "
            f"sign-flip p {r['p_signflip']:.4f}  Holm(post rounds) {r['p_holm_post_rounds']:.4f}")


def report_text(rows, arms, seeds, settings):
    n = len(seeds)
    out = ['BASELINE A, PAIRED ANALYSIS (outage/placebo minus matched no-outage control). Read-only; inputs are saved scores only.',
           f'Unit = seed, n = {n} ({" ".join(map(str, seeds))}). Exact sign-flip p has minimum {2 / 2 ** n:.4f} for n = {n}.',
           'Temperature scaling (TS) is a CENTRALISED, label-using ceiling (fitted on FIT labels), not a federated calibrator.',
           'Round 40 is the only scored round inside the outage window (21-40); it was not pre-registered as primary.',
           'Holm adjustment is across the five post-outage rounds within each contrast/variant/metric, and is exploratory.',
           f'Arms: {", ".join(arms)}. Settings: {settings}', '']
    dh = 'D_H = outage - control'
    out.append(f'[A] Round {SHARE_ROUND}, D_H (outage - control)')
    for m in ('citl', 'ece'):
        for v in VARIANTS:
            r = pick(rows, dh, v, m, SHARE_ROUND)
            out.append(f'  {m:5s} {v:11s} {line(r)}')
    out.append('')
    out.append(f'[B] Round {SHARE_ROUND}, share of the paired CITL offset removed (1 - |D_H(v)|/|D_H(raw)|)')
    for v in ('TS', 'existing_o', 'existing_g'):
        r = pick(rows, 'share of paired CITL offset removed = 1 - |D_H(v)|/|D_H(raw)|', v, 'citl', SHARE_ROUND)
        out.append(f"  {v:11s} mean {fmt(r['mean'], 3)}  t95 [{fmt(r['t_lo'], 3)}, {fmt(r['t_hi'], 3)}]  "
                   f"boot95 [{fmt(r['boot_lo'], 3)}, {fmt(r['boot_hi'], 3)}]  n {r['n']}  per seed {r['per_seed']}  ({r['note']})")
    out.append('')
    out.append('[C] TS effect on the paired offset, D_H(TS) - D_H(raw), all scored rounds')
    for m in ('citl', 'ece', 'brier', 'eval_logloss'):
        for rnd in ROUNDS:
            out.append(f'  {m:12s} R{rnd}  {line(pick(rows, "TS effect on D_H = D_H(TS) - D_H(raw)", "TS", m, rnd))}')
    out.append('')
    if 'placebo' in arms:
        out.append(f'[D] Placebo, round {SHARE_ROUND}: D_P (placebo - control) and outage - placebo')
        for v in ('raw', 'TS'):
            for m in ('citl', 'ece'):
                out.append(f'  D_P             {m:5s} {v:4s} {line(pick(rows, "D_P = placebo - control", v, m, SHARE_ROUND))}')
                out.append(f'  outage-placebo  {m:5s} {v:4s} {line(pick(rows, "outage - placebo (= D_H - D_P)", v, m, SHARE_ROUND))}')
        out.append('')
    out.append('[E] Fitted temperature, dT = T(outage) - T(control)')
    for rnd in ROUNDS:
        out.append(f'  R{rnd}  {line(pick(rows, "dT = T(outage) - T(control)", "TS", "T", rnd), 4)}')
    out += ['', 'LIMITATIONS',
            f'- n = {n} seeds; with 5 units the bootstrap has 126 distinct resamples and tends to be too narrow; read the t-interval alongside it.',
            '- one scored round inside the outage; thresholds and the primary round are not pre-registered.',
            '- TS changes the mean prediction only as a side effect of rescaling logits around 0 (prevalence < 0.5); it is not an intercept correction.',
            '- validation data only (FIT/EVAL halves of the pooled validation set); not external validation; test split never opened.',
            '- results apply to the alpha and runs in the input file only.']
    return '\n'.join(out) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True, help='baseline_a_scores.csv')
    ap.add_argument('--out-dir', required=True, help='must NOT exist; created exclusively')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 52, 62, 72, 82])
    ap.add_argument('--crosscheck-b', default=None, help='optional Baseline B results folder (seed_<S>/*_scores.csv)')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--boot-seed', type=int, default=20261017)
    ap.add_argument('--min-denom', type=float, default=0.001)
    ap.add_argument('--dry-check', action='store_true', help='run every check and the analysis, write nothing')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f'refusing: {out} already exists')
    if not out.parent.is_dir():
        sys.exit(f'parent folder missing: {out.parent}')
    scores = Path(a.scores)
    table = load_scores(scores)
    arms, checks = validate(table, a.seeds)
    b_files, matched = [], None
    if a.crosscheck_b:
        bc, b_files, matched = crosscheck_b(a.crosscheck_b, table, a.seeds)
        checks += bc
    rows = analyse(build_contrasts(table, arms, a.seeds, a.min_denom), a.seeds, a.n_boot, a.boot_seed)
    settings = f'n_boot={a.n_boot} boot_seed={a.boot_seed} min_denom={a.min_denom}'
    if a.dry_check:
        print(f'dry check passed: {len(checks)} checks, {len(rows)} contrast rows; nothing written')
        return 0
    out.mkdir(parents=False, exist_ok=False)
    with open(out / 'paired_effects.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in OUT_COLS})
    with open(out / 'paired_report.txt', 'x', encoding='utf-8') as f:
        f.write(report_text(rows, arms, a.seeds, settings))
    with open(out / 'paired_checks.txt', 'x', encoding='utf-8') as f:
        for name, ok, detail in checks:
            f.write(f'{"PASS" if ok else "FAIL"}  {name} {detail}\n')
        f.write(f'\nscript_sha256 {sha256(__file__)}\nsettings {settings}\nseeds {a.seeds}\n')
        if matched is not None:
            f.write(f'Baseline B raw rows matched per seed: {matched}\n')
        f.write('files read (sha256):\n')
        for p in [scores] + list(b_files):
            f.write(f'  {sha256(p)}  {p}\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
