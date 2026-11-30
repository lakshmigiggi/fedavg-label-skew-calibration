"""Synthetic-fixture tests for analyze_baseline_a_paired.py. No BRFSS data, no real outputs, no torch, no network.
All fixtures are written to a fresh temporary folder. Run:  python test_analyze_baseline_a_paired_synthetic.py
"""
import builtins
import csv
import hashlib
import itertools
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

import analyze_baseline_a_paired as P

RES = []
rng = np.random.default_rng(23)
SEEDS = (42, 52, 62, 72, 82)
PLANT_RAW40 = {42: -0.012, 52: -0.009, 62: -0.010, 72: -0.013, 82: -0.014}   # planted D_H(raw, citl, R40)
FRAC = {'raw': 1.0, 'TS': 0.3, 'existing_o': 0.15, 'existing_g': 0.05}     # D_H(v) = FRAC[v] * D_H(raw) at R40 citl
PLACEBO_FRAC = 0.06
DT40 = {42: 0.07, 52: 0.04, 62: 0.06, 72: 0.08, 82: 0.065}


def check(name, ok, detail=''):
    RES.append((name, bool(ok), detail))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))


def make_fixture(arms=('outage', 'placebo', 'control'), raw40=None):
    """Returns (table, planted) where planted[(arm, v, m, r, s)] = arm - control (exact by construction)."""
    raw40 = raw40 or PLANT_RAW40
    table, planted = {}, {}
    for s in SEEDS:
        for r in P.ROUNDS:
            t_ctl = 1.0 + rng.normal() * 0.02
            base = {v: {m: rng.uniform(0.005, 0.02) if m == 'ece' else rng.normal() * 0.003 if m == 'citl'
                        else rng.uniform(0.10, 0.11) if m == 'brier' else rng.uniform(0.33, 0.35)
                        for m in P.METRICS[v]} for v in P.VARIANTS}
            for a in arms:
                if a == 'control' or r == P.PRE_ROUND:
                    dT = 0.0
                elif a == 'outage' and r == 40:
                    dT = DT40[s]
                else:
                    dT = rng.normal() * 0.005
                if a != 'control':
                    planted[(a, 'TS', 'T', r, s)] = dT
                for v in P.VARIANTS:
                    row = {c: float('nan') for c in P.NUM_COLS}
                    row.update(T=t_ctl + dT, a_inv_T=1 / (t_ctl + dT), pi_FIT=0.15129, pi_EVAL=0.15133)
                    if v in ('raw', 'TS'):
                        row.update(mean_pred=0.15, fit_logloss_raw=0.336, fit_logloss_ts=0.335)
                    for m in P.METRICS[v]:
                        if a == 'control' or r == P.PRE_ROUND:
                            dd = 0.0
                        elif m == 'citl' and r == 40:
                            dd = FRAC[v] * raw40[s] * (1.0 if a == 'outage' else PLACEBO_FRAC)
                        else:
                            dd = rng.normal() * 0.002
                        row[m] = base[v][m] + dd
                        if a != 'control':
                            planted[(a, v, m, r, s)] = row[m] - base[v][m]
                    table[(a, s, r, v)] = row
    return table, planted


def write_scores(path, table):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(P.SCORE_COLS)
        for (a, s, r, v), row in table.items():
            w.writerow([a, s, r, v] + [repr(row[c]) for c in P.NUM_COLS])


def write_b(root, table, perturb=0.0, extra_file=False):
    for s in SEEDS:
        d = Path(root) / f'seed_{s}'
        d.mkdir(parents=True)
        with open(d / f'baseline_b_x_{s}_scores.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['arm', 'seed', 'round', 'variant', 'citl', 'ece'])
            for (a, ss, r, v), row in table.items():
                if ss == s and v == 'raw':
                    w.writerow([a, s, r, 'raw', repr(row['citl'] + (perturb if (a, r) == ('outage', 40) else 0.0)), repr(row['ece'])])
                    w.writerow([a, s, r, 'B1_full', '0.0', '0.0'])
        if extra_file:
            (d / 'second_scores.csv').write_text('arm,seed,round,variant,citl,ece\n')


def read_effects(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def get(rows, contrast, v, m, r):
    hit = [x for x in rows if x['contrast'] == contrast and x['variant'] == v and x['metric'] == m and int(x['round']) == r]
    assert len(hit) == 1, (contrast, v, m, r, len(hit))
    return hit[0]


tmp = Path(tempfile.mkdtemp(prefix='ba_paired_test_'))

# U: statistics units ------------------------------------------------------------------------------------------
check('U1 t critical value df=4 equals 2.776445105 (1e-9)', abs(P.T975[4] - 2.7764451051977987) < 1e-9)
try:
    from scipy import stats as _st
    worst = max(abs(P.T975[k] - _st.t.ppf(0.975, k)) for k in P.T975)
    check('U1 all tabulated t critical values (df 1-19) match scipy to 1e-9', worst < 1e-9, f'max abs diff {worst:.2e}')
except ImportError:
    check('U1 scipy unavailable: full t-table comparison not run', True, 'skipped')
check('U2 sign-flip p for 5 same-sign values is 2/32 = 0.0625', P.signflip_p([-1, -2, -3, -4, -5]) == 0.0625)
check('U2 sign-flip p for all-zero values is 1', P.signflip_p([0, 0, 0, 0, 0]) == 1.0)
ok = True
for _ in range(25):
    x = rng.normal(size=5) + rng.normal()
    signs = np.array(list(itertools.product((1, -1), repeat=5)), dtype=float)
    ref = float(np.mean(np.abs((signs * x).mean(axis=1)) >= abs(x.mean()) - 1e-15))
    ok &= abs(P.signflip_p(x) - ref) < 1e-15
check('U2 sign-flip p equals an independent vectorised enumeration on 25 random vectors', ok)
x = np.array([-0.012, -0.009, -0.010, -0.013, -0.014])
st = P.paired_stats(x, 10000, 7)
half = 2.7764451051977987 * x.std(ddof=1) / math.sqrt(5)
check('U3 mean, SD and t-interval equal hand computation', abs(st['mean'] - x.mean()) < 1e-15 and abs(st['sd'] - x.std(ddof=1)) < 1e-15
      and abs(st['t_lo'] - (x.mean() - half)) < 1e-15 and abs(st['t_hi'] - (x.mean() + half)) < 1e-15)
check('U3 bootstrap interval lies within [min, max] of the seeds and brackets the mean',
      x.min() <= st['boot_lo'] <= st['mean'] <= st['boot_hi'] <= x.max(), f"[{st['boot_lo']:.5f}, {st['boot_hi']:.5f}]")
check('U3 bootstrap is deterministic for a fixed seed', P.paired_stats(x, 10000, 7) == st)
st4 = P.paired_stats([0.1, np.nan, 0.2, 0.3, 0.4], 1000, 1)
check('U3 NaN entries are dropped (n = 4) and signs counted on finite values only', st4['n'] == 4 and st4['n_pos'] == 4)
check('U3 fewer than 2 finite values gives NaN statistics', math.isnan(P.paired_stats([np.nan, 0.1], 100, 1)['mean']))
h = P.holm([0.01, 0.04, 0.03, 0.2, 0.0625])
check('U4 Holm equals the hand-computed step-down values', np.allclose(h, [0.05, 0.12, 0.12, 0.2, 0.125]), str(h))
check('U4 Holm keeps NaN as NaN and caps at 1', np.isnan(P.holm([np.nan, 0.5, 0.9])[0]) and P.holm([np.nan, 0.5, 0.9])[2] == 1.0)

# S: static check on the script source ------------------------------------------------------------------------------
src = Path(P.__file__).read_text(encoding='utf-8')
check('S1 script source has no np.load, torch, checkpoint, data-array or test-split references',
      not any(t in src for t in ('np.load', 'import torch', 'ckpt_r', '.pt\'', 'brfss_processed', 'X_test', 'y_test')))

# E: end-to-end on a full synthetic fixture -------------------------------------------------------------------------
table, planted = make_fixture()
fx = tmp / 'fixture'
fx.mkdir()
scores = fx / 'baseline_a_scores.csv'
write_scores(scores, table)
bdir = fx / 'b_ok'
write_b(bdir, table)
snap = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in fx.rglob('*') if p.is_file()}

opened, loads = [], []
real_open = builtins.open


def spy_open(file, *a, **k):
    opened.append(str(file))
    return real_open(file, *a, **k)


def forbid_load(*a, **k):
    loads.append(a)
    raise AssertionError('np.load must not be called')


real_load = P.np.load
P.np.load = forbid_load
builtins.open = spy_open
out = tmp / 'out_full'
try:
    rc = P.main(['--scores', str(scores), '--out-dir', str(out), '--crosscheck-b', str(bdir)])
finally:
    builtins.open = real_open
    P.np.load = real_load
check('E1 run completes and writes paired_effects.csv, paired_report.txt, paired_checks.txt',
      rc == 0 and all((out / f).exists() for f in ('paired_effects.csv', 'paired_report.txt', 'paired_checks.txt')))
allowed = {str(scores), str(Path(P.__file__))} | {str(p) for p in bdir.rglob('*_scores.csv')}
read_inputs = {p for p in opened if not p.startswith(str(out))}
check('E2 only the scores CSV, the Baseline B score CSVs and the script itself (for its hash) were opened; np.load never called',
      read_inputs <= allowed and not loads, str(sorted(read_inputs - allowed)))
rows = read_effects(out / 'paired_effects.csv')
check('E3 output has the documented columns', list(rows[0].keys()) == P.OUT_COLS)
bad = []
for a, name in (('outage', 'D_H = outage - control'), ('placebo', 'D_P = placebo - control')):
    for v in P.VARIANTS:
        for m in P.METRICS[v]:
            for r in P.ROUNDS:
                row = get(rows, name, v, m, r)
                truth = np.mean([planted[(a, v, m, r, s)] for s in SEEDS])
                seeds_out = {int(t.split(':')[0]): float(t.split(':')[1]) for t in row['per_seed'].split(';')}
                if abs(float(row['mean']) - truth) > 1e-12 or any(abs(seeds_out[s] - planted[(a, v, m, r, s)]) > 1e-12 for s in SEEDS):
                    bad.append((a, v, m, r))
check('E4 every planted per-seed difference and its mean is recovered (D_H and D_P, all variants, metrics, rounds; tol 1e-12)',
      not bad, str(bad[:5]))
r20 = [get(rows, n, v, m, 20) for n in ('D_H = outage - control', 'D_P = placebo - control') for v in P.VARIANTS for m in P.METRICS[v]]
check('E5 round 20 (pairing check): every D is exactly 0 and sign-flip p = 1',
      all(float(r['mean']) == 0.0 and float(r['p_signflip']) == 1.0 for r in r20))
sh = {v: get(rows, 'share of paired CITL offset removed = 1 - |D_H(v)|/|D_H(raw)|', v, 'citl', 40) for v in ('TS', 'existing_o', 'existing_g')}
check('E6 share of the paired CITL offset removed at R40 equals the planted 0.70 (TS), 0.85 (o), 0.95 (g) for every seed',
      all(all(abs(float(t.split(':')[1]) - (1 - FRAC[v])) < 1e-9 for t in sh[v]['per_seed'].split(';')) for v in sh)
      and all(int(sh[v]['n']) == 5 for v in sh), {v: round(float(sh[v]['mean']), 6) for v in sh}.__repr__())
mraw = np.mean(list(PLANT_RAW40.values()))
te = get(rows, 'TS effect on D_H = D_H(TS) - D_H(raw)', 'TS', 'citl', 40)
check('E7 TS effect on the paired CITL offset at R40 = -0.7 x mean planted D_H(raw)', abs(float(te['mean']) - (0.3 - 1) * mraw) < 1e-12,
      f"{float(te['mean']):+.6f} vs {(0.3 - 1) * mraw:+.6f}")
dh40 = get(rows, 'D_H = outage - control', 'raw', 'citl', 40)
xs = np.array([PLANT_RAW40[s] for s in SEEDS])
half = 2.7764451051977987 * xs.std(ddof=1) / math.sqrt(5)
check('E8 R40 raw CITL: 5/5 negative, sign-flip p = 0.0625, t-interval equals hand computation',
      int(dh40['n_neg']) == 5 and float(dh40['p_signflip']) == 0.0625
      and abs(float(dh40['t_lo']) - (xs.mean() - half)) < 1e-12 and abs(float(dh40['t_hi']) - (xs.mean() + half)) < 1e-12)
fam = [get(rows, 'D_H = outage - control', 'raw', 'citl', r) for r in P.POST_ROUNDS]
ref = P.holm([float(r['p_signflip']) for r in fam])
check('E9 Holm column equals Holm over the five post-outage rounds; round 20 has no Holm value',
      np.allclose([float(r['p_holm_post_rounds']) for r in fam], ref)
      and math.isnan(float(get(rows, 'D_H = outage - control', 'raw', 'citl', 20)['p_holm_post_rounds'])))
dp = get(rows, 'D_P = placebo - control', 'raw', 'citl', 40)
op = get(rows, 'outage - placebo (= D_H - D_P)', 'raw', 'citl', 40)
check('E10 placebo: D_P = 0.06 x D_H and outage - placebo = 0.94 x D_H at R40 (raw CITL)',
      abs(float(dp['mean']) - PLACEBO_FRAC * mraw) < 1e-12 and abs(float(op['mean']) - (1 - PLACEBO_FRAC) * mraw) < 1e-12)
dt = get(rows, 'dT = T(outage) - T(control)', 'TS', 'T', 40)
check('E11 dT at R40 equals the planted temperature differences', abs(float(dt['mean']) - np.mean(list(DT40.values()))) < 1e-12)
rep = (out / 'paired_report.txt').read_text(encoding='utf-8')
check('E12 report states n = 5, the minimum p, CENTRALISED ceiling, not pre-registered, exploratory Holm, side-effect caveat',
      all(t in rep for t in ('n = 5', 'minimum 0.0625', 'CENTRALISED', 'not pre-registered', 'exploratory', 'side effect')))
chk_txt = (out / 'paired_checks.txt').read_text(encoding='utf-8')
check('E13 checks file: no FAIL, script hash, settings, B matches per seed, and the input hash equals the fixture hash',
      'FAIL' not in chk_txt and 'script_sha256' in chk_txt and 'settings' in chk_txt and 'matched per seed' in chk_txt
      and hashlib.sha256(scores.read_bytes()).hexdigest() in chk_txt)
snap2 = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in fx.rglob('*') if p.is_file()}
check('E14 all input files byte-identical after the run', snap == snap2)
out2 = tmp / 'out_full_again'
P.main(['--scores', str(scores), '--out-dir', str(out2), '--crosscheck-b', str(bdir)])
check('E15 a second run gives a byte-identical paired_effects.csv and report (deterministic)',
      (out / 'paired_effects.csv').read_bytes() == (out2 / 'paired_effects.csv').read_bytes()
      and (out / 'paired_report.txt').read_bytes() == (out2 / 'paired_report.txt').read_bytes())

# E16 placebo arm absent: runs, no D_P rows
t_np, _ = make_fixture(arms=('outage', 'control'))
s_np = tmp / 'np_scores.csv'
write_scores(s_np, t_np)
P.main(['--scores', str(s_np), '--out-dir', str(tmp / 'out_np')])
rnp = read_effects(tmp / 'out_np' / 'paired_effects.csv')
check('E16 without a placebo arm the run completes and writes no placebo contrasts',
      not any('placebo' in r['contrast'] for r in rnp) and any(r['contrast'].startswith('D_H') for r in rnp))

# E17 small denominator: one seed with |D_H raw| below min_denom is excluded from the share and named in the note
small = dict(PLANT_RAW40)
small[42] = -0.0005
t_sm, _ = make_fixture(raw40=small)
s_sm = tmp / 'sm_scores.csv'
write_scores(s_sm, t_sm)
P.main(['--scores', str(s_sm), '--out-dir', str(tmp / 'out_sm')])
rsm = get(read_effects(tmp / 'out_sm' / 'paired_effects.csv'), 'share of paired CITL offset removed = 1 - |D_H(v)|/|D_H(raw)|', 'TS', 'citl', 40)
check('E17 share: seed with |D_H(raw)| < 0.001 is excluded (n = 4) and named in the note', rsm['n'] == '4' and '42' in rsm['note'], rsm['note'])

# G: guards ---------------------------------------------------------------------------------------------------------
try:
    P.main(['--scores', str(scores), '--out-dir', str(out)])
    check('G1 refuses an existing output directory', False)
except SystemExit as e:
    check('G1 refuses an existing output directory', 'already exists' in str(e))
rc = P.main(['--scores', str(scores), '--out-dir', str(tmp / 'out_dry'), '--dry-check'])
check('G2 --dry-check passes and writes nothing', rc == 0 and not (tmp / 'out_dry').exists())


def expect_fail(label, mutate, exc=(RuntimeError, ValueError), via_csv_text=None):
    t, _ = make_fixture()
    mutate(t)
    p = tmp / f'bad_{label}.csv'
    write_scores(p, t)
    if via_csv_text:
        p.write_text(via_csv_text(p.read_text(encoding='utf-8')), encoding='utf-8')
    o = tmp / f'out_bad_{label}'
    try:
        P.main(['--scores', str(p), '--out-dir', str(o)])
        check(f'G3 stops on {label}', False)
    except exc as e:
        check(f'G3 stops on {label}', not o.exists(), f'{type(e).__name__}; no output folder created')


expect_fail('duplicate row', lambda t: None, via_csv_text=lambda s: s + s.splitlines()[1] + '\n')
expect_fail('missing row', lambda t: t.pop(('outage', 52, 45, 'TS')))
expect_fail('round-20 mismatch (1e-6)', lambda t: t[('outage', 62, 20, 'raw')].update(citl=t[('outage', 62, 20, 'raw')]['citl'] + 1e-6))
expect_fail('pi_EVAL differs in one row', lambda t: t[('control', 42, 50, 'raw')].update(pi_EVAL=0.2))
expect_fail('T differs across variants', lambda t: t[('outage', 72, 41, 'TS')].update(T=9.0))
expect_fail('control arm missing', lambda t: [t.pop(k) for k in [k for k in t if k[0] == 'control']])
expect_fail('unknown arm', lambda t: t.update({('other', 42, 20, 'raw'): dict(t[('outage', 42, 20, 'raw')])}))
expect_fail('NaN in a raw metric', lambda t: t[('outage', 82, 40, 'raw')].update(ece=float('nan')))
expect_fail('missing column', lambda t: None, via_csv_text=lambda s: s.replace('eval_logloss', 'eval_ll', 1))

# C: Baseline B cross-check -----------------------------------------------------------------------------------------
for tag, label, kw in (('perturb', 'raw CITL differs by 1e-6', {'perturb': 1e-6}),
                       ('twofiles', 'two *_scores.csv files in a seed folder', {'extra_file': True})):
    bd = tmp / f'b_{tag}'
    write_b(bd, table, **kw)
    o = tmp / f'out_c_{tag}'
    try:
        P.main(['--scores', str(scores), '--out-dir', str(o), '--crosscheck-b', str(bd)])
        check(f'C1 cross-check stops when {label}', False)
    except RuntimeError as e:
        check(f'C1 cross-check stops when {label}', not o.exists(), 'RuntimeError; no output folder created')
check('C2 cross-check with matching Baseline B files passed in E1 (6 rows x 3 arms per seed matched)',
      "{42: 18, 52: 18, 62: 18, 72: 18, 82: 18}" in chk_txt)

n_fail = sum(1 for r in RES if not r[1])
print(f'\n{len(RES) - n_fail}/{len(RES)} passed; fixture folder: {tmp}')
sys.exit(1 if n_fail else 0)
