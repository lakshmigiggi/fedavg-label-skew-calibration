#!/usr/bin/env python3
"""Synthetic tests for baseline_b_paired_confirm.py. Fabricated fixtures in a temp folder only; no real data is touched.
Run: python test_baseline_b_paired_synthetic.py [path/to/baseline_b_paired_confirm.py]
The frozen analyze_baseline_a_paired.py must sit next to the script (its SHA-256 is verified by the script itself)."""
import contextlib
import copy
import csv
import hashlib
import io
import itertools
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
SCRIPT_DIR = Path(sys.argv[1]).resolve().parent if len(sys.argv) > 1 else HERE
sys.path.insert(0, str(SCRIPT_DIR))
sys.dont_write_bytecode = True
import baseline_b_paired_confirm as M  # noqa: E402
import analyze_baseline_a_paired as F  # noqa: E402

PASS = FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print('FAIL', msg)


ALPHAS, SEEDS = ['0.2', '0.5', '1'], [11, 12, 13, 14, 15, 16, 17, 18]
ROUNDS = M.ROUNDS
VARS = M.B_VARIANTS
PI_FIT, PI_EVAL = 0.152, 0.150
SHARE_BASE = {'B1_full': 0.80, 'B2_em': 0.60, 'B1_fit': 0.75, 'existing_o': 0.40, 'existing_g': 0.30}
CTL_EPS = {'raw': 0.010, 'existing_o': 0.006, 'existing_g': 0.004, 'B1_full': 0.003, 'B1_fit': 0.002, 'B2_em': 0.005}
RW = {20: 0.0, 40: 1.0, 41: 0.5, 45: 0.35, 50: 0.25, 60: 0.15}


def fmt(x):
    return 'nan' if (isinstance(x, float) and math.isnan(x)) else repr(x)


def absent_for(al, s):
    rng = np.random.default_rng(int(float(al) * 10) * 1000 + s)
    return sorted(int(i) for i in rng.choice(10, 4, replace=False))


def d_raw(al, s):
    return -0.030 - 0.001 * SEEDS.index(s) - 0.004 * ALPHAS.index(al)


def share_target(al, s, rnd, v):
    return SHARE_BASE[v] + 0.01 * SEEDS.index(s) - 0.02 * ALPHAS.index(al) + 0.005 * POST.index(rnd) if rnd in POST else float('nan')


POST = list(M.POST_ROUNDS)


def make_data():
    B, A = {}, {}
    for al in ALPHAS:
        a_rows = []
        for s in SEEDS:
            rows = []
            for arm in ('outage', 'control'):
                for rnd in ROUNDS:
                    out = arm == 'outage' and rnd != 20
                    pres = list(range(10))
                    if arm == 'outage' and rnd == 40:
                        pres = sorted(set(range(10)) - set(absent_for(al, s)))
                    pi_s = 0.140 + (-0.03 if (arm == 'outage' and rnd == 40) else 0.004 * out)
                    pi_t = 0.145 + (0.01 if out else 0.0)
                    diag = {'n_present': len(pres), 'present': ' '.join(map(str, pres)), 'pi_full': M.PI_FULL_FROZEN,
                            'pi_FIT': PI_FIT, 'pi_EVAL': PI_EVAL, 'pi_s_hat_fwd_pass': pi_s, 'pi_t_em_FIT': pi_t,
                            'em_iters': 7, 'em_converged': 1, 'diag_present_label_rate': 0.12}
                    for v in VARS:
                        D = d_raw(al, s) * RW[rnd]
                        if v == 'raw':
                            sh = 0.0
                        else:
                            sh = SHARE_BASE[v] + 0.01 * SEEDS.index(s) - 0.02 * ALPHAS.index(al) + (0.005 * POST.index(rnd) if rnd in POST else 0)
                        citl = CTL_EPS[v] + (D * (1 - sh) if arm == 'outage' else 0.0)
                        ece = 0.02 + 0.001 * VARS.index(v) + (0.5 * abs(D) * (1 - 0.5 * sh) if arm == 'outage' else 0.0)
                        r = {'arm': arm, 'seed': s, 'round': rnd, 'variant': v, **diag, 'citl': citl, 'ece': ece}
                        if v in M.PRIOR_VARIANTS:
                            prior = {'raw': None, 'B1_full': diag['pi_full'], 'B1_fit': PI_FIT, 'B2_em': pi_t}[v]
                            r['delta'] = 0.0 if v == 'raw' else M.logit(prior) - M.logit(pi_s)
                            r['brier'] = 0.11 + 0.001 * VARS.index(v) + abs(citl) * 0.1
                            r['mean_pred'] = PI_EVAL + citl
                        else:
                            r['delta'] = r['brier'] = r['mean_pred'] = float('nan')
                        rows.append(r)
            B[(al, s)] = rows
            # Baseline A rows derived from the same numbers (raw, existing_o, existing_g copied; TS fabricated)
            by = {(r['arm'], r['round'], r['variant']): r for r in rows}
            for arm in ('outage', 'control'):
                for rnd in ROUNDS:
                    T = 1.2 + (0.01 if (arm == 'outage' and rnd != 20) else 0.0)
                    raw = by[(arm, rnd, 'raw')]
                    for v in ('raw', 'TS', 'existing_o', 'existing_g'):
                        if v == 'TS':
                            m = {'citl': 0.5 * raw['citl'], 'ece': 0.9 * raw['ece'], 'brier': 0.99 * raw['brier'], 'mean_pred': PI_EVAL + 0.5 * raw['citl']}
                        elif v == 'raw':
                            m = {k: raw[k] for k in ('citl', 'ece', 'brier', 'mean_pred')}
                        else:
                            m = {'citl': by[(arm, rnd, v)]['citl'], 'ece': by[(arm, rnd, v)]['ece'], 'brier': float('nan'), 'mean_pred': float('nan')}
                        a_rows.append({'arm': arm, 'seed': s, 'round': rnd, 'variant': v, 'T': T, 'a_inv_T': 1 / T, **m,
                                       'eval_logloss': 0.4, 'fit_logloss_raw': 0.41, 'fit_logloss_ts': 0.40, 'pi_FIT': PI_FIT, 'pi_EVAL': PI_EVAL})
        A[al] = a_rows
    return B, A


A_COLS = list(F.SCORE_COLS)


def write_all(tmp, B, A, b_log_text=None, skip=()):
    tmp = Path(tmp)
    for (al, s), rows in B.items():
        if (al, s) in skip:
            continue
        d = tmp / 'b' / f'baseline_b_a{al}_seed{s}'
        d.mkdir(parents=True, exist_ok=True)
        with open(d / 'baseline_b_scores.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=M.B_COLS)
            w.writeheader()
            for r in rows:
                w.writerow({k: fmt(r[k]) if isinstance(r[k], float) else r[k] for k in M.B_COLS})
        (d / 'baseline_b_checks.txt').write_text(b_log_text if b_log_text is not None else 'PASS  arm=outage seed x check ok\nPASS  arm=control seed x check ok\n')
    for al, rows in A.items():
        with open(tmp / f'a_{al}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=A_COLS)
            w.writeheader()
            for r in rows:
                w.writerow({k: fmt(r[k]) if isinstance(r[k], float) else r[k] for k in A_COLS})
    with open(tmp / 'appendix.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['alpha', 'seed', 'accepted_at_attempt', 'absent_clients'])
        for al in ALPHAS:
            for s in SEEDS:
                w.writerow([al, s, 1, '[' + ','.join(map(str, absent_for(al, s))) + ']'])


def argv_for(tmp, out, extra=(), appendix=True):
    tmp = Path(tmp)
    v = ['--b-root', str(tmp / 'b'), '--seeds', *map(str, SEEDS), '--out-dir', str(out), '--n-boot', '400',
         '--allow-nonconfirmatory-seeds', *extra]
    for al in ALPHAS:
        v += ['--baseline-a', f'{al}={tmp / f"a_{al}.csv"}']
    if appendix:
        v += ['--appendix-a', str(tmp / 'appendix.csv')]
    return v


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            rc = M.main(argv)
        except SystemExit as e:
            rc = e.code if e.code is not None else 0
    return rc, buf.getvalue()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_hash(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def fresh(mutate=None, b_log_text=None, skip=()):
    tmp = Path(tempfile.mkdtemp(prefix='bbp_'))
    B, A = make_data()
    if mutate:
        mutate(B, A)
    write_all(tmp, B, A, b_log_text, skip)
    return tmp, B, A


def fails_cleanly(name, mutate=None, expect=None, **kw):
    tmp, B, A = fresh(mutate, **kw)
    out = tmp / 'out'
    rc, txt = run(argv_for(tmp, out))
    check(rc == 2 and not out.exists(), f'{name}: exit 2 and nothing written (rc={rc})')
    if expect:
        check(expect in txt, f'{name}: reports {expect!r}; got: {txt[:400]!r}')
    shutil.rmtree(tmp)
    return txt


def readcsv(p):
    return list(csv.DictReader(open(p, newline='')))


def find(rows, alpha, contrast, variant, metric, rnd):
    return next(r for r in rows if r['alpha'] == alpha and r['contrast'] == contrast and r['variant'] == variant
                and r['metric'] == metric and int(r['round']) == rnd)


def bf_signflip(x):
    x = np.asarray(x)
    return sum(1 for sg in itertools.product([-1, 1], repeat=len(x)) if abs((x * np.array(sg)).mean()) >= abs(x.mean()) - 1e-15) / 2 ** len(x)


# ------------------------------------------------------------------------------------------------ 1. happy path
tmp, B, A = fresh()
in_before = tree_hash(tmp)
out = tmp / 'out'
rc, txt = run(argv_for(tmp, out))
check(rc == 0, f'happy path exits 0; got {rc}: {txt[:300]}')
check(sorted(p.name for p in out.iterdir()) == ['bpaired_checks.txt', 'bpaired_effects.csv', 'bpaired_report.txt'], 'exactly three output files')
check(tree_hash(tmp) == {**in_before, **{f'out/{k}': v for k, v in tree_hash(out).items()}}, 'inputs unchanged; only out/ added')
rows = readcsv(out / 'bpaired_effects.csv')
check(len(rows) == 3 * (96 + 20 + 10) + 96, f'effect rows = 3 alpha blocks x 126 + 96 pooled D_H rows; got {len(rows)}')
checks_txt = (out / 'bpaired_checks.txt').read_text()
check(not any(l.startswith('FAIL') for l in checks_txt.splitlines()), 'no FAIL line in checks file')
check(f'script_sha256 {sha(SCRIPT_DIR / "baseline_b_paired_confirm.py")}' in checks_txt, 'checks file records script hash')
check(f'sha256 {M.FROZEN_SHA}' in checks_txt, 'checks file records the frozen module hash')
check(all(sha(p) in checks_txt for p in (tmp / 'a_0.2.csv', tmp / 'appendix.csv', tmp / 'b' / 'baseline_b_a1_seed18' / 'baseline_b_scores.csv',
                                           tmp / 'b' / 'baseline_b_a0.5_seed11' / 'baseline_b_checks.txt')), 'checks file lists input file hashes')
check(sum(1 for l in checks_txt.splitlines() if l.startswith('  ') and len(l.split()[0]) == 64) == 1 + 3 + 1 + 48,
      'hash list = frozen module + 3 Baseline A + Appendix A + 24x2 Baseline B files')
check(sum(1 for l in checks_txt.splitlines() if l.startswith('PASS') and 'em_converged == 1 on every row' in l) == 24, 'em_converged check ran once per file (24 PASS lines)')
check(checks_txt.count('Baseline B raw rows equal Baseline A raw rows') == 3, 'cross-check ran once per alpha')

# ------------------------------------------------------------------------------------------------ 2. shares vs independent computation
for al in ALPHAS:
    for v in ('B1_full', 'B2_em', 'existing_o', 'existing_g'):
        for rnd in POST:
            tgt = np.array([share_target(al, s, rnd, v) for s in SEEDS])
            r = find(rows, al, M.SHARE_C, v, 'citl', rnd)
            ps = [float(x.split(':')[1]) for x in r['per_seed'].split(';')]
            check(np.allclose(ps, tgt, atol=1e-9), f'{al} {v} R{rnd}: per-seed paired shares equal the injected values')
            if rnd == 40:
                lo, hi = sps.t.interval(0.95, 7, loc=tgt.mean(), scale=sps.sem(tgt))
                check(abs(float(r['mean']) - tgt.mean()) < 1e-9 and abs(float(r['t_lo']) - lo) < 1e-8 and abs(float(r['t_hi']) - hi) < 1e-8,
                      f'{al} {v}: mean and t interval match scipy')
                check(abs(float(r['p_signflip']) - bf_signflip(tgt)) < 1e-12, f'{al} {v}: sign-flip p equals brute force')
                check(int(r['n']) == 8 and 'PRIMARY' in r['note'], f'{al} {v}: n 8 and labelled primary')
            else:
                check('secondary' in r['note'], f'{al} {v} R{rnd}: labelled secondary')
# paired != outage-arm-only share (control CITL is non-zero by construction)
al, v = '0.2', 'B1_full'
paired = [float(x.split(':')[1]) for x in find(rows, al, M.SHARE_C, v, 'citl', 40)['per_seed'].split(';')]
oonly = [float(x.split(':')[1]) for x in find(rows, al, M.OUTONLY_C, v, 'citl', 40)['per_seed'].split(';')]
exp_oonly = []
for s in SEEDS:
    by = {(r['arm'], r['round'], r['variant']): r for r in B[(al, s)]}
    exp_oonly.append(1 - abs(by[('outage', 40, v)]['citl']) / abs(by[('outage', 40, 'raw')]['citl']))
check(np.allclose(oonly, exp_oonly, atol=1e-12), 'outage-arm-only share computed from outage CITL alone')
check(max(abs(np.array(paired) - np.array(oonly))) > 1e-3, 'paired share differs from outage-arm-only share (control offset matters)')
check('NOT the paired share' in find(rows, al, M.OUTONLY_C, v, 'citl', 40)['contrast'], 'outage-arm-only rows carry the required label')
# D_H rows
r = find(rows, '0.5', M.DH_C, 'B2_em', 'citl', 40)
exp = []
for s in SEEDS:
    by = {(x['arm'], x['round'], x['variant']): x for x in B[('0.5', s)]}
    exp.append(by[('outage', 40, 'B2_em')]['citl'] - by[('control', 40, 'B2_em')]['citl'])
check(np.allclose([float(x.split(':')[1]) for x in r['per_seed'].split(';')], exp, atol=1e-12), 'D_H(B2_em) = outage - control')
r20 = find(rows, '0.5', M.DH_C, 'raw', 'citl', 20)
check(float(r20['mean']) == 0.0 and float(r20['sd']) == 0.0, 'round 20 D_H(raw) is exactly 0')
check(not any(r['variant'] == 'B1_fit' and r['contrast'] in (M.SHARE_C, M.OUTONLY_C) for r in rows), 'no share rows for B1_fit (descriptive only)')
check(not any('placebo' in r['contrast'].lower() or 'D_P' in r['contrast'] for r in rows), 'no placebo contrasts')
check(not any(r['variant'] == 'TS' for r in rows), 'no TS rows (Baseline A territory)')
# pooled block (C1): D_H rows only, no share rows of either kind
pooled_rows = [r for r in rows if r['alpha'] == 'pooled']
check(len(pooled_rows) == 96 and {r['contrast'] for r in pooled_rows} == {M.DH_C}, 'pooled block holds exactly the 96 D_H rows and no share or outage-arm-only rows')
check(all(len([r for r in rows if r['alpha'] == a]) == 126 for a in ALPHAS), 'each alpha still has all 126 rows (96 D_H + 20 paired-share + 10 outage-arm-only)')
check(all('NOT the sec. 5 primary outcome' in r['note'] and 'ADDITION' in r['note'] and 'exploratory, not confirmatory' in r['note'] for r in pooled_rows),
      'pooled rows are labelled supplementary, not the primary outcome, p-values exploratory')
per = {a: [float(x.split(':')[1]) for x in find(rows, a, M.DH_C, 'B2_em', 'citl', 40)['per_seed'].split(';')] for a in ALPHAS}
rp = find(rows, 'pooled', M.DH_C, 'B2_em', 'citl', 40)
check(np.allclose([float(x.split(':')[1]) for x in rp['per_seed'].split(';')], np.mean([per[a] for a in ALPHAS], axis=0), atol=1e-12),
      'pooled D_H = per-seed mean over alphas of D_H')
# Holm column present for post-round D_H rows, empty-equivalent for round 20
check(math.isfinite(float(find(rows, '0.2', M.DH_C, 'raw', 'citl', 40)['p_holm_post_rounds'])), 'Holm filled for post-outage rows')
check(find(rows, '0.2', M.DH_C, 'raw', 'citl', 20)['p_holm_post_rounds'] in ('nan', ''), 'Holm not applied to round 20')
rep = (out / 'bpaired_report.txt').read_text()
check('G4 NOT PASSED' in rep and 'SIMULATED' in rep and 'ADDITION' in rep and 'OUTAGE-ARM-ONLY' in rep, 'report carries the standing caveats and labels')
check('placebo' not in rep.lower().replace('no placebo', ''), 'report has no placebo content')
# C2: share results descriptive, no p-values in [B]
lines = rep.splitlines()
b_idx = [i for i, l in enumerate(lines) if l.startswith('[B] ')]
check(len(b_idx) == 3, '[B] section appears once per alpha')
for i in b_idx:
    blk = lines[i:i + 5]
    check('DESCRIPTIVE' in blk[0] and 'no p-values shown' in blk[0], '[B] heading says descriptive and no p-values')
    check(not any('sign-flip p' in l or 'Holm' in l for l in blk), '[B] lines carry no sign-flip p or Holm')
    check(all('mean ' in l and 'n ' in l for l in blk[1:5]), '[B] lines still carry mean, interval and n')
a_idx = [i for i, l in enumerate(lines) if l.startswith('[A] Round 40, D_H')]
check(all('sign-flip p' in lines[a_idx[0] + 1] for _ in [0]), '[A] D_H lines still show the frozen statistics (primary tests untouched)')
share_rows = [r for r in rows if r['contrast'] == M.SHARE_C]
check(len(share_rows) == 60 and all('descriptive (protocol sec. 5)' in r['note'] for r in share_rows), 'every paired-share row is labelled descriptive')
pi = [i for i, l in enumerate(lines) if l.startswith('===== pooled')][0]
pooled_blk = lines[pi:pi + 8]
check(not any('sign-flip p' in l or 'Holm' in l for l in pooled_blk) and 'no p-values shown' in pooled_blk[0], 'pooled report block shows no p-values and says so')
# C3: audit trail in report and checks file
chk_txt = (out / 'bpaired_checks.txt').read_text()
for nm, txt_ in (('report', rep), ('checks file', chk_txt)):
    check('DEVIATIONS / ADDITIONS / UNRESOLVED' in txt_, f'{nm}: audit section present')
    for lab in ('A1 [CHOICE]', 'A2 [ADDITION]', 'A3 [ADDITION]', 'A4 [ADDITION]', 'A5 [ADDITION]', 'U1 ', 'U2 ', 'U3 ',
                'PROTOCOL (implemented as written)', 'CHOICES AND ADDITIONS (not stated in the protocol)', 'UNRESOLVED (the protocol is silent'):
        check(lab in txt_, f'{nm}: contains {lab!r}')
    check(all(l in txt_ for l in M.AUDIT_LINES if l), f'{nm}: contains every audit line verbatim')
    check('min_denom=0.001' in txt_ , f'{nm}: default min_denom 0.001 preserved')
aud = '\n'.join(M.AUDIT_LINES)
check('not tuned' in aud and 'No fallback is implied' in aud and 'fails closed' in aud and 'no decision has been made' in aud, 'audit text states U1 not tuned, U3 fail-closed with no fallback, no decision made')
check('666859fe19b9a2e8b60a3f8449fdad9e3837bebf4b96495249c1f9ebd4e3bdf1' in aud, 'audit text cites the frozen protocol hash')
check(chk_txt.index('DEVIATIONS / ADDITIONS') < chk_txt.index('files read (sha256)'), 'checks file: audit section precedes the file-hash list')
check(not any(w in aud.lower() for w in ('placebo', 'novel', 'first ')), 'audit text has no placebo or novelty wording')

# ------------------------------------------------------------------------------------------------ 3. determinism, refusal to overwrite, dry-check
out2 = tmp / 'out2'
rc, _ = run(argv_for(tmp, out2))
check(rc == 0 and sha(out2 / 'bpaired_effects.csv') == sha(out / 'bpaired_effects.csv'), 'second run reproduces effects.csv byte for byte')
rc, txt = run(argv_for(tmp, out))
check(isinstance(rc, str) and 'already exists' in rc, 'refuses an existing out-dir')
out3 = tmp / 'out3'
rc, txt = run(argv_for(tmp, out3, ['--dry-check']))
check(rc == 0 and not out3.exists() and 'dry check passed' in txt, 'dry-check passes and writes nothing')
# paired-a integration with the real frozen script's own output
pa = {}
for al in ALPHAS:
    d = tmp / f'pa_{al}'
    with contextlib.redirect_stdout(io.StringIO()):
        F.main(['--scores', str(tmp / f'a_{al}.csv'), '--out-dir', str(d), '--seeds', *map(str, SEEDS), '--n-boot', '200'])
    pa[al] = d / 'paired_effects.csv'
pa_args = [x for al in ALPHAS for x in ('--paired-a', f'{al}={pa[al]}')]
out4 = tmp / 'out4'
rc, txt = run(argv_for(tmp, out4, pa_args))
check(rc == 0 and (out4 / 'bpaired_checks.txt').read_text().count('equal the frozen Baseline A paired output') == 3,
      f'cross-check against the frozen paired Baseline A output passes: {txt[:300]}')
txt_pa = pa['0.5'].read_text().replace('existing_o,citl,40', 'existing_o,citl,40')
rows_pa = readcsv(pa['0.5'])
for r in rows_pa:
    if r['contrast'].startswith('share') and r['variant'] == 'existing_g' and r['round'] == '40':
        head, _, rest = r['per_seed'].partition(':')
        r['per_seed'] = f'{head}:0.5;' + ';'.join(r['per_seed'].split(';')[1:])
bad_pa = tmp / 'pa_bad.csv'
with open(bad_pa, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_pa[0].keys()))
    w.writeheader()
    w.writerows(rows_pa)
args_bad = [x for al in ALPHAS for x in ('--paired-a', f'{al}={bad_pa if al == "0.5" else pa[al]}')]
rc, txt = run(argv_for(tmp, tmp / 'out5', args_bad))
check(rc == 2 and not (tmp / 'out5').exists() and 'frozen Baseline A paired output' in txt, 'tampered frozen paired output is caught')
shutil.rmtree(tmp)

# ------------------------------------------------------------------------------------------------ 4. em_converged is mandatory
def m_conv0(B, A):
    B[('0.5', 13)][17]['em_converged'] = 0


def m_conv_all_variants_one_row(B, A):
    for r in B[('1', 18)]:
        if r['arm'] == 'outage' and r['round'] == 45:
            r['em_converged'] = 0


def m_conv_blank(B, A):
    B[('0.2', 11)][5]['em_converged'] = float('nan')


def m_conv_two(B, A):
    B[('0.2', 11)][3]['em_converged'] = 2


for nm, fn in (('em_converged = 0 in one row', m_conv0), ('em_converged = 0 for a whole outage/round block', m_conv_all_variants_one_row),
               ('em_converged blank', m_conv_blank), ('em_converged = 2 (not exactly 1)', m_conv_two)):
    fails_cleanly(nm, fn, 'em_converged == 1 on every row')


def m_iters(B, A):
    B[('0.2', 12)][4]['em_iters'] = 0
    for r in B[('0.2', 12)]:
        if r['arm'] == 'outage' and r['round'] == 40:
            r['em_iters'] = 0


fails_cleanly('em_iters not positive', m_iters, 'em_iters is a positive integer')
check('--ignore-em' not in M.__doc__ and not any('converg' in a for a in ('--dry-check', '--allow-nonconfirmatory-seeds')), 'no bypass flag for em_converged exists')

# ------------------------------------------------------------------------------------------------ 5. cross-check against Baseline A
def m_a_raw(B, A):
    for r in A['0.5']:
        if (r['arm'], r['seed'], r['round'], r['variant']) == ('outage', 14, 40, 'raw'):
            r['citl'] += 1e-6


def m_a_ece(B, A):
    for r in A['1']:
        if (r['arm'], r['seed'], r['round'], r['variant']) == ('control', 18, 60, 'raw'):
            r['ece'] += 1e-5


def m_b_raw(B, A):
    for r in B[('0.2', 15)]:
        if (r['arm'], r['round'], r['variant']) == ('outage', 41, 'raw'):
            r['mean_pred'] += 1e-6
            r['citl'] += 1e-6


def m_b_exist(B, A):
    for r in B[('1', 11)]:
        if (r['arm'], r['round'], r['variant']) == ('outage', 40, 'existing_g'):
            r['citl'] += 1e-5


for nm, fn in (('Baseline A raw citl differs', m_a_raw), ('Baseline A raw ece differs', m_a_ece), ('Baseline B raw differs', m_b_raw)):
    fails_cleanly(nm, fn, 'Baseline B raw rows equal Baseline A raw rows')
fails_cleanly('existing_g differs between B and A', m_b_exist, 'existing_o/existing_g rows equal')


def m_a_tiny(B, A):
    for r in A['0.2']:
        if (r['arm'], r['seed'], r['round'], r['variant']) == ('outage', 11, 40, 'raw'):
            r['citl'] += 5e-10


tmp, B, A = fresh(m_a_tiny)
rc, txt = run(argv_for(tmp, tmp / 'out'))
check(rc == 0, f'a 5e-10 difference is inside the 1e-9 tolerance: {txt[:200]}')
shutil.rmtree(tmp)

# ------------------------------------------------------------------------------------------------ 6. grid, parsing, structure
def m_drop(B, A):
    del B[('0.2', 11)][10]


def m_dup(B, A):
    B[('0.2', 11)].append(copy.deepcopy(B[('0.2', 11)][10]))


def m_placebo(B, A):
    B[('0.2', 11)].extend({**copy.deepcopy(r), 'arm': 'placebo'} for r in B[('0.2', 11)] if r['arm'] == 'outage')


def m_seed(B, A):
    for r in B[('0.5', 12)]:
        r['seed'] = 13


def m_variant(B, A):
    B[('0.2', 11)][2]['variant'] = 'B3_mystery'


fails_cleanly('missing row', m_drop, 'exactly the 72-row grid')
fails_cleanly('duplicate row', m_dup, 'duplicate')
fails_cleanly('placebo rows present', m_placebo, 'exactly the 72-row grid')
fails_cleanly('seed inside file differs from folder', m_seed, 'exactly the 72-row grid')
fails_cleanly('unknown variant', m_variant, 'exactly the 72-row grid')
fails_cleanly('missing file', None, 'readable', skip={('0.5', 14)})


def m_nan(B, A):
    B[('1', 12)][3]['citl'] = float('nan')


fails_cleanly('non-finite citl', m_nan, 'numeric fields finite')


def m_b_log_fail(B, A):
    pass


fails_cleanly('Baseline B own checks file has a FAIL line', m_b_log_fail, 'no FAIL line', b_log_text='PASS ok\nFAIL  arm=outage broken\n')

# ------------------------------------------------------------------------------------------------ 7. internal consistency
def m_rawdelta(B, A):
    for r in B[('0.2', 11)]:
        if r['variant'] == 'raw' and r['round'] == 41:
            r['delta'] = 1e-3


def m_delta(B, A):
    for r in B[('0.2', 11)]:
        if (r['arm'], r['round'], r['variant']) == ('outage', 45, 'B1_full'):
            r['delta'] += 1e-6


def m_citl_def(B, A):
    for r in B[('0.2', 11)]:
        if (r['arm'], r['round'], r['variant']) == ('control', 45, 'B2_em'):
            r['mean_pred'] += 1e-5


def m_pifull(B, A):
    for r in B[('0.2', 11)]:
        r['pi_full'] = 0.1514


def m_pieval(B, A):
    for r in B[('0.2', 11)]:
        if r['arm'] == 'control' and r['round'] == 41:
            r['pi_EVAL'] = 0.151


def m_block(B, A):
    for r in B[('0.2', 11)]:
        if (r['arm'], r['round'], r['variant']) == ('outage', 50, 'B2_em'):
            r['pi_t_em_FIT'] = 0.2


def m_pair20(B, A):
    for r in B[('0.2', 11)]:
        if (r['arm'], r['round'], r['variant']) == ('outage', 20, 'B1_full'):
            r['ece'] += 1e-6


for nm, fn, ex in (('raw delta not 0', m_rawdelta, 'raw delta is exactly 0'), ('B1_full delta inconsistent with priors', m_delta, 'equals logit(prior)'),
                   ('citl != mean_pred - pi_EVAL', m_citl_def, 'citl = mean_pred - pi_EVAL'), ('pi_full not the frozen value', m_pifull, 'frozen protocol value'),
                   ('pi_EVAL changes inside a file', m_pieval, 'pi_EVAL identical'), ('priors differ across variants of one block', m_block, 'identical across the 6 variant rows'),
                   ('round 20 pairing broken', m_pair20, 'round 20: outage equals matched control')):
    fails_cleanly(nm, fn, ex)

# ------------------------------------------------------------------------------------------------ 8. present sets and Appendix A
def m_present_wrong(B, A):
    for r in B[('0.5', 13)]:
        if r['arm'] == 'outage' and r['round'] == 40:
            r['present'] = '0 1 2 3 4 5 6 7 8 9'
            r['n_present'] = 10


def m_present_swap(B, A):
    for r in B[('0.5', 13)]:
        if r['arm'] == 'outage' and r['round'] == 40:
            pres = r['present'].split()
            gone = sorted(set(map(str, range(10))) - set(pres))
            pres[0] = gone[0]          # keep size 6, change membership
            r['present'] = ' '.join(sorted(pres, key=int))


def m_present_41(B, A):
    for r in B[('0.5', 13)]:
        if r['arm'] == 'outage' and r['round'] == 41:
            r['present'] = '0 1 2 3 4 5 6 7 8'
            r['n_present'] = 9


fails_cleanly('outage round 40 has all clients', m_present_wrong, 'present sets')
fails_cleanly('outage round 40 has the wrong 6 clients (size right)', m_present_swap, 'Appendix A complement')
fails_cleanly('outage round 41 missing a client', m_present_41, 'present sets')
tmp, B, A = fresh(m_present_swap)
rc, txt = run(argv_for(tmp, tmp / 'out', appendix=False))
check(rc == 0, 'without Appendix A the swapped-membership fixture passes the size-only check (documents the weaker mode)')
shutil.rmtree(tmp)
tmp, B, A = fresh()
rc, txt = run(['--b-root', str(tmp / 'b'), '--out-dir', str(tmp / 'o'), '--seeds', '11', '12', '--baseline-a', f'0.2={tmp / "a_0.2.csv"}'])
check(rc == 2 and not (tmp / 'o').exists(), 'confirmatory mode without the flag rejects synthetic seeds, missing Appendix A and missing alphas')
check('--appendix-a supplied (required in confirmatory mode)' in txt and 'seeds equal the frozen confirmatory set' in txt, 'confirmatory-mode failures are named')
shutil.rmtree(tmp)

# ------------------------------------------------------------------------------------------------ 9. frozen-module hash guard
tmp, B, A = fresh()
fz = tmp / 'fz'
fz.mkdir()
shutil.copy(SCRIPT_DIR / M.FROZEN_NAME, fz / M.FROZEN_NAME)
with open(fz / M.FROZEN_NAME, 'a') as f:
    f.write('\n# tampered\n')
rc, txt = run(argv_for(tmp, tmp / 'o', ['--frozen-dir', str(fz)]))
check(rc == 2 and 'refusing to import a changed file' in txt and not (tmp / 'o').exists(), 'a modified frozen module is refused')
shutil.rmtree(tmp)

# ------------------------------------------------------------------------------------------------ 10. min-denominator exclusion
def m_small(B, A):
    s = 13
    for r in B[('0.2', s)]:
        pass
    # shrink the raw outage effect of seed 13 at round 40 to below 0.001 by moving outage raw CITL toward control
    by = {(r['arm'], r['round'], r['variant']): r for r in B[('0.2', s)]}
    tgt = by[('control', 40, 'raw')]['citl'] + 0.0004
    by[('outage', 40, 'raw')]['citl'] = tgt
    by[('outage', 40, 'raw')]['mean_pred'] = PI_EVAL + tgt
    for r in A['0.2']:
        if (r['arm'], r['seed'], r['round'], r['variant']) == ('outage', s, 40, 'raw'):
            r['citl'] = tgt
            r['mean_pred'] = PI_EVAL + tgt


tmp, B, A = fresh(m_small)
rc, txt = run(argv_for(tmp, tmp / 'out'))
check(rc == 0, f'small-denominator fixture runs: {txt[:200]}')
rows = readcsv(tmp / 'out' / 'bpaired_effects.csv')
r = find(rows, '0.2', M.SHARE_C, 'B1_full', 'citl', 40)
check(int(r['n']) == 7 and 'seeds excluded' in r['note'] and ' 13' in r['note'] and 'nan' in r['per_seed'], 'seed with |D_H raw| < 0.001 excluded, listed in the note')
check(not any(r['alpha'] == 'pooled' and r['contrast'] != M.DH_C for r in rows), 'no pooled share rows even when a seed is excluded')
r = find(rows, '0.5', M.SHARE_C, 'B1_full', 'citl', 40)
check(int(r['n']) == 8 and r['note'].endswith('none'), 'other alphas unaffected')
shutil.rmtree(tmp)

# ------------------------------------------------------------------------------------------------ 10b. C4: all-NaN and n < 2 paths
def shrink(B, A, al, s_, rnd, delta=0.0003):
    by = {(r['arm'], r['round'], r['variant']): r for r in B[(al, s_)]}
    tgt = by[('control', rnd, 'raw')]['citl'] + delta
    by[('outage', rnd, 'raw')]['citl'] = tgt
    by[('outage', rnd, 'raw')]['mean_pred'] = PI_EVAL + tgt
    for r in A[al]:
        if (r['arm'], r['seed'], r['round'], r['variant']) == ('outage', s_, rnd, 'raw'):
            r['citl'] = tgt
            r['mean_pred'] = PI_EVAL + tgt


def m_edge(B, A):
    for s_ in SEEDS:
        shrink(B, A, '0.2', s_, 45)            # all 8 excluded  -> n = 0
        shrink(B, A, '1', s_, 40)              # primary round, all 8 excluded -> n = 0
    for s_ in SEEDS[:7]:
        shrink(B, A, '0.2', s_, 41)            # 7 excluded -> n = 1
        shrink(B, A, '0.5', s_, 40)            # primary round, 7 excluded -> n = 1
    for s_ in SEEDS[:6]:
        shrink(B, A, '0.2', s_, 50)            # 6 excluded -> n = 2


tmp, B, A = fresh(m_edge)
rc, txt = run(argv_for(tmp, tmp / 'out'))
check(rc == 0, f'edge fixture (n = 0, 1, 2 shares) runs to completion: {txt[:300]}')
rows = readcsv(tmp / 'out' / 'bpaired_effects.csv')
rep = (tmp / 'out' / 'bpaired_report.txt').read_text()
nanf = lambda x: x == 'nan'
r0 = find(rows, '0.2', M.SHARE_C, 'B1_full', 'citl', 45)
check(r0['n'] == '0' and all(nanf(r0[k]) for k in ('mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi', 'p_signflip', 'p_holm_post_rounds')), 'n = 0: every statistic is NaN, nothing invented')
check(r0['n_pos'] == '0' and r0['n_neg'] == '0' and r0['per_seed'].count('nan') == 8 and all(str(x) in r0['note'] for x in SEEDS), 'n = 0: sign counts 0, per_seed all nan, all 8 seeds listed as excluded')
r1 = find(rows, '0.2', M.SHARE_C, 'B1_full', 'citl', 41)
check(r1['n'] == '1' and nanf(r1['mean']) and nanf(r1['t_lo']) and nanf(r1['boot_lo']) and nanf(r1['p_signflip']) and nanf(r1['p_holm_post_rounds']),
      'n = 1: n reported as 1; mean, intervals, p and Holm all NaN (no statistic from one seed)')
r2 = find(rows, '0.2', M.SHARE_C, 'B1_full', 'citl', 50)
tg2 = np.array([share_target('0.2', s_, 50, 'B1_full') for s_ in SEEDS[6:]])
lo2, hi2 = sps.t.interval(0.95, 1, loc=tg2.mean(), scale=sps.sem(tg2))
check(r2['n'] == '2' and abs(float(r2['mean']) - tg2.mean()) < 1e-9 and abs(float(r2['t_lo']) - lo2) < 1e-6 and abs(float(r2['t_hi']) - hi2) < 1e-6
      and abs(float(r2['p_signflip']) - bf_signflip(tg2)) < 1e-12, 'n = 2: mean, df = 1 t interval and sign-flip p match independent computation')
check(math.isfinite(float(find(rows, '0.2', M.SHARE_C, 'B1_full', 'citl', 40)['p_holm_post_rounds'])) and nanf(r0['p_holm_post_rounds']),
      'Holm ignores NaN p-values and still adjusts the finite ones in the family')
sec = rep[rep.index('===== alpha 0.2 ====='):rep.index('===== alpha 0.5 =====')]
check('R45 nan [0]' in sec and 'R41 nan [1]' in sec and 'R50 +' in sec, 'report [C] shows nan with n in brackets for n = 0 and n = 1')
sec1 = rep[rep.index('===== alpha 1 ====='):rep.index('===== pooled')]
bl = [l for l in sec1.splitlines() if l.startswith('  B1_full') and 'n 0' in l]
check(bool(bl) and 'mean nan' in bl[0] and 't95 [nan, nan]' in bl[0], 'report [B] prints nan and n 0 when the primary round has no usable seed')
sec5 = rep[rep.index('===== alpha 0.5 ====='):rep.index('===== alpha 1 =====')]
bl = [l for l in sec5.splitlines() if l.startswith('  B1_full') and 'n 1' in l]
check(bool(bl) and 'mean nan' in bl[0], 'report [B] prints nan and n 1 when the primary round has one usable seed')
check(not any(r['contrast'] == M.OUTONLY_C and r['n'] == '0' for r in rows if r['alpha'] == '0.2'), 'outage-arm-only shares are unaffected by the paired-denominator exclusions')
check(all(math.isfinite(float(r['mean'])) for r in rows if r['alpha'] == 'pooled'), 'pooled D_H rows stay finite (shares are never pooled)')
shutil.rmtree(tmp)
# direct: all-NaN and partial-NaN inputs to the pooling and the frozen statistics
nan = float('nan')
items = lambda vals: [(M.DH_C, 'raw', 'citl', 40, vals, ''), (M.SHARE_C, 'B1_full', 'citl', 40, vals, ''), (M.OUTONLY_C, 'B1_full', 'citl', 40, vals, '')]
pooled = M.pool_items([items([nan] * 8)] * 3)
check(len(pooled) == 1 and pooled[0][0] == M.DH_C and all(math.isnan(x) for x in pooled[0][4]), 'pool_items drops share rows and propagates all-NaN D_H')
res = F.analyse(pooled, list(range(8)), 50, 1)[0]
check(res['n'] == 0 and all(math.isnan(res[k]) for k in ('mean', 'sd', 't_lo', 'boot_lo', 'p_signflip', 'p_holm_post_rounds')), 'frozen analyse on all-NaN pooled input: n 0, NaN statistics, no exception')
part = [0.1, -0.2, nan, 0.3, 0.1, -0.1, 0.2, 0.0]
pooled = M.pool_items([items(part), items([0.1] * 8), items([0.2] * 8)])
res = F.analyse(pooled, list(range(8)), 50, 1)[0]
check(res['n'] == 7 and pooled[0][4][2] != pooled[0][4][2] and math.isfinite(res['mean']), 'partial NaN: the NaN seed drops out, n = 7, statistics finite')
one = F.analyse(M.pool_items([items([nan] * 7 + [0.5])] * 3), list(range(8)), 50, 1)[0]
check(one['n'] == 1 and math.isnan(one['mean']) and math.isnan(one['p_signflip']), 'n = 1 pooled input: reported n 1, statistics NaN')

# ------------------------------------------------------------------------------------------------ 11. no data access
src = (SCRIPT_DIR / 'baseline_b_paired_confirm.py').read_text()
check('np.load' not in src and '.npz' not in src.replace('No model, checkpoint, npz', '').replace('npz or array', '') and 'torch' not in src.replace('No test', ''),
      'script never loads npz/torch (static check)')
check(src.count("open(") >= 1 and "'x'" in src, 'outputs opened in exclusive mode')
check(sha(SCRIPT_DIR / M.FROZEN_NAME) == M.FROZEN_SHA, 'frozen module next to the tests still has the frozen hash')

print(f'{PASS} passed, {FAIL} failed')
sys.exit(1 if FAIL else 0)
