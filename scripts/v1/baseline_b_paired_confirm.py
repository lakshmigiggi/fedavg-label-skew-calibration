"""Baseline B, paired analysis for the confirmatory study (protocol v1, section 7). Read-only on all inputs.

WHAT IT DOES
  Takes the saved Baseline B score files (one per alpha x seed, written by baseline_b_prior_estimators.py) and the saved
  Baseline A score files (one per alpha), and computes, per alpha and for the seed-level mean over alphas:
    D_H(v)  = outage - control                       for CITL, ECE, Brier (per seed, per variant, per round)
    share   = 1 - |D_H(v)| / |D_H(raw)|              the PAIRED share removed, for B1_full and B2_em
              (primary round 40; rounds 41, 45, 50, 60 secondary; round 20 is the pairing check, D_H(raw) = 0 there)
  The same paired share is also computed for existing_o and existing_g (needed for the cross-check against the frozen
  Baseline A paired analysis) and an OUTAGE-ARM-ONLY share is reported, labelled as such, because the protocol requires
  that label whenever an outage-arm-only share is shown. B1_fit is descriptive only (D_H rows, no share): the protocol
  names only B1_full and B2_em for shares.

  The "pooled" block (alpha = pooled) holds D_H rows ONLY: the per-seed mean over alphas of D_H at a checkpoint round. It is
  supplementary, is NOT the protocol's primary outcome (D averaged over rounds 21-40), and carries no share rows. Share
  results are descriptive (protocol sec. 5 and 11); the report prints no p-values for them. The generated report and
  checks file end with a DEVIATIONS / ADDITIONS / UNRESOLVED section (A1-A5, U1-U3).

WHAT IT REQUIRES (any failure => nothing is written, exit code 2)
  * em_converged == 1 on EVERY row of EVERY Baseline B file (no bypass option exists), em_iters a positive integer.
  * Baseline B raw rows (citl, ece, brier, mean_pred) equal Baseline A raw rows for every arm/seed/round (tol 1e-9).
  * Complete 72-row grid per file (2 arms x 6 rounds x 6 variants), no duplicates, no extra rows, no placebo arm.
  * Internal consistency: delta of each variant equals the logit difference of the priors stored in the same row,
    citl = mean_pred - pi_EVAL, raw delta = 0, constant pi_FIT/pi_EVAL, pi_full equal to the frozen protocol value.
  * Pairing: round-20 rows of outage and control agree. Present sets: control all 10 at every round; outage 10 at rounds
    20/41/45/50/60 and the complement of the Appendix A absent set at round 40.
  * The frozen analyze_baseline_a_paired.py is imported only after a SHA-256 check and is NOT modified.

STATISTICS (all reused from the frozen module, unchanged): mean, SD, t95 (df = n-1), percentile bootstrap over seeds
  (rng seed 20261017, 10000 resamples), exact two-sided sign-flip p, Holm across the five post-outage rounds within
  contrast/variant/metric (exploratory). A seed is excluded from a share when |D_H(raw)| < min_denom (0.001, the constant of
  the frozen Baseline A paired script; the protocol text does not state one, see deviations).

WHAT IT DOES NOT DO
  No placebo analysis. No Platt scaling. No test data. No model, checkpoint, npz or array is opened; nothing is trained.
  No threshold decides anything; no novelty claim is made. Clients are simulated survey clients, not hospitals.

OUTPUT: --out-dir must not exist; created exclusively; files opened with mode 'x':
  bpaired_effects.csv, bpaired_report.txt, bpaired_checks.txt (the last lists the sha256 of every file read).
"""
import argparse
import csv
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FROZEN_NAME = 'analyze_baseline_a_paired.py'
FROZEN_SHA = '7e9bcf5d8a41920990623461048f51f135eecef7a663bb599c8d9d8d37109651'
ALPHAS = ('0.2', '0.5', '1')
SEEDS = (92, 102, 112, 122, 132, 142, 152, 162)
ROUNDS = (20, 40, 41, 45, 50, 60)
POST_ROUNDS = (40, 41, 45, 50, 60)
SHARE_ROUND = 40
B_VARIANTS = ('raw', 'existing_o', 'existing_g', 'B1_full', 'B1_fit', 'B2_em')
PRIOR_VARIANTS = ('raw', 'B1_full', 'B1_fit', 'B2_em')          # rows that carry delta, brier and mean_pred
SHARE_VARIANTS = ('B1_full', 'B2_em', 'existing_o', 'existing_g')
OUTAGE_ONLY_VARIANTS = ('B1_full', 'B2_em')
B_COLS = ['arm', 'seed', 'round', 'variant', 'n_present', 'present', 'delta', 'citl', 'ece', 'brier', 'mean_pred',
          'pi_full', 'pi_FIT', 'pi_EVAL', 'pi_s_hat_fwd_pass', 'pi_t_em_FIT', 'em_iters', 'em_converged',
          'diag_present_label_rate']
NUM = ('n_present', 'delta', 'citl', 'ece', 'brier', 'mean_pred', 'pi_full', 'pi_FIT', 'pi_EVAL', 'pi_s_hat_fwd_pass',
       'pi_t_em_FIT', 'em_iters', 'em_converged', 'diag_present_label_rate')
ROW_CONST = ('n_present', 'present', 'pi_full', 'pi_FIT', 'pi_EVAL', 'pi_s_hat_fwd_pass', 'pi_t_em_FIT', 'em_iters',
             'em_converged', 'diag_present_label_rate')
PI_FULL_FROZEN = 0.1513030857838742      # protocol v1, section 5
N_CLIENTS = 10
TOL_X = 1e-9                              # B-vs-A and internal-consistency tolerance
TOL_PAIR = 1e-9                           # round-20 pairing tolerance (Baseline A used 1e-12; B has a forward pass)
SHARE_C = 'share of paired CITL offset removed = 1 - |D_H(v)|/|D_H(raw)|'
OUTONLY_C = 'OUTAGE-ARM-ONLY share = 1 - |CITL(v)|/|CITL(raw)| in the outage arm (NOT the paired share)'
DH_C = 'D_H = outage - control'
EFFECT_COLS = ['alpha', 'contrast', 'variant', 'metric', 'round', 'n', 'mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi',
               'n_pos', 'n_neg', 'p_signflip', 'p_holm_post_rounds', 'per_seed', 'note']
READ = []


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def load_frozen(folder):
    path = Path(folder) / FROZEN_NAME
    got = sha256(path)
    if got != FROZEN_SHA:
        raise RuntimeError(f'{FROZEN_NAME}: sha256 {got} != expected {FROZEN_SHA}; refusing to import a changed file')
    spec = importlib.util.spec_from_file_location('_frozen_paired_a', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    READ.append(path)
    return mod


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=''):
        self.items.append((name, bool(ok), str(detail)[:300]))
        return bool(ok)

    def failed(self):
        return [i for i in self.items if not i[1]]


def fnum(s):
    s = (s or '').strip()
    return float('nan') if s == '' else float(s)


def close(a, b, tol):
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol


def logit(p):
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------------------------------------- Baseline B file
def load_b_file(path, alpha, seed, appendix, ck):
    """Returns (table, diag) or None when the file is structurally unusable. All findings go to ck."""
    tag = f'[a{alpha} seed {seed}]'
    READ.append(Path(path))
    try:
        with open(path, newline='', encoding='utf-8') as f:
            rd = csv.DictReader(f)
            fields = rd.fieldnames or []
            raw = list(rd)
    except OSError as e:
        ck.add(f'{tag} Baseline B scores file readable', False, e)
        return None
    miss = [c for c in B_COLS if c not in fields]
    if not ck.add(f'{tag} all {len(B_COLS)} expected columns present', not miss, miss):
        return None
    table, diag, seen, bad_parse = {}, {}, set(), []
    for r in raw:
        try:
            key = (r['arm'], int(r['seed']), int(r['round']), r['variant'])
            vals = {c: fnum(r[c]) for c in NUM}
        except ValueError as e:
            bad_parse.append(str(e)[:60])
            continue
        if key in seen:
            bad_parse.append(f'duplicate {key}')
        seen.add(key)
        table[key] = {**vals, 'present': r['present']}
    if not ck.add(f'{tag} every row parses and no duplicate key', not bad_parse, bad_parse[:3]):
        return None
    expected = {(a, seed, rnd, v) for a in ('outage', 'control') for rnd in ROUNDS for v in B_VARIANTS}
    grid_ok = ck.add(f'{tag} exactly the 72-row grid (2 arms x 6 rounds x 6 variants), seed {seed}, no extra or missing row, no placebo',
                     set(table) == expected and len(raw) == 72,
                     f'rows {len(raw)} missing {sorted(expected - set(table))[:3]} extra {sorted(set(table) - expected)[:3]}')
    if not grid_ok:
        return None
    # --- finiteness
    bad = []
    for k, t in table.items():
        need = list(NUM) if k[3] in PRIOR_VARIANTS else [c for c in NUM if c not in ('delta', 'brier', 'mean_pred')]
        bad += [(k, c) for c in need if not math.isfinite(t[c])]
    ck.add(f'{tag} numeric fields finite (existing_o/g may lack delta, brier, mean_pred)', not bad, bad[:3])
    # --- em_converged: required on every row, no bypass
    bad = [k for k, t in table.items() if t['em_converged'] != 1.0]
    ck.add(f'{tag} em_converged == 1 on every row ({len(table)} rows)', not bad, bad[:3])
    bad = [k for k, t in table.items() if not (math.isfinite(t['em_iters']) and t['em_iters'] >= 1 and t['em_iters'] == int(t['em_iters']))]
    ck.add(f'{tag} em_iters is a positive integer on every row', not bad, bad[:3])
    # --- per (arm, round) block consistency across variants
    bad = []
    for a in ('outage', 'control'):
        for rnd in ROUNDS:
            ref = table[(a, seed, rnd, 'raw')]
            for v in B_VARIANTS[1:]:
                t = table[(a, seed, rnd, v)]
                for c in ROW_CONST:
                    if (t[c] != ref[c]) and not (isinstance(ref[c], float) and math.isnan(ref[c]) and math.isnan(t[c])):
                        bad.append((a, rnd, v, c))
            diag[(a, rnd)] = {c: ref[c] for c in ROW_CONST}
    ck.add(f'{tag} priors, EM fields and present set identical across the 6 variant rows of each arm/round', not bad, bad[:3])
    # --- constants
    for c in ('pi_FIT', 'pi_EVAL', 'pi_full'):
        ck.add(f'{tag} {c} identical in every row', len({t[c] for t in table.values()}) == 1)
    pf = {t['pi_full'] for t in table.values()}
    ck.add(f'{tag} pi_full equals the frozen protocol value {PI_FULL_FROZEN!r} (|diff| <= 1e-12)',
           all(abs(x - PI_FULL_FROZEN) <= 1e-12 for x in pf), sorted(pf)[:2])
    # --- raw delta, delta consistency, CITL definition
    bad = [k for k, t in table.items() if k[3] == 'raw' and t['delta'] != 0.0]
    ck.add(f'{tag} raw delta is exactly 0', not bad, bad[:3])
    bad = []
    for a in ('outage', 'control'):
        for rnd in ROUNDS:
            d = diag[(a, rnd)]
            ok_p = all(0.0 < d[c] < 1.0 for c in ('pi_full', 'pi_FIT', 'pi_EVAL', 'pi_s_hat_fwd_pass', 'pi_t_em_FIT'))
            if not ok_p:
                bad.append((a, rnd, 'prior outside (0,1)'))
                continue
            for v, prior in (('B1_full', d['pi_full']), ('B1_fit', d['pi_FIT']), ('B2_em', d['pi_t_em_FIT'])):
                want = logit(prior) - logit(d['pi_s_hat_fwd_pass'])
                if abs(table[(a, seed, rnd, v)]['delta'] - want) > TOL_X:
                    bad.append((a, rnd, v))
    ck.add(f'{tag} delta of B1_full/B1_fit/B2_em equals logit(prior) - logit(pi_s_hat) from the same row (tol {TOL_X})', not bad, bad[:3])
    bad = [k for k, t in table.items() if k[3] in PRIOR_VARIANTS and abs(t['citl'] - (t['mean_pred'] - t['pi_EVAL'])) > TOL_X]
    ck.add(f'{tag} citl = mean_pred - pi_EVAL on every scored row (tol {TOL_X})', not bad, bad[:3])
    # --- present sets
    bad = []
    for rnd in ROUNDS:
        for a in ('outage', 'control'):
            d = diag[(a, rnd)]
            try:
                pres = sorted(int(x) for x in table[(a, seed, rnd, 'raw')]['present'].split())
            except ValueError:
                bad.append((a, rnd, 'unparsable present'))
                continue
            full = list(range(N_CLIENTS))
            if len(pres) != int(d['n_present']) or len(set(pres)) != len(pres) or not set(pres) <= set(full):
                bad.append((a, rnd, 'n_present/present mismatch'))
            elif a == 'control' or rnd != 40:
                if pres != full:
                    bad.append((a, rnd, 'expected all clients present'))
            else:
                if len(pres) != N_CLIENTS - 4:
                    bad.append((a, rnd, f'expected {N_CLIENTS - 4} present, got {len(pres)}'))
                if appendix is not None:
                    want = sorted(set(full) - set(appendix))
                    if pres != want:
                        bad.append((a, rnd, f'present {pres} != Appendix A complement {want}'))
    ck.add(f'{tag} present sets: control full; outage full except round 40 = complement of the Appendix A absent set'
           if appendix is not None else f'{tag} present sets: control full; outage full except round 40 with 4 absent (Appendix A NOT supplied)',
           not bad, bad[:3])
    # --- pairing at round 20
    bad = []
    for v in B_VARIANTS:
        to, tc = table[('outage', seed, 20, v)], table[('control', seed, 20, v)]
        for c in ('delta', 'citl', 'ece', 'brier', 'mean_pred', 'pi_s_hat_fwd_pass', 'pi_t_em_FIT'):
            if not close(to[c], tc[c], TOL_PAIR):
                bad.append((v, c))
    ck.add(f'{tag} round 20: outage equals matched control in every variant (tol {TOL_PAIR})', not bad, bad[:3])
    return table, diag


def check_b_log(path, tag, ck):
    READ.append(Path(path))
    try:
        txt = Path(path).read_text(encoding='utf-8')
    except OSError as e:
        ck.add(f'{tag} baseline_b_checks.txt readable', False, e)
        return
    lines = [x for x in txt.splitlines() if x.strip()]
    nf = [x for x in lines if x.startswith('FAIL')]
    npass = sum(1 for x in lines if x.startswith('PASS'))
    ck.add(f'{tag} its baseline_b_checks.txt has PASS lines and no FAIL line', npass > 0 and not nf, f'PASS {npass} FAIL {len(nf)}')


# ---------------------------------------------------------------------------------------------- cross-check vs Baseline A
def cross_check_a(alpha, tb_all, a_path, seeds, frozen, ck):
    tag = f'[a{alpha}]'
    READ.append(Path(a_path))
    try:
        ta = frozen.load_scores(a_path)
        arms, _ = frozen.validate(ta, list(seeds))
    except (RuntimeError, ValueError, OSError, KeyError) as e:
        ck.add(f'{tag} Baseline A file loads and passes the frozen validator', False, e)
        return None
    ck.add(f'{tag} Baseline A file loads and passes the frozen validator (arms {arms})', arms == ['outage', 'control'] or sorted(arms) == ['control', 'outage'], arms)
    mism, n = [], 0
    for s in seeds:
        for a in ('outage', 'control'):
            for r in ROUNDS:
                b, aa = tb_all[(s, a, r, 'raw')], ta[(a, s, r, 'raw')]
                for m in ('citl', 'ece', 'brier', 'mean_pred'):
                    n += 1
                    if not close(b[m], aa[m], TOL_X):
                        mism.append((s, a, r, m, b[m], aa[m]))
    ck.add(f'{tag} Baseline B raw rows equal Baseline A raw rows: citl, ece, brier, mean_pred, {n} comparisons (tol {TOL_X})', not mism, mism[:3])
    mism, n = [], 0
    for s in seeds:
        for a in ('outage', 'control'):
            for r in ROUNDS:
                for v in ('existing_o', 'existing_g'):
                    for m in ('citl', 'ece'):
                        n += 1
                        if not close(tb_all[(s, a, r, v)][m], ta[(a, s, r, v)][m], TOL_X):
                            mism.append((s, a, r, v, m))
    ck.add(f'{tag} ADDITION: Baseline B existing_o/existing_g rows equal Baseline A existing_o/existing_g rows: citl, ece, {n} comparisons (tol {TOL_X})', not mism, mism[:3])
    pf = {ta[k]['pi_FIT'] for k in ta}
    pe = {ta[k]['pi_EVAL'] for k in ta}
    bf = {tb_all[k]['pi_FIT'] for k in tb_all}
    be = {tb_all[k]['pi_EVAL'] for k in tb_all}
    ck.add(f'{tag} pi_FIT and pi_EVAL equal between Baseline A and Baseline B (tol 1e-12)',
           len(pf) == len(pe) == len(bf) == len(be) == 1 and abs(next(iter(pf)) - next(iter(bf))) <= 1e-12
           and abs(next(iter(pe)) - next(iter(be))) <= 1e-12, f'A {sorted(pf)} {sorted(pe)} B {sorted(bf)} {sorted(be)}')
    return ta


# ---------------------------------------------------------------------------------------------- contrasts
def build_items(T, seeds, min_denom):
    """T[(seed, arm, round, variant)] -> dict. Returns list of (contrast, variant, metric, round, per-seed list, note)."""
    def dh(s, r, v, m):
        return T[(s, 'outage', r, v)][m] - T[(s, 'control', r, v)][m]
    items = []
    for v in B_VARIANTS:
        for m in (('citl', 'ece') if v.startswith('existing') else ('citl', 'ece', 'brier')):
            for r in ROUNDS:
                items.append((DH_C, v, m, r, [dh(s, r, v, m) for s in seeds], ''))
    for v in SHARE_VARIANTS:
        for r in POST_ROUNDS:
            vals, excl = [], []
            for s in seeds:
                den = dh(s, r, 'raw', 'citl')
                if abs(den) < min_denom:
                    vals.append(float('nan'))
                    excl.append(str(s))
                else:
                    vals.append(1.0 - abs(dh(s, r, v, 'citl')) / abs(den))
            tagr = 'PRIMARY round' if r == SHARE_ROUND else 'secondary round'
            items.append((SHARE_C, v, 'citl', r, vals,
                          f'{tagr}; descriptive (protocol sec. 5); seeds excluded (|D_H raw| < {min_denom}): {" ".join(excl) if excl else "none"}'))
    for v in OUTAGE_ONLY_VARIANTS:
        for r in POST_ROUNDS:
            vals, excl = [], []
            for s in seeds:
                den = T[(s, 'outage', r, 'raw')]['citl']
                if abs(den) < min_denom:
                    vals.append(float('nan'))
                    excl.append(str(s))
                else:
                    vals.append(1.0 - abs(T[(s, 'outage', r, v)]['citl']) / abs(den))
            items.append((OUTONLY_C, v, 'citl', r, vals,
                          f'outage-arm-only, descriptive; seeds excluded (|CITL raw outage| < {min_denom}): {" ".join(excl) if excl else "none"}'))
    return items


POOLED_NOTE = ('ADDITION (supplementary, not in protocol): per-seed mean over the alphas of D_H at a checkpoint round; '
               'NOT the sec. 5 primary outcome (D averaged over rounds 21-40); p-values and Holm exploratory, not confirmatory')


def pool_items(per_alpha_items):
    """Pooled block = D_H rows only (C1). Share and outage-arm-only share rows are deliberately never pooled."""
    pooled = []
    for k, first in enumerate(per_alpha_items[0]):
        if first[0] != DH_C:
            continue
        c, v, m, r = first[:4]
        assert all(it[k][:4] == (c, v, m, r) for it in per_alpha_items)
        vals = np.array([it[k][4] for it in per_alpha_items], dtype=np.float64).mean(axis=0)   # NaN propagates
        pooled.append((c, v, m, r, [float(x) for x in vals], POOLED_NOTE))
    return pooled


def parse_per_seed(txt):
    out = {}
    for part in txt.split(';'):
        s, _, x = part.partition(':')
        out[int(s)] = float(x)
    return out


def compare_with_paired_a(alpha, path, rows, seeds, ck):
    tag = f'[a{alpha}]'
    READ.append(Path(path))
    try:
        with open(path, newline='', encoding='utf-8') as f:
            ref = list(csv.DictReader(f))
    except OSError as e:
        ck.add(f'{tag} frozen Baseline A paired effects file readable', False, e)
        return
    targets = [(DH_C, 'raw', 'citl'), (DH_C, 'existing_o', 'citl'), (DH_C, 'existing_g', 'citl'),
               (SHARE_C, 'existing_o', 'citl'), (SHARE_C, 'existing_g', 'citl')]
    bad, n = [], 0
    for c, v, m in targets:
        mine = next((r for r in rows if r['contrast'] == c and r['variant'] == v and r['metric'] == m and r['round'] == SHARE_ROUND), None)
        theirs = next((r for r in ref if r['contrast'] == c and r['variant'] == v and r['metric'] == m and int(r['round']) == SHARE_ROUND), None)
        if mine is None or theirs is None:
            bad.append((c[:20], v, 'row missing'))
            continue
        a, b = parse_per_seed(mine['per_seed']), parse_per_seed(theirs['per_seed'])
        if set(a) != set(b):
            bad.append((c[:20], v, 'seed sets differ'))
            continue
        for s in a:
            n += 1
            if not close(a[s], b[s], TOL_X):
                bad.append((c[:20], v, s, a[s], b[s]))
    ck.add(f'{tag} recomputed round-40 D_H (raw, existing_o, existing_g; CITL) and existing_o/g shares equal the frozen Baseline A paired output, {n} per-seed comparisons (tol {TOL_X})', not bad, bad[:3])


# ---------------------------------------------------------------------------------------------- report
AUDIT_LINES = [
    'DEVIATIONS / ADDITIONS / UNRESOLVED (audit trail; frozen protocol v1 sha256 666859fe19b9a2e8b60a3f8449fdad9e3837bebf4b96495249c1f9ebd4e3bdf1)',
    'Legend: PROTOCOL = stated in the frozen protocol; CHOICE = implementation choice the protocol does not state; ADDITION = computed or checked beyond the protocol; UNRESOLVED = the protocol is silent and no rule has been decided.',
    '',
    'PROTOCOL (implemented as written)',
    '- sec. 7: share removed = paired share 1 - |D_H(v)|/|D_H(raw)|, D_H = outage minus control, per alpha, for B1_full and B2_em; primary round 40; rounds 41, 45, 50, 60 secondary; round 20 is a pairing check; outage-arm-only shares are labelled as such.',
    '- sec. 8.3: analyze_baseline_a_paired.py is imported unchanged under a SHA-256 check; its statistics, Holm and bootstrap code are used as they are.',
    '- sec. 5 and 11: baseline comparisons are descriptive and no significance claim is made from these results. G-C4: deviations are listed here.',
    '',
    'CHOICES AND ADDITIONS (not stated in the protocol)',
    'A1 [CHOICE] Minimum denominator: a seed is excluded from a share when |D_H(raw)| < 0.001 (outage-arm-only share: |CITL raw| < 0.001). The value and rule are those of the frozen Baseline A paired script (default --min-denom 0.001); the protocol states none. The value was not tuned. Earlier Baseline A paired outputs (raw D_H, read during review) showed round-40 |D_H raw| between 0.012 and 0.066 with no seed below 0.001, and 1 to 7 of 8 seeds below 0.001 per alpha at rounds 41-60, so secondary-round shares can be undefined or ill-conditioned; n and the excluded seeds are shown for every share. This run recomputes all values from the Baseline B files.',
    'A2 [ADDITION] Extra blocking checks (a failure stops the run and writes nothing; none removes observations): em_converged == 1 on every row (the researcher\'s instruction, not a protocol statement); em_iters positive integer; pi_full equals the protocol value 0.1513030857838742 (1e-12); constant pi_FIT/pi_EVAL; EM fields identical across the six variant rows; delta = logit(prior) - logit(pi_s_hat); citl = mean_pred - pi_EVAL; Baseline B existing_o/existing_g equal Baseline A; pi_FIT/pi_EVAL equal between Baseline A and B; each Baseline B call\'s own checks file has no FAIL line; outage present set at round 40 equals the Appendix A complement; round-20 pairing at 1e-9 (Baseline A used 1e-12; Baseline B includes a forward pass).',
    'A3 [ADDITION] Pooled block: alpha = pooled holds D_H rows only, the per-seed mean over alphas of D_H at a checkpoint round. It is supplementary, is not the sec. 5 primary outcome (D averaged over rounds 21-40), and its p-values and Holm values are exploratory, not confirmatory. Pooled share rows were removed on review because they would introduce an estimand the protocol does not define (see U2).',
    'A4 [ADDITION] Optional --paired-a: round-40 D_H (raw, existing_o, existing_g; CITL) and existing_o/existing_g shares are compared with the frozen Baseline A paired outputs (1e-9).',
    'A5 [ADDITION] Without --appendix-a (allowed only with --allow-nonconfirmatory-seeds) the present-set check is size-only; confirmatory runs require Appendix A.',
    'Also added, outside A1-A5: share rows for existing_o/existing_g (cross-check support), D_H rows for B1_fit (descriptive, no share), outage-arm-only shares for B1_full/B2_em, secondary-round shares, and Holm across the five post-outage rounds (the frozen script\'s rule, exploratory; the protocol\'s Holm is across alphas for the primary outcome). p-value and Holm columns in the CSV for share rows are computed by the frozen code and are not reported as evidence.',
    '',
    'UNRESOLVED (the protocol is silent; no decision has been made here)',
    'U1 The value of the minimum denominator (A1). It is carried over from Baseline A. Changing it after seeing results would be tuning.',
    'U2 How per-seed shares are summarised, and whether or how shares are combined across alphas. This script follows the frozen Baseline A paired precedent (per-seed ratio, then mean over seeds, per alpha). The alternative 1 - |mean D_H(v)|/|mean D_H(raw)| and any cross-alpha share are not computed.',
    'U3 What to do if em_converged != 1 anywhere. No population rule exists; the script fails closed (no analysis, nothing written). No fallback is implied.',
]


def report_text(rows_by, seeds, alphas, settings, F):
    fmt, line, pick = F.fmt, F.line, F.pick
    n = len(seeds)
    out = ['BASELINE B, PAIRED ANALYSIS (outage minus matched no-outage control), confirmatory study. Read-only; inputs are saved scores only.',
           f'Unit = seed, n = {n} ({" ".join(map(str, seeds))}); alphas {", ".join(alphas)}. Exact sign-flip p has minimum {2 / 2 ** n:.4f} for n = {n}.',
           'Clients are SIMULATED survey clients (BRFSS), not hospitals. Validation data only (FIT/EVAL halves of the pooled validation set); test split not opened.',
           'Round 40 is the primary baseline round (the only scored round inside the outage window 21-40), fixed in protocol v1.',
           'Share removed = 1 - |D_H(v)|/|D_H(raw)|, D_H = outage - control. Outage-arm-only shares are labelled as such and are NOT the paired share.',
           'Share results are DESCRIPTIVE (protocol sec. 5 and 11); no p-values are shown for them in this report.',
           'B1_full uses the known all-client prior (training counts); B2_em uses a count-free, label-free EM prior (Saerens et al. 2002); B1_fit uses FIT labels and is descriptive only.',
           'em_converged == 1 was required on every row. Holm = across the five post-outage rounds within contrast/variant/metric (exploratory).',
           'The "pooled" block (per-seed mean over alphas of D_H only; no shares) is a supplementary ADDITION, not the sec. 5 primary outcome. No decision threshold is applied. No novelty claim is made (literature gate G4 NOT PASSED).',
           f'Settings: {settings}', '']
    for al in alphas:
        rows = rows_by[al]
        out.append(f'===== alpha {al} =====')
        out.append(f'[A] Round {SHARE_ROUND}, D_H (outage - control), CITL')
        for v in B_VARIANTS:
            out.append(f'  {v:11s} {line(pick(rows, DH_C, v, "citl", SHARE_ROUND))}')
        out.append(f'[B] Round {SHARE_ROUND}, PAIRED share of the CITL offset removed (primary; DESCRIPTIVE per protocol sec. 5; no p-values shown)')
        for v in SHARE_VARIANTS:
            r = pick(rows, SHARE_C, v, 'citl', SHARE_ROUND)
            out.append(f"  {v:11s} mean {fmt(r['mean'], 3)}  t95 [{fmt(r['t_lo'], 3)}, {fmt(r['t_hi'], 3)}]  "
                       f"boot95 [{fmt(r['boot_lo'], 3)}, {fmt(r['boot_hi'], 3)}]  n {r['n']}  ({r['note']})")
        out.append('[C] Secondary rounds, PAIRED share (mean over seeds; n in brackets; descriptive)')
        for v in ('B1_full', 'B2_em'):
            parts = []
            for rr in POST_ROUNDS:
                r = pick(rows, SHARE_C, v, 'citl', rr)
                parts.append(f"R{rr} {fmt(r['mean'], 3)} [{r['n']}]")
            out.append(f'  {v:11s} ' + '   '.join(parts))
        out.append(f'[D] Round {SHARE_ROUND}, OUTAGE-ARM-ONLY share (NOT the paired share; descriptive)')
        for v in OUTAGE_ONLY_VARIANTS:
            r = pick(rows, OUTONLY_C, v, 'citl', SHARE_ROUND)
            out.append(f"  {v:11s} mean {fmt(r['mean'], 3)}  n {r['n']}  ({r['note']})")
        out.append('')
    out.append('===== pooled over alphas: SUPPLEMENTARY ADDITION, D_H only, not the sec. 5 primary outcome; no p-values shown =====')
    out.append(f'[A] Round {SHARE_ROUND}, per-seed mean over alphas of D_H (outage - control), CITL')
    for v in B_VARIANTS:
        r = pick(rows_by['pooled'], DH_C, v, 'citl', SHARE_ROUND)
        out.append(f"  {v:11s} mean {fmt(r['mean'])}  t95 [{fmt(r['t_lo'])}, {fmt(r['t_hi'])}]  "
                   f"boot95 [{fmt(r['boot_lo'])}, {fmt(r['boot_hi'])}]  pos/neg {r['n_pos']}/{r['n_neg']} of {r['n']}")
    out.append('')
    out += AUDIT_LINES
    out += ['', 'LIMITATIONS',
            f'- n = {n} seeds per alpha; the bootstrap over seeds tends to be too narrow for small n; read the t-interval alongside it.',
            '- one scored round inside the outage window; secondary rounds and Holm adjustments are exploratory.',
            '- B1_full and B2_em are logit-shift corrections around the model\'s implicit prior (mean forward-pass probability on present clients); they leave the calibration slope unchanged.',
            '- the share is unstable when |D_H(raw)| is small; seeds below min_denom are excluded and listed in the note column; a share with n < 2 has no interval or p-value.',
            '- validation data only; results apply to these runs, simulated clients and this label-skew construction.']
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------------------------------------- main
def parse_assign(items, alphas, flag, ck):
    d = {}
    for spec in items or []:
        a, sep, p = spec.partition('=')
        if not sep or a in d:
            ck.add(f'{flag} {spec!r} has the form ALPHA=PATH with a unique alpha', False)
        else:
            d[a] = p
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--b-root', required=True, help='folder holding baseline_b_a<alpha>_seed<seed>/baseline_b_scores.csv')
    ap.add_argument('--baseline-a', action='append', required=True, metavar='ALPHA=PATH', help='baseline_a_scores.csv per alpha')
    ap.add_argument('--paired-a', action='append', default=[], metavar='ALPHA=PATH',
                    help='optional: frozen Baseline A paired_effects csv per alpha, for the existing_o/g cross-check')
    ap.add_argument('--appendix-a', default=None, help='appendix_a_expected_partitions csv (alpha, seed, absent_clients)')
    ap.add_argument('--alphas', nargs='+', default=list(ALPHAS))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--out-dir', required=True, help='must NOT exist; created exclusively')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--boot-seed', type=int, default=20261017)
    ap.add_argument('--min-denom', type=float, default=0.001)
    ap.add_argument('--frozen-dir', default=str(HERE), help='folder holding the frozen analyze_baseline_a_paired.py')
    ap.add_argument('--dry-check', action='store_true', help='run every check and the analysis, write nothing')
    ap.add_argument('--allow-nonconfirmatory-seeds', action='store_true', help='for synthetic tests only')
    a = ap.parse_args(argv)
    READ.clear()
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f'refusing: {out} already exists')
    if not out.parent.is_dir():
        sys.exit(f'parent folder missing: {out.parent}')
    ck = Checks()
    try:
        F = load_frozen(a.frozen_dir)
    except (RuntimeError, OSError) as e:
        print(f'FATAL {e}')
        return 2
    alphas, seeds = list(a.alphas), list(a.seeds)
    if not a.allow_nonconfirmatory_seeds:
        ck.add('alphas equal the frozen confirmatory set', tuple(alphas) == ALPHAS, alphas)
        ck.add('seeds equal the frozen confirmatory set (92..162)', tuple(seeds) == SEEDS, seeds)
        ck.add('--appendix-a supplied (required in confirmatory mode)', a.appendix_a is not None)
    ck.add('seeds are unique', len(set(seeds)) == len(seeds))
    a_paths = parse_assign(a.baseline_a, alphas, '--baseline-a', ck)
    p_paths = parse_assign(a.paired_a, alphas, '--paired-a', ck)
    ck.add('--baseline-a given for every alpha and no other', set(a_paths) == set(alphas), sorted(a_paths))
    ck.add('--paired-a, if given, covers every alpha and no other', not p_paths or set(p_paths) == set(alphas), sorted(p_paths))
    appendix = {}
    if a.appendix_a:
        READ.append(Path(a.appendix_a))
        try:
            with open(a.appendix_a, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    appendix[(r['alpha'], int(r['seed']))] = [int(x) for x in r['absent_clients'].strip('[]').split(',') if x.strip() != '']
        except (OSError, KeyError, ValueError) as e:
            ck.add('Appendix A file readable with columns alpha, seed, absent_clients', False, e)
        else:
            ck.add('Appendix A covers every alpha x seed analysed, 4 absent clients each',
                   all((al, s) in appendix and len(appendix[(al, s)]) == 4 for al in alphas for s in seeds),
                   [(al, s) for al in alphas for s in seeds if (al, s) not in appendix][:4])
    if ck.failed():
        return finish(ck, a, None, None, F, None)
    T_by_alpha, items_by_alpha, rows_by = {}, {}, {}
    for al in alphas:
        T = {}
        for s in seeds:
            d = Path(a.b_root) / f'baseline_b_a{al}_seed{s}'
            res = load_b_file(d / 'baseline_b_scores.csv', al, s, appendix.get((al, s)) if appendix else None, ck)
            check_b_log(d / 'baseline_b_checks.txt', f'[a{al} seed {s}]', ck)
            if res is not None:
                for (arm, sd, rnd, v), t in res[0].items():
                    T[(s, arm, rnd, v)] = t
        T_by_alpha[al] = T
        if len(T) == len(seeds) * 72:
            cross_check_a(al, T, a_paths.get(al, ''), seeds, F, ck)
    if ck.failed():
        return finish(ck, a, None, None, F, None)
    for al in alphas:
        items_by_alpha[al] = build_items(T_by_alpha[al], seeds, a.min_denom)
    items_by_alpha['pooled'] = pool_items([items_by_alpha[al] for al in alphas])
    for al in alphas + ['pooled']:
        rows_by[al] = F.analyse(items_by_alpha[al], seeds, a.n_boot, a.boot_seed)
    for al in alphas:
        if al in p_paths:
            compare_with_paired_a(al, p_paths[al], rows_by[al], seeds, ck)
    if ck.failed():
        return finish(ck, a, None, None, F, None)
    settings = f'n_boot={a.n_boot} boot_seed={a.boot_seed} min_denom={a.min_denom} tol_cross={TOL_X} tol_pair={TOL_PAIR}'
    return finish(ck, a, rows_by, settings, F, (alphas, seeds))


def finish(ck, a, rows_by, settings, F, meta):
    fails = ck.failed()
    if fails:
        print(f'{len(fails)} CHECK(S) FAILED; nothing written')
        for name, _, detail in fails[:25]:
            print(f'FAIL  {name} {detail}')
        return 2
    n_rows = sum(len(v) for v in rows_by.values())
    if a.dry_check:
        print(f'dry check passed: {len(ck.items)} checks, {n_rows} effect rows; nothing written')
        return 0
    out = Path(a.out_dir)
    alphas, seeds = meta
    out.mkdir(parents=False, exist_ok=False)
    with open(out / 'bpaired_effects.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=EFFECT_COLS)
        w.writeheader()
        for al in alphas + ['pooled']:
            for r in rows_by[al]:
                row = {k: (repr(r[k]) if isinstance(r.get(k), float) else r.get(k, '')) for k in EFFECT_COLS}
                row['alpha'] = al
                w.writerow(row)
    with open(out / 'bpaired_report.txt', 'x', encoding='utf-8') as f:
        f.write(report_text(rows_by, seeds, alphas, settings, F))
    with open(out / 'bpaired_checks.txt', 'x', encoding='utf-8') as f:
        for name, ok, detail in ck.items:
            f.write(f'{"PASS" if ok else "FAIL"}  {name} {detail}\n')
        f.write(f'\nscript_sha256 {sha256(__file__)}\nfrozen_module {FROZEN_NAME} sha256 {FROZEN_SHA}\nsettings {settings}\n'
                f'alphas {alphas}\nseeds {seeds}\n\n' + '\n'.join(AUDIT_LINES) + '\n\nfiles read (sha256):\n')
        for p in READ:
            f.write(f'  {sha256(p)}  {p}\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())