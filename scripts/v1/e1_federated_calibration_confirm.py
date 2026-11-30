"""E1 CONFIRMATORY COPY: federated post-hoc calibration (FedTemp, FedBin) under the scheduled outage, one alpha per run.
Read-only on all inputs. Derived from e1_federated_calibration.py (sha256 374d72b64d70f41493e39792aba6650fc990cbec48d8ab1a59d7124fe56b90f6,
which is NOT modified); the full line-by-line difference is in e1_confirm_vs_original.diff.

Specification: claude/e1_specification_proposal_2026-10-17.md (approved D1-D8, 2026-10-17) and
claude/protocol_confirmatory_v1_2026-10-17.md section 7 (frozen).

DIFFERENCES FROM THE ALPHA = 50 SCRIPT (all others are unchanged)
  1. FedTemp ELIGIBILITY (protocol s.7): a pseudo-client FIT shard is eligible only if it has >= 10 positives AND >= 10 negatives
     under E1's largest-remainder assignment (`targets`). FedTemp averages A_k (unweighted) over participants that are
     eligible AND whose fit succeeds. A shard that is eligible but whose fit raises (search boundary, constant probabilities)
     is excluded and counted. Per row: n_eligible, eligible_ids, excluded_ids, n_used, exclusion_reasons. If no participant is
     usable the row's A and all scores are NaN (missing, never imputed). FedBin uses all shards (no eligibility rule).
  2. Missing values (NaN) propagate to the contrasts; a contrast drops non-finite seeds before statistics, reports the
     remaining n and notes the number missing. Comparisons that decide checks are NaN-aware.
  3. One alpha per invocation (--alpha, recorded and checked against the config's partition_file folder). Arms: outage and
     control only (the alpha = 0.5 placebo is not authorised). Seeds must be a subset of the confirmatory list
     92 102 112 122 132 142 152 162; development seeds (172 182 192) are refused.
  4. New output e1_eligibility.csv (per seed and pseudo-client: FIT negatives, positives, eligible).
  5. Report text no longer states alpha = 50 / n = 5.

WHAT IT DOES
  For each arm (outage, placebo, control) x seed x checkpoint round R in 20,40,41,45,50,60, using the SAVED
  per-round probabilities only (standard/round_probs.npz), it fits two federated post-hoc calibrators on FIT-half rows
  held by 10 pseudo-clients and scores them on the POOLED EVAL half:
    FedTemp : each participating client k fits a logit multiplier A_k = 1/T_k (Baseline A's solver, imported, not copied);
              server takes the UNWEIGHTED mean A = mean_k A_k; one-shot (T = 1 round), local fit solved to convergence.
    FedBin  : 10 fixed-width bins on the raw probability, [m/10, (m+1)/10), last bin includes 1.0; clients send positive /
              negative counts per bin; server SUMS them; calibrated value = P/(P+N); empty bin -> identity (raw p).
  Each in two participation variants: 'present' = history.csv available_clients at round R; 'all' = clients 0-9.
  ROUND 40 IS THE ONLY ROUND WHERE present != all (outage and placebo arms). Every other round, and the control arm,
  has all 10 clients present, so the two variants coincide there (checked); those rounds are secondary checks.

PSEUDO-CLIENT ASSIGNMENT (D1)
  Validation rows have no client membership. FIT rows are assigned to 10 pseudo-clients class by class, mirroring
  make_alpha_partitions.py (per-class shuffle, then split into consecutive chunks): the per-class chunk sizes are the
  largest-remainder rounding of (FIT rows of class c) x (client k's share of class c in its TRAINING partition, from
  config.json client_sizes and client_positive_rate); ties go to the lower client index; shuffle RNG =
  numpy default_rng([20261018, seed, 0, c]). The same assignment is used for all three arms of a seed. EVAL rows are
  NOT assigned (D5: no per-client EVAL metrics in this run), so EVAL labels are used for scoring only.

DEPARTURES FROM MADDOCK, CORMODE & MAPLE (arXiv:2510.01987v1). This is a SIMPLIFIED, PARTIAL reproduction:
  binary task (their work is multiclass, scored by cwECE); non-DP (no clipping, no noise); FedTemp one-shot with the local
  problem solved to convergence by golden-section search, instead of T federated rounds of local optimisation; unweighted
  mean of A = 1/T as in their Alg. 2 (whether their code averages A or T is not stated); plain FedBin (their Alg. 1 with
  c = 2), NOT their recommended FedBBQ, no Bayesian averaging, no weighting scheme; bin count (10) and empty-bin rule
  (identity) are our choices; calibration data are simulated pseudo-client shards of the pooled validation FIT half, not
  real per-client calibration splits.

INPUTS (read only; nothing else is opened)
  <arm root>/seed_<S>/config.json, standard/history.csv, standard/labels_and_split.npz (y_val, fit_idx, ev_idx, heldout),
  standard/round_probs.npz (probs_fit, probs_eval, rounds); the schedule JSON named in config.json (if any);
  --baseline-a-scores (baseline_a_scores.csv) and --baseline-a-paired (paired_effects.csv): copied comparators;
  baseline_a_temperature_scaling.py and analyze_baseline_a_paired.py are IMPORTED after a SHA-256 check (functions reused).
  It never opens brfss_processed.npz, any X_* / y_train array, any checkpoint (*.pt), or any test-named file or key.
  It trains nothing and runs no forward pass.

COMPARATORS (D6): Baseline A (centralised TS, paired share 0.673) and existing o/g are COPIED from the existing output
  files, never recomputed; the E1 raw rows are checked against Baseline A's raw rows.

OUTPUT: --out-dir must not exist; created exclusively; every file opened with mode 'x'. Writes
  e1_assignment_seed<S>.npz, e1_scores.csv, e1_paired_effects.csv, e1_report.txt, e1_checks.txt.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path, PureWindowsPath

sys.dont_write_bytecode = True   # importing the two existing scripts must not create __pycache__ files

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROUNDS = (20, 40, 41, 45, 50, 60)
PRIMARY_ROUND = 40
PRE_ROUND = 20
POST_ROUNDS = (40, 41, 45, 50, 60)
N_CLIENTS = 10
M_BINS = 10
ASSIGN_SALT = 20261018
N_BOOT = 10000
BOOT_SEED = 20261018
MIN_DENOM = 0.001
PAIR_TOL = 1e-12
MIN_ELIG_POS = 10          # protocol s.7: eligible FedTemp shard needs >= 10 FIT positives ...
MIN_ELIG_NEG = 10          # ... and >= 10 FIT negatives
MIN_SEEDS_FOR_STATS = 2    # a contrast with fewer finite seeds is reported as missing (the t interval needs 2)
CONFIRMATORY_SEEDS = (92, 102, 112, 122, 132, 142, 152, 162)
ALLOWED_ARMS = ('outage', 'control')
ALPHAS = (0.2, 0.5, 1.0)
EXPECTED_SHA = {
    'baseline_a_temperature_scaling.py': 'd75b4b3cada458fd2ea37ebd681447578751ccaeef929214e61181a4513cffa3',
    'analyze_baseline_a_paired.py': '7e9bcf5d8a41920990623461048f51f135eecef7a663bb599c8d9d8d37109651',
}
E1_VARIANTS = ('raw', 'FedTemp_present', 'FedTemp_all', 'FedBin_present', 'FedBin_all')
CAL_VARIANTS = E1_VARIANTS[1:]
METRICS = ('citl', 'ece', 'brier', 'eval_logloss')
SHARE_CONTRAST = 'share of paired CITL offset removed = 1 - |D_H(v)|/|D_H(raw)|'
FORBIDDEN_NAME_PARTS = ('test', 'ckpt', 'brfss_processed', '.pt')
SCORE_COLS = ['arm', 'seed', 'round', 'variant', 'participants', 'n_participants', 'fit_rows', 'A', 'n_empty_bins',
              'n_eligible', 'eligible_ids', 'excluded_ids', 'n_used', 'exclusion_reasons',
              'citl', 'ece', 'brier', 'mean_pred', 'eval_logloss', 'pi_FIT', 'pi_EVAL']
OUT_COLS = ['contrast', 'variant', 'metric', 'round', 'n', 'mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi',
            'n_pos', 'n_neg', 'p_signflip', 'p_holm_post_rounds', 'per_seed', 'note']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def guard(path):
    """Refuse any path whose file name could be test data, a checkpoint or the raw data file."""
    name = Path(path).name.lower()
    bad = [p for p in FORBIDDEN_NAME_PARTS if p in name]
    if bad:
        raise PermissionError(f'refusing to open {path}: forbidden name part {bad}')
    return Path(path)


def load_module(name, expected_sha, folder=HERE):
    path = guard(Path(folder) / name)
    got = sha256(path)
    if got != expected_sha:
        raise RuntimeError(f'{name}: sha256 {got} != expected {expected_sha}; refusing to import a changed file')
    spec = importlib.util.spec_from_file_location(f'_e1_{Path(name).stem}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, got


# ----------------------------------------------------------------------------- assignment (D1)
def largest_remainder(total, weights):
    """Integer split of `total` proportional to `weights`; remainders to the largest fractional parts, ties to lower index."""
    w = np.asarray(weights, dtype=np.float64)
    if total < 0 or (w < 0).any() or w.sum() <= 0:
        raise ValueError('largest_remainder: bad input')
    quota = total * w / w.sum()
    base = np.floor(quota).astype(np.int64)
    rem = int(total - base.sum())
    order = np.argsort(-(quota - base), kind='stable')
    base[order[:rem]] += 1
    assert base.sum() == total
    return base


def class_counts_from_config(cfg):
    """(N_CLIENTS, 2) training counts per client and class, reconstructed EXACTLY from config.json.

    run_fedavg_control_v8.py writes client_positive_rate as float(y_train_k.mean()) on a float32 label array, so the
    stored rate is a float32 value and size*rate is not an exact integer in float64 (observed deviations up to ~1.7e-4).
    The positive count n1 is accepted only if float32(n1/size) == float32(rate) for n1 = round(size*rate) AND for neither
    neighbour n1-1, n1+1 (unique, exact reconstruction). Anything else stops the run; no numeric tolerance is used.
    """
    sizes = np.asarray(cfg['client_sizes'], dtype=np.int64)
    rates = np.asarray(cfg['client_positive_rate'], dtype=np.float64)
    if sizes.shape != (N_CLIENTS,) or rates.shape != (N_CLIENTS,):
        raise ValueError('config client_sizes / client_positive_rate must have 10 entries')
    pos = np.empty(N_CLIENTS, dtype=np.int64)
    for k, (n, r) in enumerate(zip(sizes, rates)):
        n1 = int(round(int(n) * float(r)))
        match = [c for c in (n1 - 1, n1, n1 + 1) if 0 <= c <= n and np.float32(c / n) == np.float32(r)]
        if match != [n1]:
            raise ValueError(f'client {k}: positive count not uniquely reconstructable from size {n} and rate {r!r} '
                             f'(float32 matches: {match})')
        pos[k] = n1
    return np.stack([sizes - pos, pos], axis=1)


def assign_fit(y_fit, counts, seed):
    """Pseudo-client membership (int8, length len(y_fit)) for FIT rows. Uses ONLY FIT labels and training class counts."""
    y_fit = np.asarray(y_fit)
    member = np.full(len(y_fit), -1, dtype=np.int8)
    targets = np.zeros((N_CLIENTS, 2), dtype=np.int64)
    for c in (0, 1):
        pos_c = np.flatnonzero(y_fit == c)
        idx = pos_c.copy()
        np.random.default_rng([ASSIGN_SALT, int(seed), 0, c]).shuffle(idx)
        t = largest_remainder(len(idx), counts[:, c])
        targets[:, c] = t
        for k, chunk in enumerate(np.split(idx, np.cumsum(t)[:-1])):
            member[chunk] = k
    if (member < 0).any():
        raise RuntimeError('assignment left FIT rows unassigned')
    return member, targets


# ----------------------------------------------------------------------------- calibrators (D2-D4)
def eligible_shards(targets):
    """Boolean array (N_CLIENTS,): FIT shard has >= MIN_ELIG_NEG negatives and >= MIN_ELIG_POS positives (protocol s.7).

    `targets` is E1's largest-remainder class counts per pseudo-client, so eligibility depends only on the assignment:
    identical for every arm and round of a seed.
    """
    t = np.asarray(targets)
    if t.shape != (N_CLIENTS, 2):
        raise ValueError('targets must have shape (10, 2)')
    return (t[:, 0] >= MIN_ELIG_NEG) & (t[:, 1] >= MIN_ELIG_POS)


def fedtemp_fit(probs_fit, y_fit, member, participants, fit_scale, eligible):
    """Unweighted mean of per-client logit multipliers A_k = 1/T_k over ELIGIBLE participants whose local fit succeeds.

    Returns (A, a_k, info). A is NaN when no participant is usable (missing, never imputed). info lists eligible ids, used
    ids, excluded ids (eligible but the local fit raised ValueError: boundary, constant probabilities, ...) and the reasons.
    """
    elig = [int(k) for k in participants if bool(eligible[int(k)])]
    a_k, used, excluded = [], [], []
    for k in elig:
        m = member == k
        try:
            a, _, _ = fit_scale(probs_fit[m], y_fit[m])
        except ValueError as e:
            excluded.append((k, str(e)[:60]))
            continue
        a_k.append(a)
        used.append(k)
    A = float(np.mean(a_k)) if a_k else float('nan')
    return A, a_k, {'eligible': elig, 'used': used, 'excluded': [k for k, _ in excluded], 'reasons': excluded}


def bin_index(p):
    p = np.asarray(p, dtype=np.float64)
    if (p < 0).any() or (p > 1).any() or not np.isfinite(p).all():
        raise ValueError('probabilities must be finite and in [0, 1]')
    return np.minimum(np.floor(p * M_BINS).astype(np.int64), M_BINS - 1)


def fedbin_fit(probs_fit, y_fit, member, participants):
    """Server-side sums of per-client positive/negative histograms over fixed-width bins."""
    P = np.zeros(M_BINS, dtype=np.int64)
    N = np.zeros(M_BINS, dtype=np.int64)
    for k in participants:
        m = member == k
        b = bin_index(probs_fit[m])
        yk = np.asarray(y_fit[m])
        P += np.bincount(b[yk == 1], minlength=M_BINS)
        N += np.bincount(b[yk == 0], minlength=M_BINS)
    return P, N


def fedbin_apply(p, P, N):
    p = np.asarray(p, dtype=np.float64)
    b = bin_index(p)
    tot = (P + N).astype(np.float64)
    val = np.divide(P.astype(np.float64), tot, out=np.zeros(M_BINS), where=tot > 0)
    return np.where(tot[b] > 0, val[b], p)


# ----------------------------------------------------------------------------- per-run processing
def read_history(path):
    with open(guard(path), newline='', encoding='utf-8') as f:
        return {int(h['round']): h for h in csv.DictReader(f)}


def resolve_schedule(cfg, project_root):
    rel = cfg['args'].get('schedule_file')
    if not rel:
        return None, None
    p = Path(project_root).joinpath(*PureWindowsPath(rel).parts)
    return guard(p), cfg.get('schedule_sha256')


def load_run(arm, seed, run_dir, project_root, bmod, chk):
    run_dir = Path(run_dir)
    mode = run_dir / 'standard'
    cfg = json.loads(guard(run_dir / 'config.json').read_text(encoding='utf-8'))
    chk(f'{arm} {seed}: config test_data_loaded is False', cfg.get('test_data_loaded') is False)
    chk(f'{arm} {seed}: config no_test is True', cfg['args'].get('no_test') is True)
    chk(f'{arm} {seed}: seed matches', int(cfg['args']['seed']) == seed, str(cfg['args'].get('seed')))
    ls = bmod.read_npz(guard(mode / 'labels_and_split.npz'), bmod.ALLOWED_NPZ['labels_and_split.npz'])
    rp = bmod.read_npz(guard(mode / 'round_probs.npz'), bmod.ALLOWED_NPZ['round_probs.npz'])
    chk(f'{arm} {seed}: no test keys in npz', not any('test' in k for k in list(ls) + list(rp)))
    y_val, fit_idx, ev_idx = ls['y_val'].astype(np.float64), ls['fit_idx'], ls['ev_idx']
    chk(f'{arm} {seed}: FIT and EVAL disjoint', len(np.intersect1d(fit_idx, ev_idx)) == 0)
    chk(f'{arm} {seed}: shapes match the split', rp['probs_fit'].shape[1] == len(fit_idx)
        and rp['probs_eval'].shape[1] == len(ev_idx) and rp['probs_fit'].shape[0] == len(rp['rounds']))
    chk(f'{arm} {seed}: labels binary', set(np.unique(y_val)) <= {0.0, 1.0})
    hist = read_history(mode / 'history.csv')
    sched_path, sched_sha = resolve_schedule(cfg, project_root)
    sched = None
    files = [run_dir / 'config.json', mode / 'labels_and_split.npz', mode / 'round_probs.npz', mode / 'history.csv']
    if sched_path is not None:
        got = sha256(sched_path)
        chk(f'{arm} {seed}: schedule sha256 equals config', got == sched_sha, f'{got} vs {sched_sha}')
        sched = {int(k): sorted(int(c) for c in v) for k, v in json.loads(sched_path.read_text(encoding='utf-8')).items()}
        files.append(sched_path)
    return {'cfg': cfg, 'y_val': y_val, 'fit_idx': fit_idx, 'ev_idx': ev_idx, 'rp': rp, 'hist': hist,
            'sched': sched, 'files': files}


def participants_at(run, R, arm, seed, chk):
    present = sorted(int(c) for c in run['hist'][R]['available_clients'].split())
    expected = run['sched'][R] if (run['sched'] is not None and R in run['sched']) else list(range(N_CLIENTS))
    chk(f'{arm} {seed} R{R}: history available_clients equal the schedule', present == expected, f'{present} vs {expected}')
    return present


def score_binned(q, y_ev, bmod):
    m = bmod.calibration_metrics(y_ev, q)
    return {'citl': m['mean_pred'] - m['prevalence'], 'ece': m['ece'], 'brier': m['brier'], 'mean_pred': m['mean_pred'],
            'eval_logloss': bmod.logloss(bmod.logit_clip(q), np.asarray(y_ev, dtype=np.float64))}


def process(arm, seed, run, member, eligible, bmod, ba_scores, chk):
    y_fit, y_ev = run['y_val'][run['fit_idx']], run['y_val'][run['ev_idx']]
    rounds = [int(x) for x in run['rp']['rounds']]
    rows = []
    for R in ROUNDS:
        chk(f'{arm} {seed}: round {R} saved', R in rounds and R in run['hist'])
        i = rounds.index(R)
        pf = run['rp']['probs_fit'][i].astype(np.float64)
        pe = run['rp']['probs_eval'][i]
        present = participants_at(run, R, arm, seed, chk)
        if R != PRIMARY_ROUND or arm == 'control':
            chk(f'{arm} {seed} R{R}: present == all (secondary round / control)', present == list(range(N_CLIENTS)))
        base = {'arm': arm, 'seed': seed, 'round': R, 'pi_FIT': float(y_fit.mean()), 'pi_EVAL': float(y_ev.mean())}
        raw = bmod.score(pe, y_ev, 1.0)
        rows.append({**base, 'variant': 'raw', 'participants': '', 'n_participants': '', 'fit_rows': '', 'A': 1.0,
                     'n_empty_bins': '', **raw})
        # L6: raw rows identical to Baseline A's raw rows
        ba_raw = ba_scores[(arm, seed, R, 'raw')]
        for m in METRICS:
            chk(f'{arm} {seed} R{R}: raw {m} equals Baseline A raw', abs(raw[m] - ba_raw[m]) <= PAIR_TOL,
                f'{raw[m]!r} vs {ba_raw[m]!r}')
        # L7a: FedTemp with one client holding all of FIT (fit_idx order) == Baseline A's fitted multiplier, exactly
        a_single, a_list, _ = fedtemp_fit(pf, y_fit, np.zeros(len(y_fit), dtype=np.int8), [0], bmod.fit_scale,
                                          np.ones(N_CLIENTS, dtype=bool))   # one client holding all of FIT: eligibility n/a
        ba_a = ba_scores[(arm, seed, R, 'TS')]['a_inv_T']
        chk(f'{arm} {seed} R{R}: FedTemp single-client == Baseline A a_inv_T (exact)', a_single == ba_a,
            f'{a_single!r} vs {ba_a!r} (diff {a_single - ba_a:.3e})')
        chk(f'{arm} {seed} R{R}: unweighted mean of one value is that value', a_list == [a_single])
        # L7b: FedBin-all (summed shard histograms) == binning on pooled FIT computed directly
        P_all, N_all = fedbin_fit(pf, y_fit, member, list(range(N_CLIENTS)))
        b = bin_index(pf)
        chk(f'{arm} {seed} R{R}: FedBin-all histograms == pooled FIT histograms (exact)',
            np.array_equal(P_all, np.bincount(b[y_fit == 1], minlength=M_BINS))
            and np.array_equal(N_all, np.bincount(b[y_fit == 0], minlength=M_BINS)))
        for label, parts in (('present', present), ('all', list(range(N_CLIENTS)))):
            fit_rows = int(np.isin(member, parts).sum())
            A, _, info = fedtemp_fit(pf, y_fit, member, parts, bmod.fit_scale, eligible)
            s = (bmod.score(pe, y_ev, A) if math.isfinite(A)
                 else {k: float('nan') for k in ('citl', 'ece', 'brier', 'mean_pred', 'eval_logloss')})
            rows.append({**base, 'variant': f'FedTemp_{label}', 'participants': ' '.join(map(str, parts)),
                         'n_participants': len(parts), 'fit_rows': fit_rows, 'A': A, 'n_empty_bins': '',
                         'n_eligible': len(info['eligible']), 'eligible_ids': ' '.join(map(str, info['eligible'])),
                         'excluded_ids': ' '.join(map(str, info['excluded'])), 'n_used': len(info['used']),
                         'exclusion_reasons': ';'.join(f'{k}={r}' for k, r in info['reasons']), **s})
            P, N = fedbin_fit(pf, y_fit, member, parts)
            q = fedbin_apply(pe, P, N)
            rows.append({**base, 'variant': f'FedBin_{label}', 'participants': ' '.join(map(str, parts)),
                         'n_participants': len(parts), 'fit_rows': fit_rows, 'A': '',
                         'n_empty_bins': int(((P + N) == 0).sum()), **score_binned(q, y_ev, bmod)})
    return rows


# ----------------------------------------------------------------------------- comparators (D6, copied)
def load_ba_scores(path):
    with open(guard(path), newline='', encoding='utf-8') as f:
        out = {}
        for r in csv.DictReader(f):
            key = (r['arm'], int(r['seed']), int(r['round']), r['variant'])
            out[key] = {k: (float(r[k]) if r[k] not in ('', None) else float('nan'))
                        for k in ('a_inv_T', 'citl', 'ece', 'brier', 'eval_logloss')}
    return out


def parse_per_seed(s):
    return {int(a): float(b) for a, b in (kv.split(':', 1) for kv in s.split(';') if kv)}


def load_ba_paired(path, seeds):
    """Copied per-seed values from the existing paired analysis (not recomputed)."""
    want = {('share', 'TS'), ('share', 'existing_o'), ('share', 'existing_g'), ('dh_raw', 'raw')}
    out, lines = {}, {}
    with open(guard(path), newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if int(r['round']) != PRIMARY_ROUND:
                continue
            if r['contrast'] == SHARE_CONTRAST and ('share', r['variant']) in want:
                key = ('share', r['variant'])
            elif r['contrast'] == 'D_H = outage - control' and r['variant'] == 'raw' and r['metric'] == 'citl':
                key = ('dh_raw', 'raw')
            else:
                continue
            ps = parse_per_seed(r['per_seed'])
            out[key] = [ps[s] for s in seeds]
            lines[key] = {c: r[c] for c in ('mean', 't_lo', 't_hi', 'boot_lo', 'boot_hi', 'n', 'note')}
    missing = want - set(out)
    if missing:
        raise RuntimeError(f'paired_effects.csv lacks {sorted(missing)}')
    return out, lines


def same(x, y):
    """Exact equality where NaN equals NaN (a missing value is the same missing value)."""
    return (math.isnan(x) and math.isnan(y)) or x == y


def differs(x, y, tol=PAIR_TOL):
    """True if x and y differ by more than tol; exactly one NaN counts as a difference; two NaN do not."""
    if math.isnan(x) or math.isnan(y):
        return not (math.isnan(x) and math.isnan(y))
    return abs(x - y) > tol


# ----------------------------------------------------------------------------- paired analysis
def build_items(table, arms, seeds, copied):
    def v_(a, s, r, var, m):
        return table[(a, s, r, var)][m]

    def d(a, s, r, var, m):
        return v_(a, s, r, var, m) - v_('control', s, r, var, m)
    items = []
    for a in [x for x in arms if x != 'control']:
        name = 'D_H = outage - control' if a == 'outage' else 'D_P = placebo - control'
        for var in E1_VARIANTS:
            for m in METRICS:
                for r in ROUNDS:
                    items.append((name, var, m, r, [d(a, s, r, var, m) for s in seeds], ''))
    shares = {}
    for var in CAL_VARIANTS:
        vals, excl = [], []
        for s in seeds:
            raw = d('outage', s, PRIMARY_ROUND, 'raw', 'citl')
            if abs(raw) < MIN_DENOM:
                vals.append(float('nan'))
                excl.append(str(s))
            else:
                vals.append(1.0 - abs(d('outage', s, PRIMARY_ROUND, var, 'citl')) / abs(raw))
        shares[var] = vals
        items.append((SHARE_CONTRAST, var, 'citl', PRIMARY_ROUND, vals,
                      f'E1 variant; seeds excluded (|D_H raw| < {MIN_DENOM}): {" ".join(excl) or "none"}'))
    for fam in ('FedBin', 'FedTemp'):
        items.append((f'PRIMARY C{1 if fam == "FedBin" else 2}: share(present) - share(all), round 40 only', fam, 'citl',
                      PRIMARY_ROUND, [p - q for p, q in zip(shares[f'{fam}_present'], shares[f'{fam}_all'])], ''))
        for m in ('citl', 'ece'):
            items.append((f'D_H(present) - D_H(all), round 40 only', fam, m, PRIMARY_ROUND,
                          [d('outage', s, PRIMARY_ROUND, f'{fam}_present', m) - d('outage', s, PRIMARY_ROUND, f'{fam}_all', m)
                           for s in seeds], ''))
    for var in CAL_VARIANTS:
        items.append(('PRIMARY C3: share(E1 variant) - share(Baseline A TS, copied)', var, 'citl', PRIMARY_ROUND,
                      [p - q for p, q in zip(shares[var], copied[('share', 'TS')])], 'Baseline A per-seed shares copied'))
        items.append(('PRIMARY C4: share(E1 variant) - share(existing_g, copied)', var, 'citl', PRIMARY_ROUND,
                      [p - q for p, q in zip(shares[var], copied[('share', 'existing_g')])], 'existing_g per-seed shares copied'))
    if 'placebo' in arms:
        for var in E1_VARIANTS:
            for m in ('citl', 'ece'):
                for r in ROUNDS:
                    items.append(('outage - placebo (= D_H - D_P)', var, m, r,
                                  [v_('outage', s, r, var, m) - v_('placebo', s, r, var, m) for s in seeds], ''))
    return items


def analyse(items, seeds, amod):
    rows = []
    for c, v, m, r, x, note in items:
        keep = [xi for xi in x if math.isfinite(xi)]
        n_miss = len(x) - len(keep)
        if len(keep) >= MIN_SEEDS_FOR_STATS:
            st = amod.paired_stats(keep, N_BOOT, BOOT_SEED)
        else:
            st = {k: float('nan') for k in ('mean', 'sd', 't_lo', 't_hi', 'boot_lo', 'boot_hi', 'p_signflip')}
            st.update(n=len(keep), n_pos=0, n_neg=0)
        if n_miss:
            note = (note + '; ' if note else '') + f'missing seeds (non-finite, not imputed): {n_miss}; statistics use n = {len(keep)}'
        rows.append({'contrast': c, 'variant': v, 'metric': m, 'round': r, **st, 'p_holm_post_rounds': float('nan'),
                     'per_seed': ';'.join(f'{s}:{xi!r}' for s, xi in zip(seeds, x)), 'note': note})
    fams = {}
    for i, row in enumerate(rows):
        if row['round'] in POST_ROUNDS:
            fams.setdefault((row['contrast'], row['variant'], row['metric']), []).append(i)
    for idx in fams.values():
        ok = [i for i in idx if math.isfinite(rows[i]['p_signflip'])]
        for i, a in zip(ok, amod.holm([rows[i]['p_signflip'] for i in ok])):
            rows[i]['p_holm_post_rounds'] = float(a)
    return rows


def fmt(x, nd=5):
    return 'nan' if not (isinstance(x, float) and math.isfinite(x)) else f'{x:+.{nd}f}'


def line(r, nd=5):
    return (f"mean {fmt(r['mean'], nd)}  t95 [{fmt(r['t_lo'], nd)}, {fmt(r['t_hi'], nd)}]  "
            f"boot95 [{fmt(r['boot_lo'], nd)}, {fmt(r['boot_hi'], nd)}]  pos/neg {r['n_pos']}/{r['n_neg']} of {r['n']}  "
            f"sign-flip p {r['p_signflip']:.4f}  Holm {r['p_holm_post_rounds']:.4f}  per seed {r['per_seed']}")


def report(rows, arms, seeds, copied_lines, alpha, all_rows):
    def pick(c, v, m, r):
        hit = [x for x in rows if x['contrast'] == c and x['variant'] == v and x['metric'] == m and x['round'] == r]
        return hit[0]
    n = len(seeds)
    out = [f'E1 (CONFIRMATORY COPY): FEDERATED POST-HOC CALIBRATION UNDER THE ALPHA = {alpha:g} OUTAGE (FedTemp, FedBin). '
           'Read-only; saved outputs only.',
           'FedTemp averages A_k over ELIGIBLE pseudo-client shards only (>= 10 FIT positives and >= 10 negatives); see [6].',
           f'Unit = seed, n = {n} ({" ".join(map(str, seeds))}). Minimum exact sign-flip p = {2 / 2 ** n:.4f}. No significance claims.',
           '*** ROUND 40 IS THE ONLY PRESENT-VERSUS-ALL COMPARISON. Rounds 20, 41, 45, 50, 60 have all clients present in every',
           '    arm (present == all, checked); they are SECONDARY checks only. Round 20 is the pre-outage pairing check. ***',
           'Fitting: FIT-half pseudo-client shards only. Scoring: pooled EVAL half only. Test split and checkpoints never opened.',
           'SIMPLIFIED, PARTIAL reproduction of Maddock, Cormode & Maple (arXiv:2510.01987v1): binary; non-DP; FedTemp one-shot,',
           '  local fit solved to convergence, unweighted mean of A = 1/T; plain FedBin (10 fixed-width bins, empty bin = identity),',
           '  no FedBBQ, no weighting; simulated pseudo-client calibration shards. Not a full reproduction.',
           f'Arms: {", ".join(arms)}. Bootstrap n={N_BOOT}, seed {BOOT_SEED}. Holm across rounds 40-60 within contrast/variant/metric.',
           '']
    out.append('[0] COPIED comparators, round 40 (verbatim from existing paired_effects.csv; NOT recomputed)')
    for key, lab in ((('share', 'TS'), 'Baseline A TS share'), (('share', 'existing_o'), 'existing_o share'),
                     (('share', 'existing_g'), 'existing_g share')):
        L = copied_lines[key]
        out.append(f"  {lab:22s} mean {L['mean']}  t95 [{L['t_lo']}, {L['t_hi']}]  boot95 [{L['boot_lo']}, {L['boot_hi']}]  n {L['n']}")
    out.append('')
    out.append('[1] PRIMARY, round 40: share of the paired CITL offset removed, by E1 variant')
    for v in CAL_VARIANTS:
        out.append(f'  {v:16s} {line(pick(SHARE_CONTRAST, v, "citl", PRIMARY_ROUND), 3)}')
    out.append('')
    out.append('[2] PRIMARY contrasts, round 40 only')
    for fam, c in (('FedBin', 'PRIMARY C1: share(present) - share(all), round 40 only'),
                   ('FedTemp', 'PRIMARY C2: share(present) - share(all), round 40 only')):
        out.append(f'  {c[:10]} {fam:8s} {line(pick(c, fam, "citl", PRIMARY_ROUND), 3)}')
    for v in CAL_VARIANTS:
        out.append(f'  C3 {v:16s} {line(pick("PRIMARY C3: share(E1 variant) - share(Baseline A TS, copied)", v, "citl", PRIMARY_ROUND), 3)}')
    for v in CAL_VARIANTS:
        out.append(f'  C4 {v:16s} {line(pick("PRIMARY C4: share(E1 variant) - share(existing_g, copied)", v, "citl", PRIMARY_ROUND), 3)}')
    out.append('')
    out.append('[3] Round 40, D_H (outage - control) by variant and metric')
    for m in METRICS:
        for v in E1_VARIANTS:
            out.append(f'  {m:12s} {v:16s} {line(pick("D_H = outage - control", v, m, PRIMARY_ROUND))}')
    out.append('')
    out.append('[4] SECONDARY: D_H citl and ece at rounds 20, 41, 45, 50, 60 (present == all at these rounds)')
    for r in (20, 41, 45, 50, 60):
        for v in ('raw', 'FedTemp_all', 'FedBin_all'):
            for m in ('citl', 'ece'):
                out.append(f'  R{r} {m:5s} {v:12s} {line(pick("D_H = outage - control", v, m, r))}')
    if 'placebo' in arms:
        out.append('')
        out.append('[5] SECONDARY: placebo, round 40: D_P and outage - placebo')
        for v in E1_VARIANTS:
            for m in ('citl', 'ece'):
                out.append(f'  D_P {m:5s} {v:16s} {line(pick("D_P = placebo - control", v, m, PRIMARY_ROUND))}')
                out.append(f'  O-P {m:5s} {v:16s} {line(pick("outage - placebo (= D_H - D_P)", v, m, PRIMARY_ROUND))}')
    out.append('')
    out.append('[6] FedTemp eligibility at round 40, outage arm (eligible set depends only on the assignment; present vs all differ)')
    for s in seeds:
        for v in ('FedTemp_present', 'FedTemp_all'):
            r_ = [x for x in all_rows if x['arm'] == 'outage' and x['seed'] == s and x['round'] == PRIMARY_ROUND and x['variant'] == v][0]
            out.append(f"  seed {s:>3} {v:16s} participants {r_['n_participants']:>2}  n_eligible {r_['n_eligible']:>2} "
                       f"[{r_['eligible_ids']}]  n_used {r_['n_used']:>2}  excluded [{r_['excluded_ids']}] {r_['exclusion_reasons']}")
    n_no = sum(1 for x in all_rows if x['variant'].startswith('FedTemp') and x['n_used'] == 0)
    out.append(f'  FedTemp rows with no usable participant (missing, not imputed): {n_no}')
    out += ['', 'LIMITATIONS',
            f'- alpha = {alpha:g} only (one invocation per alpha; pooling across alphas is a separate step); one scored round '
            f'inside the outage; n = {n} seeds.',
            '- FedTemp present-versus-all contrasts use different eligible sets (see [6]); read them with n_eligible, not as a pure participation effect.',
            '- FedTemp has no intercept term: it changes CITL only as a side effect of rescaling logits.',
            '- FedBin outputs at most 10 distinct values: equal-mass ECE then has fewer effective bins; read Brier/log-loss too.',
            '- pseudo-client membership of validation rows is simulated (label-conditional random assignment).',
            '- all-client fitting at round 40 is a counterfactual reference (absent clients calibrating without training).',
            '- E1 calibrators and Baseline A use individual FIT labels; o/g use label counts only: report them as separate groups.',
            '- validation FIT/EVAL halves only; not external validation; test split never opened.']
    return '\n'.join(out) + '\n'


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True, metavar='NAME=RUN_ROOT', help='outage, placebo, control')
    ap.add_argument('--baseline-a-scores', required=True)
    ap.add_argument('--baseline-a-paired', required=True)
    ap.add_argument('--project-root', default=str(HERE.parents[1]), help='root that config schedule paths are relative to')
    ap.add_argument('--alpha', required=True, type=float, help='Dirichlet alpha of this invocation: 0.2, 0.5 or 1')
    ap.add_argument('--seeds', nargs='+', type=int, default=list(CONFIRMATORY_SEEDS))
    ap.add_argument('--allow-nonconfirmatory-seeds', action='store_true', help=argparse.SUPPRESS)  # tests only
    ap.add_argument('--out-dir', required=True, help='must NOT exist; created exclusively')
    ap.add_argument('--dry-check', action='store_true', help='run every check and the analysis, write nothing')
    ap.add_argument('--module-dir', default=str(HERE), help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f'refusing: {out} already exists')
    if not out.parent.is_dir():
        sys.exit(f'parent folder missing: {out.parent}')
    if not any(math.isclose(a.alpha, x) for x in ALPHAS):
        sys.exit(f'--alpha must be one of {ALPHAS}')
    if not a.allow_nonconfirmatory_seeds and not set(a.seeds) <= set(CONFIRMATORY_SEEDS):
        sys.exit(f'seeds must be a subset of the confirmatory list {CONFIRMATORY_SEEDS}; got {a.seeds}')
    if len(set(a.seeds)) != len(a.seeds):
        sys.exit('duplicate seeds')
    bmod, bsha = load_module('baseline_a_temperature_scaling.py', EXPECTED_SHA['baseline_a_temperature_scaling.py'], a.module_dir)
    amod, asha = load_module('analyze_baseline_a_paired.py', EXPECTED_SHA['analyze_baseline_a_paired.py'], a.module_dir)
    checks = []

    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        if not ok:
            raise RuntimeError(f'CHECK FAILED {name} {detail}')
    arms = {}
    for spec in a.arm:
        name, _, root = spec.partition('=')
        chk(f'arm name {name} allowed', name in ALLOWED_ARMS)
        chk(f'arm {name} given once', name not in arms)
        arms[name] = Path(root)
    chk('outage and control arms given', 'outage' in arms and 'control' in arms)
    ba_scores = load_ba_scores(a.baseline_a_scores)
    copied, copied_lines = load_ba_paired(a.baseline_a_paired, a.seeds)
    order = [x for x in ('outage', 'control') if x in arms]
    table, all_rows, files, assignments = {}, [], [Path(a.baseline_a_scores), Path(a.baseline_a_paired)], {}
    for s in a.seeds:
        runs = {arm: load_run(arm, s, arms[arm] / f'seed_{s}', a.project_root, bmod, chk) for arm in order}
        ctl = runs['control']
        for arm in order:
            r = runs[arm]
            parts_ = str(r['cfg'].get('partition_file', '')).replace('\\', '/').split('/')
            chk(f'{arm} {s}: partition_file is inside folder a{a.alpha:g}', f'a{a.alpha:g}' in parts_, str(r['cfg'].get('partition_file')))
            chk(f'{arm} {s}: partition_sha256 equals control', r['cfg']['partition_sha256'] == ctl['cfg']['partition_sha256'])
            chk(f'{arm} {s}: client sizes/rates equal control', r['cfg']['client_sizes'] == ctl['cfg']['client_sizes']
                and r['cfg']['client_positive_rate'] == ctl['cfg']['client_positive_rate'])
            chk(f'{arm} {s}: y_val, fit_idx, ev_idx identical to control', np.array_equal(r['y_val'], ctl['y_val'])
                and np.array_equal(r['fit_idx'], ctl['fit_idx']) and np.array_equal(r['ev_idx'], ctl['ev_idx']))
            files += r['files']
        counts = class_counts_from_config(ctl['cfg'])
        y_fit = ctl['y_val'][ctl['fit_idx']]
        member, targets = assign_fit(y_fit, counts, s)
        member2, _ = assign_fit(y_fit, counts, s)
        chk(f'seed {s}: assignment deterministic', np.array_equal(member, member2))
        got = np.stack([np.bincount(member[y_fit == c], minlength=N_CLIENTS) for c in (0, 1)], axis=1)
        chk(f'seed {s}: shard class counts equal largest-remainder targets', np.array_equal(got, targets))
        chk(f'seed {s}: every FIT row in exactly one shard', len(member) == len(y_fit) and member.min() >= 0
            and member.max() < N_CLIENTS)
        eligible = eligible_shards(targets)
        chk(f'seed {s}: eligibility equals the >= {MIN_ELIG_POS} positive / >= {MIN_ELIG_NEG} negative rule on the targets',
            all(bool(eligible[k]) == (targets[k, 1] >= MIN_ELIG_POS and targets[k, 0] >= MIN_ELIG_NEG) for k in range(N_CLIENTS)))
        assignments[s] = (member, targets, counts)
        for arm in order:
            rows = process(arm, s, runs[arm], member, eligible, bmod, ba_scores, chk)
            all_rows += rows
            for row in rows:
                table[(arm, s, row['round'], row['variant'])] = row
        dh = [table[('outage', s, PRIMARY_ROUND, 'raw')]['citl'] - table[('control', s, PRIMARY_ROUND, 'raw')]['citl']]
        chk(f'seed {s}: E1 raw D_H(R40) equals copied Baseline A raw D_H', abs(dh[0] - copied[('dh_raw', 'raw')][a.seeds.index(s)]) <= PAIR_TOL)
    bad = [(arm, s, v, m) for arm in order if arm != 'control' for s in a.seeds for v in E1_VARIANTS for m in METRICS
           if differs(table[(arm, s, PRE_ROUND, v)][m], table[('control', s, PRE_ROUND, v)][m])]
    chk(f'round {PRE_ROUND}: every arm equals control for every E1 variant', not bad, str(bad[:5]))
    bad = [(arm, s, r, f) for arm in order for s in a.seeds for r in ROUNDS for f in ('FedTemp', 'FedBin')
           if (r != PRIMARY_ROUND or arm == 'control')
           and any(not same(table[(arm, s, r, f'{f}_present')][m], table[(arm, s, r, f'{f}_all')][m]) for m in METRICS)]
    chk('present and all variants identical wherever all clients are present', not bad, str(bad[:5]))
    rows = analyse(build_items(table, order, a.seeds, copied), a.seeds, amod)
    if a.dry_check:
        print(f'dry check passed: {len(checks)} checks, {len(all_rows)} score rows, {len(rows)} contrast rows; nothing written')
        return 0
    out.mkdir(parents=False, exist_ok=False)
    for s, (member, targets, counts) in assignments.items():
        with open(out / f'e1_assignment_seed{s}.npz', 'xb') as f:
            np.savez_compressed(f, fit_member=member, targets=targets, train_class_counts=counts)
    with open(out / 'e1_scores.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SCORE_COLS, restval='')
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (repr(r.get(k, '')) if isinstance(r.get(k, ''), float) else r.get(k, '')) for k in SCORE_COLS})
    with open(out / 'e1_eligibility.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['alpha', 'seed', 'client', 'fit_negatives', 'fit_positives', 'eligible'])
        for s, (member, targets, counts) in assignments.items():
            for k in range(N_CLIENTS):
                w.writerow([f'{a.alpha:g}', s, k, int(targets[k, 0]), int(targets[k, 1]),
                            int(targets[k, 0] >= MIN_ELIG_NEG and targets[k, 1] >= MIN_ELIG_POS)])
    with open(out / 'e1_paired_effects.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in OUT_COLS})
    with open(out / 'e1_report.txt', 'x', encoding='utf-8') as f:
        f.write(report(rows, order, a.seeds, copied_lines, a.alpha, all_rows))
    with open(out / 'e1_checks.txt', 'x', encoding='utf-8') as f:
        for name, ok, detail in checks:
            f.write(f'{"PASS" if ok else "FAIL"}  {name} {detail}\n')
        f.write(f'\nscript_sha256 {sha256(__file__)}\nimported baseline_a_temperature_scaling.py {bsha}\n'
                f'imported analyze_baseline_a_paired.py {asha}\npython {platform.python_version()} numpy {np.__version__}\n'
                f'settings rounds={ROUNDS} primary={PRIMARY_ROUND} bins={M_BINS} assign_salt={ASSIGN_SALT} '
                f'n_boot={N_BOOT} boot_seed={BOOT_SEED} min_denom={MIN_DENOM} min_elig_pos={MIN_ELIG_POS} '
                f'min_elig_neg={MIN_ELIG_NEG} min_seeds_for_stats={MIN_SEEDS_FOR_STATS}\nalpha {a.alpha:g}; seeds {a.seeds}\n'
                f'files read (sha256):\n')
        for p in sorted({str(x) for x in files}):
            f.write(f'  {sha256(p)}  {p}\n')
        for s in assignments:
            p = out / f'e1_assignment_seed{s}.npz'
            f.write(f'written assignment {sha256(p)}  {p.name}\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
