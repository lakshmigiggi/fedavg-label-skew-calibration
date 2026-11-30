"""Baseline B: count-free prior estimation (Saerens-Elkan EM) vs. known-prior adjustment, scored on the v8 EVAL half.

READ-ONLY with respect to every existing experiment file. It trains nothing, fine-tunes nothing, never reads a test
array, never reads X_val/X_test, and writes ONLY into --out-dir, which must not exist yet (created exclusively).

What it does, per (arm, seed, checkpoint round R in 20,40,41,45,50,60):
  1. present set = `available_clients` of round R in the run's history.csv.
  2. inference-only forward pass of ckpt_r{R}.pt on the PRESENT clients' X_train rows (no gradients, eval mode).
  3. pi_s_hat = mean forward-pass probability on those rows. This is the model's IMPLICIT training prior, estimated
     from predictions alone (no labels, no counts). Standard-mode runs have pos_weight 1, so a calibrated model's
     mean prediction on its own training distribution is its prior.
  4. Variants, each a logit shift delta applied to the saved raw EVAL probabilities (round_probs.npz) and scored on EVAL:
       raw
       B1_full : delta = logit(pi_full) - logit(pi_s_hat)   KNOWN prior (training-partition counts, all clients)
       B1_fit  : delta = logit(pi_FIT)  - logit(pi_s_hat)   KNOWN prior (validation FIT-half labels), secondary
       B2_em   : delta = logit(pi_t)    - logit(pi_s_hat), pi_t by Saerens EM on the unlabeled FIT-half posteriors
                 (COUNT-FREE and LABEL-FREE target prior; the only estimated prior that can see absent clients)
  5. Diagnostics only (never used for any delta): present-client label rate, pi_full, pi_FIT, pi_EVAL.
  Existing families o/g are copied read-only from history.csv columns pc{o,g}_* for side-by-side comparison.

Scored only at the six checkpoint rounds. Nothing is claimed about other rounds.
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
ALLOWED_DATA_KEYS = ('X_train', 'y_train')          # nothing else is ever read from brfss_processed.npz


# ---------------------------------------------------------------- pure numpy core (tested on synthetic fixtures)
def logit(x):
    x = float(x)
    if not 0.0 < x < 1.0:
        raise ValueError(f'prior {x} outside (0,1)')
    return float(np.log(x / (1 - x)))


def logit_shift(probs, delta):
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1 - EPS)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + delta)))


def calibration_metrics(y, probs, bins=10):
    """Identical to run_fedavg_control_v8.calibration_metrics (equal-mass ECE, Brier, mean prediction)."""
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


def em_target_prior(posteriors, pi_source, tol=1e-12, max_iter=5000):
    """Saerens et al. (2002) EM for a binary target prior from unlabeled posteriors computed under pi_source.
    Returns (pi_target, n_iter, converged). The same prior-ratio adjustment as Xu & Huang Eq. 5 / Elkan 2001."""
    p = np.clip(np.asarray(posteriors, dtype=np.float64), EPS, 1 - EPS)
    if not 0.0 < pi_source < 1.0:
        raise ValueError('pi_source outside (0,1)')
    pt = pi_source
    for it in range(1, max_iter + 1):
        a = p * (pt / pi_source)
        b = (1 - p) * ((1 - pt) / (1 - pi_source))
        new = float(np.mean(a / (a + b)))
        if abs(new - pt) < tol:
            return new, it, True
        pt = new
    return pt, max_iter, False


def implicit_source_prior(present_probs):
    """Label-free, count-free estimate of the model's implicit prior: mean prediction on the present clients' data."""
    return float(np.mean(present_probs))


def score_variants(raw_eval, y_eval, deltas):
    out = {}
    for name, d in deltas.items():
        m = calibration_metrics(y_eval, logit_shift(raw_eval, d))
        out[name] = {'delta': float(d), 'citl': m['mean_pred'] - m['prevalence'], 'ece': m['ece'], 'brier': m['brier'],
                     'mean_pred': m['mean_pred']}
    return out


# ---------------------------------------------------------------- guarded I/O
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def load_train_arrays(data_file):
    """Reads ONLY X_train and y_train from the npz (np.load is lazy; unnamed arrays, incl. any test arrays, are never read)."""
    with np.load(data_file, allow_pickle=False) as d:
        for k in ALLOWED_DATA_KEYS:
            if k not in d.files:
                raise KeyError(f'{k} missing from {data_file}')
        return {k: d[k] for k in ALLOWED_DATA_KEYS}


def load_partition(part_file):
    with np.load(part_file, allow_pickle=False) as d:
        n = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
        return [d[f'client_{i}_indices'].copy() for i in range(n)]


def make_torch_loader(repo_root):
    """Inference-only loader. torch and src.model.MLP are imported lazily (not exercised in the sandbox tests)."""
    def loader(ckpt_path, X, expect_round, expect_seed):
        import torch
        sys.path.insert(0, str(repo_root))
        from src.model import MLP
        ck = torch.load(ckpt_path, map_location='cpu')
        if int(ck['round']) != expect_round or int(ck['seed']) != expect_seed:
            raise RuntimeError(f'{ckpt_path}: checkpoint round/seed {ck["round"]}/{ck["seed"]} != {expect_round}/{expect_seed}')
        if ck.get('mode', 'standard') != 'standard':
            raise RuntimeError(f'{ckpt_path}: mode {ck.get("mode")} != standard')
        model = MLP(input_dim=X.shape[1])
        model.load_state_dict(ck['state_dict'])
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 4096):
                out.append(torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(X[s:s + 4096], dtype=np.float32))).reshape(-1)).numpy())
        res = np.concatenate(out).astype(np.float64)
        if not np.isfinite(res).all():
            raise RuntimeError('non-finite forward-pass probabilities')
        return res
    return loader


def process_run(arm, seed, run_dir, X_train, y_train, clients, loader, data_sha, part_sha, rounds=CKPT_ROUNDS):
    mode_dir = Path(run_dir) / 'standard'
    cfg = json.loads((Path(run_dir) / 'config.json').read_text())
    checks = []

    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        if not ok:
            raise RuntimeError(f'CHECK FAILED [{arm} seed {seed}] {name} {detail}')

    chk('config test_data_loaded is False', cfg.get('test_data_loaded') is False)
    chk('data sha256 equals the run config', cfg['data_sha256'] == data_sha)
    chk('partition sha256 equals the run config', cfg['partition_sha256'] == part_sha)
    chk('seed matches', int(cfg['args']['seed']) == seed, str(cfg['args'].get('seed')))
    chk('count_drift_sigma is 0 (pi_full not perturbed)', float(cfg['args'].get('count_drift_sigma', 0.0)) == 0.0)
    sizes = np.array([len(c) for c in clients], float)
    rates = np.array([y_train[c].mean() for c in clients], float)
    chk('client sizes equal the run config', np.array_equal(sizes, np.array(cfg['client_sizes'], float)))
    chk('client positive rates equal the run config', np.allclose(rates, cfg['client_positive_rate'], atol=1e-12))
    pi_full = float((sizes * rates).sum() / sizes.sum())

    with np.load(mode_dir / 'labels_and_split.npz') as d:
        chk('labels_and_split has no test keys', not any('test' in k for k in d.files), str(sorted(d.files)))
        y_val, fit_idx, ev_idx = d['y_val'].astype(np.float64), d['fit_idx'], d['ev_idx']
    chk('FIT and EVAL halves are disjoint', len(np.intersect1d(fit_idx, ev_idx)) == 0)
    with np.load(mode_dir / 'round_probs.npz') as d:
        pe, pf, rr = d['probs_eval'], d['probs_fit'], d['rounds']
    chk('saved EVAL/FIT shapes match the split', pe.shape[1] == len(ev_idx) and pf.shape[1] == len(fit_idx))
    cols, hist = read_csv(mode_dir / 'history.csv')
    hist_by_round = {int(h['round']): h for h in hist}
    pi_fit = float(y_val[fit_idx].mean())
    pi_eval = float(y_val[ev_idx].mean())
    y_ev = y_val[ev_idx]
    rows = []
    for R in rounds:
        chk(f'round {R} in saved arrays', R in set(int(x) for x in rr))
        ridx = [int(x) for x in rr].index(R)
        h = hist_by_round[R]
        present = sorted(int(c) for c in h['available_clients'].split())
        chk(f'round {R} n_available equals present set size', int(h['n_available']) == len(present))
        idx = np.concatenate([clients[c] for c in present])
        probs_tr = loader(Path(mode_dir) / f'ckpt_r{R}.pt', X_train[idx], R, seed)
        pi_s = implicit_source_prior(probs_tr)
        pi_t, n_it, conv = em_target_prior(pf[ridx], pi_s)
        deltas = {'raw': 0.0, 'B1_full': logit(pi_full) - logit(pi_s), 'B1_fit': logit(pi_fit) - logit(pi_s),
                  'B2_em': logit(pi_t) - logit(pi_s)}
        sc = score_variants(pe[ridx], y_ev, deltas)
        ref = {}
        for fam in ('o', 'g'):
            if f'pc{fam}_mean_pred' in h:
                ref[fam] = {'citl': float(h[f'pc{fam}_mean_pred']) - pi_eval, 'ece': float(h[f'pc{fam}_ece'])}
        base = {'arm': arm, 'seed': seed, 'round': R, 'n_present': len(present),
                'present': ' '.join(map(str, present)), 'pi_full': pi_full, 'pi_FIT': pi_fit, 'pi_EVAL': pi_eval,
                'pi_s_hat_fwd_pass': pi_s, 'pi_t_em_FIT': pi_t, 'em_iters': n_it, 'em_converged': int(conv),
                'diag_present_label_rate': float((sizes[present] * rates[present]).sum() / sizes[present].sum())}
        for v, m in sc.items():
            rows.append({**base, 'variant': v, 'delta': m['delta'], 'citl': m['citl'], 'ece': m['ece'],
                         'brier': m['brier'], 'mean_pred': m['mean_pred']})
        for fam, m in ref.items():
            rows.append({**base, 'variant': f'existing_{fam}', 'delta': float('nan'), 'citl': m['citl'], 'ece': m['ece'],
                         'brier': float('nan'), 'mean_pred': float('nan')})
    return rows, checks


COLS = ['arm', 'seed', 'round', 'variant', 'n_present', 'present', 'delta', 'citl', 'ece', 'brier', 'mean_pred',
        'pi_full', 'pi_FIT', 'pi_EVAL', 'pi_s_hat_fwd_pass', 'pi_t_em_FIT', 'em_iters', 'em_converged',
        'diag_present_label_rate']


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True, metavar='NAME=RUN_ROOT',
                    help='repeatable; RUN_ROOT contains seed_<S> folders')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 52, 62, 72, 82])
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--partition-file', default=None)
    ap.add_argument('--repo-root', required=True, help='folder containing src/model.py')
    ap.add_argument('--out-dir', required=True, help='must NOT exist; created exclusively')
    ap.add_argument('--dry-check', action='store_true', help='run every check and the pass-through, write nothing')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f'refusing: {out} already exists')
    if not out.parent.is_dir():
        sys.exit(f'parent folder missing: {out.parent}')
    data_dir = Path(a.data_dir)
    data_file = data_dir / 'brfss_processed.npz'
    part_file = Path(a.partition_file) if a.partition_file else data_dir / 'brfss_client_partitions.npz'
    arrays = load_train_arrays(data_file)
    clients = load_partition(part_file)
    X_train, y_train = arrays['X_train'], arrays['y_train'].astype(np.float64)
    assert np.array_equal(np.sort(np.concatenate(clients)), np.arange(len(y_train)))
    data_sha, part_sha = sha256(data_file), sha256(part_file)
    loader = loader or make_torch_loader(a.repo_root)
    all_rows, all_checks = [], []
    for spec in a.arm:
        name, _, root = spec.partition('=')
        for s in a.seeds:
            rows, checks = process_run(name, s, Path(root) / f'seed_{s}', X_train, y_train, clients, loader, data_sha, part_sha)
            all_rows += rows
            all_checks += [(name, s) + c for c in checks]
    if a.dry_check:
        print(f'dry check passed: {len(all_checks)} checks, {len(all_rows)} rows; nothing written')
        return 0
    out.mkdir(parents=False, exist_ok=False)
    with open(out / 'baseline_b_scores.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in COLS})
    with open(out / 'baseline_b_checks.txt', 'x', encoding='utf-8') as f:
        for c in all_checks:
            f.write(f'{"PASS" if c[3] else "FAIL"}  arm={c[0]} seed={c[1]}  {c[2]} {c[4]}\n')
        f.write(f'\nscript_sha256 {sha256(__file__)}\ndata_sha256 {data_sha}\npartition_sha256 {part_sha}\n'
                f'rounds scored (only these): {list(CKPT_ROUNDS)}\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
