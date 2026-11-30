"""BRFSS 2025 FedAvg control v8 (matched no-outage control; validation-only).

v8 is a COPY of run_fedavg_baseline_v7.py. Training, aggregation, RNG seeding, checkpoint selection, the
held-out FIT/EVAL split, every correction family and the history.csv schema are UNCHANGED. The only differences:
  (a) --save-round-arrays (additive logging): per-round FIT/EVAL validation probabilities, labels and split
      indices, per-client training-data prediction statistics for ALL clients, a per-round raw reliability table,
      and model state_dicts at rounds 20, 40, 41, 45, 50, 60. These extra forward passes use eval mode with no
      randomness and do not touch any RNG or model state.
  (b) The TEST split is never loaded: only X_train/y_train/X_val/y_val are read from the npz; --no-test is
      required. (v7 loaded the test arrays into memory but did not use them under --no-test.)
  (c) config.json gains provenance keys (script name, torch thread count, test_data_loaded=False).
  (d) The availability schedule is whatever --schedule-file gives (v7 behaviour); omit it for the control.
  Stage 0 gate: run v8 WITH the v7 outage schedule and require history.csv to equal the stored v7 history.

Original v7 docstring follows.

BRFSS 2025 FedAvg baseline v7: standard vs class-weighted BCE.

v7 adds family 'g' (pcg_* columns): federated mean-matching on the present clients + the known prior shift
to the full-federation prevalence. Otherwise identical to v6. v6 adds (on top of v5; defaults reproduce v5):
  * --heldout-eval (needs --log-corrections): the validation set is split once into a FIT half and an EVAL
    half (stratified, fixed split seed 20251014, identical for every run). The validation-shift delta and every
    family's frozen threshold are fitted on the FIT half; ALL logged correction metrics are computed on the
    EVAL half. This removes the in-sample optimism of v5 for the validation-fitted baseline.
  * family 'r' (pcr_*): the uncorrected model scored on the same EVAL half (so raw vs corrected is like-for-like).
  * family 'f' (pcf_*): federated mean-matching. delta makes the mean prediction on the PRESENT clients' training
    data equal their pooled positive rate (clients would send two scalars per round). It matches the present
    population, so it cannot move the model toward the full-federation prior.
  * --count-drift-sigma S: the label counts used by the counts-only families (o, j) are perturbed,
    p_k' = p_k * exp(S * N(0,1)) per client (fixed per seed), to test sensitivity to stale/drifted counts.

v5 adds (on top of v4; defaults reproduce v4/v3 exactly):
  * --log-corrections: logs THREE intercept (logit-offset) corrections of the validation probabilities
    every round, in extra columns (training, checkpoint choice and test evaluation are unaffected):
      pco_*  oracle : delta = logit(pi_full) - logit(pi_avail)   (registration counts; prior change only)
      pcj_*  jensen : delta = -scale * G_A,  G_A = sum_{k in A} w_k logit(p_k) - logit(pi_full)
                      (counts only: also removes the intercept-averaging (Jensen) gap; --jensen-scale)
      pcv_*  valshift: delta chosen so the mean corrected probability equals the validation prevalence
                      (a labelled-validation Platt-shift baseline)
    Each family has its own frozen threshold, chosen at --freeze-round on ITS corrected probabilities.

v4 adds (on top of v3; defaults reproduce v3 exactly):
  * --optimizer {adam,sgd} and --momentum: tests whether FedAvg under-prediction is an Adam artefact.
  * --prior-correct oracle: DIAGNOSTIC. Each round, shifts the validation logits by
    delta = logit(pi_full) - logit(pi_avail), where pi_avail is the pooled positive rate of the
    clients present this round and pi_full that of all clients (registration counts). Logged in
    extra pc_* columns of history.csv; training, checkpoint choice and test evaluation are NOT
    affected. When every client is present delta = 0, so healthy runs are unchanged.

v3 adds (on top of v2): per-round VALIDATION Brier score, ECE, mean predicted probability, and
metrics at a FROZEN threshold (chosen on validation at --freeze-round, default 20 = last healthy
round of the 21-40 outage design, or given explicitly with --frozen-threshold). Test data are
still touched only after training; final test evaluation also reports frozen-threshold and
calibration metrics for the best and final checkpoints.

Changes v1 -> v2 (training logic unchanged):
  1. Output goes to <out-root>/seed_<seed>/<mode>/ (never overwrites other seeds).
  2. --partition-file selects a seed-specific client partition.
  3. Dropout/shuffle RNG seeded per (seed, round, client). --legacy-rng restores v1 behaviour.
  4. Saves best AND final checkpoints, with test metrics for both.
  5. Saves validation/test probabilities (.npz) for bootstrap/calibration later.
  6. Writes config.json (args, versions, git hash, file checksums); history.csv appended per round.
  7. Optional --schedule-file: JSON {"<round>": [available client ids]}; default = all clients.
     Same file must be used for every method within a seed.
  8. Vectorised threshold search (identical result to the sklearn loop; verified in smoke test).

Validation chooses checkpoint (highest PR-AUC) and threshold (highest F1).
Test data are accessed only after training is finished.
"""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path('.')
sys.path.insert(0, str(ROOT))
from src.model import MLP  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'results_validation'
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def metrics_at_threshold(y, probs, threshold):
    pred = (probs >= threshold).astype(np.int64)
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'predicted_positives': int(pred.sum()),
    }


def rank_metrics(y, probs):
    return {'roc_auc': float(roc_auc_score(y, probs)),
            'pr_auc': float(average_precision_score(y, probs))}


def choose_threshold(y, probs):
    """Max F1 over the prespecified grid; ties -> smallest threshold.
    Vectorised equivalent of f1_score(y, probs >= t) for each t."""
    y = np.asarray(y).astype(bool)
    all_sorted = np.sort(probs)
    pos_sorted = np.sort(probs[y])
    n, n_pos = len(probs), len(pos_sorted)
    tp = n_pos - np.searchsorted(pos_sorted, THRESHOLD_GRID, side='left')
    pred_pos = n - np.searchsorted(all_sorted, THRESHOLD_GRID, side='left')
    fp = pred_pos - tp
    fn = n_pos - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    best = int(np.argmax(f1))
    return float(THRESHOLD_GRID[best]), float(f1[best])


def calibration_metrics(y, probs, bins=10):
    """Brier score, ECE (equal-mass bins), mean predicted probability vs prevalence."""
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


def logit_shift(probs, delta):
    p = np.clip(probs.astype(np.float64), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p)) + delta
    return 1.0 / (1.0 + np.exp(-z))


def logit_of(x):
    return float(np.log(x / (1 - x)))


def val_shift_delta(probs, target_mean):
    """Bisection for delta with mean(sigmoid(logit(p) + delta)) == target_mean."""
    p = np.clip(probs.astype(np.float64), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (1.0 / (1.0 + np.exp(-(z + mid)))).mean() < target_mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def predict_probs(model, X, device):
    model.eval()
    chunks = []
    for start in range(0, len(X), 4096):
        xb = torch.from_numpy(X[start:start + 4096]).to(device)
        chunks.append(torch.sigmoid(model(xb).reshape(-1)).cpu().numpy())
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise RuntimeError('Non-finite predicted probabilities')
    return result


def mix_seed(seed, round_id, client_id):
    return (seed * 1_000_003 + round_id * 101 + client_id) % (2 ** 63 - 1)


def local_train(global_state, Xc, yc, *, seed, round_id, client_id, input_dim,
                epochs, batch_size, lr, positive_weight, device, legacy_rng,
                optimizer_name='adam', momentum=0.0):
    model = MLP(input_dim=input_dim).to(device)
    model.load_state_dict(global_state)
    model.train()
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], device=device))
    if legacy_rng:
        shuffle_seed = seed + round_id * 100 + client_id
    else:
        shuffle_seed = mix_seed(seed, round_id, client_id)
        torch.manual_seed(shuffle_seed)  # per-client dropout stream
    gen = torch.Generator().manual_seed(shuffle_seed)
    n = len(Xc)
    loss_total, batch_count = 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = Xc[idx].to(device), yc[idx].to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss: round={round_id}, client={client_id}')
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item())
            batch_count += 1
    return copy.deepcopy(model.state_dict()), n, loss_total / batch_count


def aggregate(updates):
    total = sum(n for _, n, _ in updates)
    return {key: sum(state[key] * (n / total) for state, n, _ in updates)
            for key in updates[0][0]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def evaluate_checkpoint(model, state, threshold, arrays, device, frozen_thr=None):
    model.load_state_dict(state)
    val_p = predict_probs(model, arrays['X_val'], device)
    test_p = predict_probs(model, arrays['X_test'], device)
    out = {
        'threshold': threshold,
        'validation': {**rank_metrics(arrays['y_val'], val_p),
                       **metrics_at_threshold(arrays['y_val'], val_p, threshold)},
        'test': {**rank_metrics(arrays['y_test'], test_p),
                 **metrics_at_threshold(arrays['y_test'], test_p, threshold)},
        'test_calibration': calibration_metrics(arrays['y_test'], test_p),
        'validation_calibration': calibration_metrics(arrays['y_val'], val_p),
    }
    if frozen_thr is not None:
        out['frozen_threshold'] = frozen_thr
        out['test_at_frozen_threshold'] = metrics_at_threshold(arrays['y_test'], test_p, frozen_thr)
        out['validation_at_frozen_threshold'] = metrics_at_threshold(arrays['y_val'], val_p, frozen_thr)
    return out, val_p, test_p


V8_CKPT_ROUNDS = (20, 40, 41, 45, 50, 60)


def reliability_rows(y, probs, bins=10):
    """Equal-mass reliability table, same binning rule as calibration_metrics."""
    y = np.asarray(y).astype(np.float64)
    edges = np.quantile(probs, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, probs, side='right') - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append((b, int(m.sum()), float(probs[m].mean()) if m.any() else float('nan'),
                     float(y[m].mean()) if m.any() else float('nan')))
    return rows


def append_rows(path, fieldnames, rows):
    new_file = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def run_mode(mode, args, arrays, client_tensors, schedule, device, out_root):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    y_train = arrays['y_train']
    input_dim = arrays['X_train'].shape[1]
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    pos_weight = (neg / pos) if mode == 'weighted' else 1.0

    model = MLP(input_dim=input_dim).to(device)
    best_pr, best_state, best_round, best_thr = -1.0, None, None, None
    mode_dir = out_root / f'seed_{args.seed}' / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    hist_path = mode_dir / 'history.csv'
    if hist_path.exists():
        hist_path.unlink()
    n_clients = len(client_tensors)
    c_n = np.array([len(c[0]) for c in client_tensors], dtype=np.float64)
    c_pos = np.array([float(c[1].sum()) for c in client_tensors])
    pi_full = c_pos.sum() / c_n.sum()
    p_true = np.clip(c_pos / c_n, 1e-6, 1 - 1e-6)
    if args.count_drift_sigma > 0:
        drift = np.random.default_rng(args.seed + 7919).standard_normal(len(p_true))
        p_k = np.clip(p_true * np.exp(args.count_drift_sigma * drift), 1e-6, 1 - 1e-6)
    else:
        p_k = p_true
    pi_cnt = float((c_n * p_k).sum() / c_n.sum())  # prevalence implied by the (possibly perturbed) counts
    lg_pk = np.log(p_k / (1 - p_k))
    yv = np.asarray(arrays['y_val']).reshape(-1)
    prev_val = float(yv.mean())
    heldout = bool(args.heldout_eval)
    fit_idx = ev_idx = None
    if heldout:
        rs = np.random.default_rng(20251014)
        yb = yv.astype(int)
        fi, ei = [], []
        for cls in (0, 1):
            ix = np.flatnonzero(yb == cls)
            rs.shuffle(ix)
            h = len(ix) // 2
            fi.append(ix[:h]); ei.append(ix[h:])
        fit_idx, ev_idx = np.sort(np.concatenate(fi)), np.sort(np.concatenate(ei))
    fam_thr = {f: args.frozen_threshold for f in ('r', 'o', 'j', 'v', 'f', 'g')}
    save_arrays = bool(args.save_round_arrays)
    if save_arrays:
        ev_sel = ev_idx if heldout else np.arange(len(yv))
        fit_sel = fit_idx if heldout else np.arange(len(yv))
        np.savez_compressed(mode_dir / 'labels_and_split.npz', y_val=yv.astype(np.float32),
                            fit_idx=fit_sel, ev_idx=ev_sel, heldout=np.array(heldout))
        for name in ('round_calibration.csv', 'client_round_stats.csv'):
            if (mode_dir / name).exists():
                (mode_dir / name).unlink()
        round_probs_eval, round_probs_fit = [], []
    last_thr = None
    last_entry = None
    frozen_thr = args.frozen_threshold
    nan = float('nan')

    for round_id in range(1, args.rounds + 1):
        started = time.perf_counter()
        available = schedule.get(round_id, list(range(n_clients)))
        global_state = copy.deepcopy(model.state_dict())
        updates = [local_train(
            global_state, *client_tensors[c], seed=args.seed, round_id=round_id,
            client_id=c, input_dim=input_dim, epochs=args.local_epochs,
            batch_size=args.batch_size, lr=args.lr, positive_weight=pos_weight,
            device=device, legacy_rng=args.legacy_rng,
            optimizer_name=args.optimizer, momentum=args.momentum) for c in available]
        model.load_state_dict(aggregate(updates))
        probs = predict_probs(model, arrays['X_val'], device)
        ranking = rank_metrics(arrays['y_val'], probs)
        thr, _ = choose_threshold(arrays['y_val'], probs)
        cls = metrics_at_threshold(arrays['y_val'], probs, thr)
        if frozen_thr is None and args.freeze_round and round_id == args.freeze_round:
            frozen_thr = thr  # pre-outage operating point, then held fixed
        cal = calibration_metrics(arrays['y_val'], probs)
        fz = (metrics_at_threshold(arrays['y_val'], probs, frozen_thr)
              if frozen_thr is not None else None)
        pc = {'pc_delta': nan, 'pc_brier': nan, 'pc_ece': nan, 'pc_mean_pred': nan,
              'pc_frozen_val_recall': nan, 'pc_frozen_val_f1': nan}
        if args.prior_correct == 'oracle':
            av = np.array(available)
            pi_av = c_pos[av].sum() / c_n[av].sum()
            delta = logit_of(pi_full) - logit_of(pi_av)
            pprobs = logit_shift(probs, delta)
            pcal = calibration_metrics(arrays['y_val'], pprobs)
            pfz = (metrics_at_threshold(arrays['y_val'], pprobs, frozen_thr)
                   if frozen_thr is not None else None)
            pc = {'pc_delta': delta, 'pc_brier': pcal['brier'], 'pc_ece': pcal['ece'],
                  'pc_mean_pred': pcal['mean_pred'],
                  'pc_frozen_val_recall': pfz['recall'] if pfz else nan,
                  'pc_frozen_val_f1': pfz['f1'] if pfz else nan}
        if args.log_corrections:
            av = np.array(available)
            w_av = c_n[av] / c_n[av].sum()
            g_a = float((w_av * lg_pk[av]).sum() - logit_of(pi_cnt))
            pi_av_cnt = float((c_n[av] * p_k[av]).sum() / c_n[av].sum())
            tr_probs = np.concatenate([predict_probs(model, client_tensors[c][0].numpy(), device)
                                       for c in available])
            tr_prev = float(c_pos[av].sum() / c_n[av].sum())
            if heldout:
                d_v = val_shift_delta(probs[fit_idx], float(yv[fit_idx].mean()))
            else:
                d_v = val_shift_delta(probs, prev_val)
            deltas = {
                'r': 0.0,
                'o': logit_of(pi_cnt) - logit_of(pi_av_cnt),
                'j': -args.jensen_scale * g_a,
                'v': d_v,
                'f': val_shift_delta(tr_probs, tr_prev),
            }
            # family g: federated mean-matching on the PRESENT clients, then the known prior shift to the
            # full-federation prevalence (counts of all clients, incl. absent ones). Fair federated baseline for j.
            deltas['g'] = deltas['f'] + (logit_of(pi_cnt) - logit_of(pi_av_cnt))
            for f, dlt in deltas.items():
                pp = logit_shift(probs, dlt)
                if heldout:
                    fit_p, fit_y, ev_p, ev_y = pp[fit_idx], yv[fit_idx], pp[ev_idx], yv[ev_idx]
                else:
                    fit_p, fit_y, ev_p, ev_y = pp, yv, pp, yv
                if fam_thr[f] is None and args.freeze_round and round_id == args.freeze_round:
                    fam_thr[f], _ = choose_threshold(fit_y, fit_p)
                pcl = calibration_metrics(ev_y, ev_p)
                pf = (metrics_at_threshold(ev_y, ev_p, fam_thr[f])
                      if fam_thr[f] is not None else None)
                pc.update({f'pc{f}_delta': dlt, f'pc{f}_brier': pcl['brier'],
                           f'pc{f}_ece': pcl['ece'], f'pc{f}_mean_pred': pcl['mean_pred'],
                           f'pc{f}_frozen_threshold': fam_thr[f] if fam_thr[f] is not None else nan,
                           f'pc{f}_frozen_val_recall': pf['recall'] if pf else nan,
                           f'pc{f}_frozen_val_f1': pf['f1'] if pf else nan})
        entry = {
            'round': round_id, 'n_available': len(available),
            'available_clients': ' '.join(map(str, available)),
            'mean_client_loss': float(np.mean([u[2] for u in updates])),
            'validation_threshold': thr,
            'validation_pr_auc': ranking['pr_auc'],
            'validation_roc_auc': ranking['roc_auc'],
            'validation_f1': cls['f1'], 'validation_recall': cls['recall'],
            'validation_balanced_accuracy': cls['balanced_accuracy'],
            'validation_brier': cal['brier'], 'validation_ece': cal['ece'],
            'validation_mean_pred': cal['mean_pred'],
            'frozen_threshold': frozen_thr if frozen_thr is not None else nan,
            'frozen_val_precision': fz['precision'] if fz else nan,
            'frozen_val_recall': fz['recall'] if fz else nan,
            'frozen_val_f1': fz['f1'] if fz else nan,
            'frozen_val_pred_pos_rate': (fz['predicted_positives'] / len(probs)) if fz else nan,
            **pc,
            'seconds': round(time.perf_counter() - started, 2),
        }
        new_file = not hist_path.exists()
        with hist_path.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(entry))
            if new_file:
                w.writeheader()
            w.writerow(entry)
        if save_arrays:  # v8 additive logging; reads the model, never changes it
            round_probs_eval.append(probs[ev_sel].astype(np.float32))
            round_probs_fit.append(probs[fit_sel].astype(np.float32))
            ev_raw = logit_shift(probs, 0.0)[ev_sel]  # same path as the pcr_* family
            ev_y_sel = yv[ev_sel].astype(np.float64)
            ev_cal = calibration_metrics(ev_y_sel, ev_raw)
            ev_ll = float(-np.mean(ev_y_sel * np.log(np.clip(ev_raw, 1e-7, 1))
                                   + (1 - ev_y_sel) * np.log(np.clip(1 - ev_raw, 1e-7, 1))))
            rel = reliability_rows(ev_y_sel, ev_raw)
            append_rows(mode_dir / 'round_calibration.csv',
                        ['round', 'bin', 'count', 'mean_pred', 'obs_rate', 'eval_ece', 'eval_brier',
                         'eval_mean_pred', 'eval_prevalence', 'eval_citl', 'eval_logloss'],
                        [{'round': round_id, 'bin': b, 'count': cnt, 'mean_pred': mp, 'obs_rate': orr,
                          'eval_ece': ev_cal['ece'], 'eval_brier': ev_cal['brier'],
                          'eval_mean_pred': ev_cal['mean_pred'], 'eval_prevalence': ev_cal['prevalence'],
                          'eval_citl': ev_cal['mean_pred'] - ev_cal['prevalence'], 'eval_logloss': ev_ll}
                         for b, cnt, mp, orr in rel])
            crow = []
            for c in range(n_clients):
                cp = predict_probs(model, client_tensors[c][0].numpy(), device).astype(np.float64)
                cpc = np.clip(cp, 1e-7, 1 - 1e-7)
                crow.append({'round': round_id, 'client': c, 'available': int(c in available),
                             'n': int(c_n[c]), 'prevalence': float(c_pos[c] / c_n[c]),
                             'mean_prob': float(cp.mean()),
                             'mean_logit': float(np.log(cpc / (1 - cpc)).mean()),
                             'mean_prob_minus_prev': float(cp.mean() - c_pos[c] / c_n[c])})
            append_rows(mode_dir / 'client_round_stats.csv',
                        ['round', 'client', 'available', 'n', 'prevalence', 'mean_prob', 'mean_logit',
                         'mean_prob_minus_prev'], crow)
            if round_id in V8_CKPT_ROUNDS:
                torch.save({'state_dict': copy.deepcopy(model.state_dict()), 'round': round_id,
                            'seed': args.seed, 'mode': mode}, mode_dir / f'ckpt_r{round_id}.pt')
        if ranking['pr_auc'] > best_pr:
            best_pr, best_state = ranking['pr_auc'], copy.deepcopy(model.state_dict())
            best_round, best_thr = round_id, thr
        last_thr = thr
        last_entry = entry
        print(f"[{mode}] round {round_id:02d}/{args.rounds} active={len(available)} "
              f"val PR-AUC={ranking['pr_auc']:.4f} ROC-AUC={ranking['roc_auc']:.4f} "
              f"F1={cls['f1']:.4f} thr={thr:.2f} Brier={cal['brier']:.4f} meanP={cal['mean_pred']:.3f} "
              f"t={entry['seconds']:.1f}s"
              + (f" | pc meanP={pc['pc_mean_pred']:.3f} pcBrier={pc['pc_brier']:.4f}"
                 if args.prior_correct == 'oracle' else '')
              + (f" | corr meanP o/j/v={pc['pco_mean_pred']:.3f}/{pc['pcj_mean_pred']:.3f}/"
                 f"{pc['pcv_mean_pred']:.3f}" if args.log_corrections else ''), flush=True)

    if save_arrays:
        np.savez_compressed(mode_dir / 'round_probs.npz', probs_eval=np.stack(round_probs_eval),
                            probs_fit=np.stack(round_probs_fit), rounds=np.arange(1, args.rounds + 1))
    if args.no_test:  # pilot mode: validation-only, the test set is never read
        result = {'mode': mode, 'seed': args.seed, 'rounds': args.rounds,
                  'local_epochs': args.local_epochs, 'learning_rate': args.lr,
                  'best_round': best_round, 'best_val_pr_auc': best_pr,
                  'final_val_pr_auc': last_entry['validation_pr_auc'],
                  'final_val_brier': last_entry['validation_brier'],
                  'note': 'pilot run: test set not evaluated'}
        (mode_dir / 'summary.json').write_text(json.dumps(result, indent=2))
        print(f"[{mode}] PILOT DONE (test not evaluated): best round {best_round}, "
              f"best val PR-AUC {best_pr:.4f}, final val PR-AUC {result['final_val_pr_auc']:.4f}", flush=True)
        return result

    final_state = copy.deepcopy(model.state_dict())
    # ---- training finished: test data first used below ----
    best_eval, bv, bt = evaluate_checkpoint(model, best_state, best_thr, arrays, device, frozen_thr)
    final_eval, fv, ft = evaluate_checkpoint(model, final_state, last_thr, arrays, device, frozen_thr)
    torch.save({'state_dict': best_state, 'input_dim': input_dim, 'round': best_round,
                'threshold': best_thr, 'mode': mode, 'seed': args.seed},
               mode_dir / 'best_model.pt')
    torch.save({'state_dict': final_state, 'input_dim': input_dim, 'round': args.rounds,
                'threshold': last_thr, 'mode': mode, 'seed': args.seed},
               mode_dir / 'final_model.pt')
    np.savez_compressed(mode_dir / 'probabilities.npz',
                        best_val=bv, best_test=bt, final_val=fv, final_test=ft,
                        y_val=arrays['y_val'], y_test=arrays['y_test'])
    result = {
        'mode': mode, 'seed': args.seed, 'rounds': args.rounds,
        'local_epochs': args.local_epochs, 'batch_size': args.batch_size,
        'learning_rate': args.lr, 'clients': n_clients,
        'positive_weight': float(pos_weight), 'selection_metric': 'validation_pr_auc',
        'best_round': best_round, 'best_checkpoint': best_eval,
        'final_round': args.rounds, 'final_checkpoint': final_eval,
        'frozen_threshold': frozen_thr, 'freeze_round': args.freeze_round,
        'frozen_threshold_given': args.frozen_threshold,
    }
    with (mode_dir / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(f"[{mode}] BEST round={best_round} thr={best_thr:.2f} "
          f"test PR-AUC={best_eval['test']['pr_auc']:.4f} F1={best_eval['test']['f1']:.4f} | "
          f"FINAL test PR-AUC={final_eval['test']['pr_auc']:.4f}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rounds', type=int, default=60)
    p.add_argument('--local-epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mode', choices=['both', 'standard', 'weighted'], default='both')
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--partition-file', type=Path, default=None,
                   help='default: <data-dir>/brfss_client_partitions.npz (seed-42 partition)')
    p.add_argument('--schedule-file', type=Path, default=None)
    p.add_argument('--out-root', type=Path, default=HERE / 'results_fedavg_control_v8')
    p.add_argument('--freeze-round', type=int, default=20,
                   help='round whose validation-chosen threshold becomes the frozen threshold '
                        '(0 disables). Use the same value for healthy and outage runs.')
    p.add_argument('--frozen-threshold', type=float, default=None,
                   help='explicit frozen threshold (overrides --freeze-round)')
    p.add_argument('--optimizer', choices=['adam', 'sgd'], default='adam')
    p.add_argument('--momentum', type=float, default=0.0, help='SGD momentum (sgd only)')
    p.add_argument('--log-corrections', action='store_true',
                   help='log oracle/jensen/valshift intercept corrections (pco_/pcj_/pcv_ columns)')
    p.add_argument('--heldout-eval', action='store_true',
                   help='fit corrections/thresholds on a validation FIT half, score on the EVAL half')
    p.add_argument('--count-drift-sigma', type=float, default=0.0,
                   help='log-normal drift applied to client prevalences used by the counts-only families')
    p.add_argument('--jensen-scale', type=float, default=1.0,
                   help='multiplier on the counts-based Jensen gap (observed/predicted slope was ~0.9)')
    p.add_argument('--prior-correct', choices=['none', 'oracle'], default='none',
                   help='diagnostic logit-offset correction logged in pc_* columns (see header)')
    p.add_argument('--save-round-arrays', action='store_true',
                   help='v8: save per-round probabilities, client stats, reliability tables, checkpoints')
    p.add_argument('--no-test', action='store_true',
                   help='validation-only pilot: never evaluate on the test set')
    p.add_argument('--legacy-rng', action='store_true',
                   help='use v1 seeding (global dropout RNG) to reproduce old runs')
    args = p.parse_args()
    if not args.no_test:
        p.error('v8 is validation-only: --no-test is required (the test split is never loaded)')
    if args.save_round_arrays and not args.heldout_eval:
        p.error('--save-round-arrays requires --heldout-eval (FIT/EVAL halves)')
    if args.heldout_eval and not args.log_corrections:
        p.error('--heldout-eval requires --log-corrections')
    if min(args.rounds, args.local_epochs, args.batch_size) < 1:
        p.error('rounds, local-epochs and batch-size must be positive')
    part_file = args.partition_file or (args.data_dir / 'brfss_client_partitions.npz')
    data_file = args.data_dir / 'brfss_processed.npz'

    with np.load(data_file, allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in
                  ['X_train', 'y_train', 'X_val', 'y_val']}
    for k in ['X_train', 'X_val', 'y_train', 'y_val']:
        arrays[k] = arrays[k].astype(np.float32)
    with np.load(part_file, allow_pickle=False) as d:
        n_clients = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
        clients = [d[f'client_{i}_indices'].copy() for i in range(n_clients)]
    combined = np.concatenate(clients)
    assert len(combined) == len(arrays['y_train'])
    assert np.array_equal(np.sort(combined), np.arange(len(combined)))
    assert all(len(i) > 0 for i in clients)
    assert arrays['X_train'].shape[1] == arrays['X_val'].shape[1]
    assert set(np.unique(arrays['y_train'])) <= {0.0, 1.0}

    schedule = {}
    if args.schedule_file:
        raw = json.loads(args.schedule_file.read_text())
        schedule = {int(r): sorted(int(c) for c in ids) for r, ids in raw.items()}
        for r, ids in schedule.items():
            assert ids and all(0 <= c < n_clients for c in ids), f'bad schedule round {r}'

    client_tensors = [(torch.from_numpy(arrays['X_train'][i]),
                       torch.from_numpy(arrays['y_train'][i]).reshape(-1, 1)) for i in clients]
    device = torch.device('cpu')
    out_root = args.out_root
    seed_dir = out_root / f'seed_{args.seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    config = {
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'git_commit': git_hash(), 'python': platform.python_version(),
        'torch': torch.__version__, 'numpy': np.__version__,
        'data_sha256': sha256(data_file), 'partition_file': str(part_file),
        'partition_sha256': sha256(part_file),
        'schedule_sha256': sha256(args.schedule_file) if args.schedule_file else None,
        'client_sizes': [int(len(i)) for i in clients],
        'client_positive_rate': [float(arrays['y_train'][i].mean()) for i in clients],
    }
    config.update({'script': 'run_fedavg_control_v8.py', 'torch_threads': torch.get_num_threads(),
                   'test_data_loaded': False})
    (seed_dir / 'config.json').write_text(json.dumps(config, indent=2))
    print('BRFSS FedAvg control v8 | train', len(arrays['y_train']), '| val', len(arrays['y_val']),
          '| test withheld', '| features', arrays['X_train'].shape[1],
          '| clients', n_clients, '| seed', args.seed, flush=True)
    modes = ['standard', 'weighted'] if args.mode == 'both' else [args.mode]
    results = [run_mode(m, args, arrays, client_tensors, schedule, device, out_root)
               for m in modes]
    (seed_dir / 'experiment_summary.json').write_text(json.dumps(results, indent=2))
    print('\nEXPERIMENT COMPLETED. Results:', seed_dir, flush=True)


if __name__ == '__main__':
    main()
