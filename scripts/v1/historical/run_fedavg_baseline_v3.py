"""BRFSS 2025 FedAvg baseline v3: standard vs class-weighted BCE.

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
                epochs, batch_size, lr, positive_weight, device, legacy_rng):
    model = MLP(input_dim=input_dim).to(device)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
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
            device=device, legacy_rng=args.legacy_rng) for c in available]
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
            'seconds': round(time.perf_counter() - started, 2),
        }
        new_file = not hist_path.exists()
        with hist_path.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(entry))
            if new_file:
                w.writeheader()
            w.writerow(entry)
        if ranking['pr_auc'] > best_pr:
            best_pr, best_state = ranking['pr_auc'], copy.deepcopy(model.state_dict())
            best_round, best_thr = round_id, thr
        last_thr = thr
        last_entry = entry
        print(f"[{mode}] round {round_id:02d}/{args.rounds} active={len(available)} "
              f"val PR-AUC={ranking['pr_auc']:.4f} ROC-AUC={ranking['roc_auc']:.4f} "
              f"F1={cls['f1']:.4f} thr={thr:.2f} Brier={cal['brier']:.4f} meanP={cal['mean_pred']:.3f} "
              f"t={entry['seconds']:.1f}s", flush=True)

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
    p.add_argument('--out-root', type=Path, default=HERE / 'results_fedavg_baseline_v2')
    p.add_argument('--freeze-round', type=int, default=20,
                   help='round whose validation-chosen threshold becomes the frozen threshold '
                        '(0 disables). Use the same value for healthy and outage runs.')
    p.add_argument('--frozen-threshold', type=float, default=None,
                   help='explicit frozen threshold (overrides --freeze-round)')
    p.add_argument('--no-test', action='store_true',
                   help='validation-only pilot: never evaluate on the test set')
    p.add_argument('--legacy-rng', action='store_true',
                   help='use v1 seeding (global dropout RNG) to reproduce old runs')
    args = p.parse_args()
    if min(args.rounds, args.local_epochs, args.batch_size) < 1:
        p.error('rounds, local-epochs and batch-size must be positive')
    part_file = args.partition_file or (args.data_dir / 'brfss_client_partitions.npz')
    data_file = args.data_dir / 'brfss_processed.npz'

    with np.load(data_file, allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in
                  ['X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test']}
    for k in ['X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test']:
        arrays[k] = arrays[k].astype(np.float32)
    with np.load(part_file, allow_pickle=False) as d:
        n_clients = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
        clients = [d[f'client_{i}_indices'].copy() for i in range(n_clients)]
    combined = np.concatenate(clients)
    assert len(combined) == len(arrays['y_train'])
    assert np.array_equal(np.sort(combined), np.arange(len(combined)))
    assert all(len(i) > 0 for i in clients)
    assert arrays['X_train'].shape[1] == arrays['X_val'].shape[1] == arrays['X_test'].shape[1]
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
    (seed_dir / 'config.json').write_text(json.dumps(config, indent=2))
    print('BRFSS FedAvg v3 | train', len(arrays['y_train']), '| val', len(arrays['y_val']),
          '| test', len(arrays['y_test']), '| features', arrays['X_train'].shape[1],
          '| clients', n_clients, '| seed', args.seed, flush=True)
    modes = ['standard', 'weighted'] if args.mode == 'both' else [args.mode]
    results = [run_mode(m, args, arrays, client_tensors, schedule, device, out_root)
               for m in modes]
    (seed_dir / 'experiment_summary.json').write_text(json.dumps(results, indent=2))
    print('\nEXPERIMENT COMPLETED. Results:', seed_dir, flush=True)


if __name__ == '__main__':
    main()
