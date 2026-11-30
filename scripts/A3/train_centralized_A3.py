"""Addendum A3 - centralized (pooled) baseline. Arms C1 (continuous Adam) and C2 (Adam re-initialised every 3 epochs).

Implements cbm_v10/addendum_A3_centralized_baseline.md, Section 3-4:
  * Same MLP (src/model.py), unweighted BCE-with-logits, Adam lr 0.001, batch 128, full 239,777-row training split.
  * 180 epochs; centralized "round" r = end of epoch 3r (r = 1..60). At each r: EVAL predictions saved, mean-prediction
    offset C(r) = mean p - mean y on EVAL and AUROC on EVAL.
  * Data, preprocessing and FIT/EVAL split identical to protocol v1 (run_fedavg_control_v8.py):
      - results_validation/brfss_processed.npz, only X_train/y_train/X_val/y_val are read (the test split is never loaded)
      - EVAL indices taken from a protocol-v1 labels_and_split.npz and re-derived (stratified halves, rng 20251014)
      - probabilities clipped as in protocol v1: p -> sigmoid(logit(clip(p, 1e-7, 1-1e-7))) (logit_shift(p, 0)),
        offset = mean(clipped p on EVAL) - mean(y on EVAL)   [= round_calibration.csv eval_citl]
      - AUROC = sklearn roc_auc_score(y_EVAL, float32 EVAL probabilities) [as gr12 extract_absolute_citl_auroc.py]
  * Seeding: random/numpy/torch seeded with the run seed before the MLP is built (as run_mode in v8), so the initial
    weights equal those of the federated runs for that seed. Shuffling uses torch.Generator().manual_seed(seed); dropout
    uses the global torch RNG. C1 and C2 share every random stream; they differ only in the optimiser reset.
Writes only into <out-root>/<arm>/seed_<seed>/, which must not exist.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent                 # .../brfss_2025/results_centralized_A3
BRFSS = HERE.parent                                     # .../brfss_2025
SCAFFOLD = BRFSS.parents[1]                             # .../scaffold_Quorumfedavg_fl_healthcare
sys.path.insert(0, str(SCAFFOLD))
from src.model import MLP  # noqa: E402

DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
SPLIT_FILE = BRFSS / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz'
MODEL_FILE = SCAFFOLD / 'src' / 'model.py'
EPS = 1e-7


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def logit_shift(probs, delta):  # verbatim from run_fedavg_control_v8.py
    p = np.clip(probs.astype(np.float64), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p)) + delta
    return 1.0 / (1.0 + np.exp(-z))


@torch.no_grad()
def predict_probs(model, X, device):  # verbatim from run_fedavg_control_v8.py
    model.eval()
    chunks = []
    for start in range(0, len(X), 4096):
        xb = torch.from_numpy(X[start:start + 4096]).to(device)
        chunks.append(torch.sigmoid(model(xb).reshape(-1)).cpu().numpy())
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise RuntimeError('Non-finite predicted probabilities')
    return result


def v1_split(yv):  # re-derivation of the protocol-v1 FIT/EVAL halves (run_mode, --heldout-eval)
    rs = np.random.default_rng(20251014)
    yb = yv.astype(int)
    fi, ei = [], []
    for cls in (0, 1):
        ix = np.flatnonzero(yb == cls)
        rs.shuffle(ix)
        h = len(ix) // 2
        fi.append(ix[:h]); ei.append(ix[h:])
    return np.sort(np.concatenate(fi)), np.sort(np.concatenate(ei))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['C1', 'C2'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=180)
    ap.add_argument('--epochs-per-round', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out-root', type=Path, default=HERE / 'runs')
    a = ap.parse_args()
    if a.epochs % a.epochs_per_round:
        ap.error('epochs must be a multiple of epochs-per-round')
    run_dir = a.out_root / a.arm / f'seed_{a.seed}'
    if run_dir.exists():
        print(f'REFUSED: run dir exists: {run_dir}')
        return 2
    torch.set_num_threads(a.threads)
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    # ---- data: train + validation only (test split never read) ----
    with np.load(DATA_FILE, allow_pickle=False) as d:
        X_train = d['X_train'].astype(np.float32)
        y_train = d['y_train'].astype(np.float32)
        X_val = d['X_val'].astype(np.float32)
        y_val = d['y_val'].astype(np.float32)
    with np.load(SPLIT_FILE, allow_pickle=False) as z:
        s_yval, s_fit, s_ev = z['y_val'].copy(), z['fit_idx'].copy(), z['ev_idx'].copy()
    yv = np.asarray(y_val).reshape(-1)
    fit_re, ev_re = v1_split(yv)
    assert np.array_equal(s_yval, yv.astype(np.float32)), 'y_val differs from protocol-v1 labels_and_split.npz'
    assert np.array_equal(s_ev, ev_re) and np.array_equal(s_fit, fit_re), 'FIT/EVAL split does not reproduce'
    assert len(y_train) == 239777 and X_train.shape[1] == 38, (len(y_train), X_train.shape)
    ev_idx = s_ev
    y_ev = yv[ev_idx].astype(np.float64)

    # ---- model / RNG (as run_mode in v8) ----
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device('cpu')
    model = MLP(input_dim=X_train.shape[1]).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()  # unweighted
    gen = torch.Generator().manual_seed(a.seed)
    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train).reshape(-1, 1)
    n = len(Xt)
    optimizer = None
    n_resets = 0
    rows, probs_eval = [], []
    epoch_loss = []
    for epoch in range(1, a.epochs + 1):
        if optimizer is None or (a.arm == 'C2' and (epoch - 1) % a.epochs_per_round == 0):
            optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
            n_resets += 1
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, nb = 0.0, 0
        for start in range(0, n, a.batch_size):
            idx = perm[start:start + a.batch_size]
            optimizer.zero_grad()
            loss = criterion(model(Xt[idx]), yt[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            loss.backward()
            optimizer.step()
            tot += float(loss.item()); nb += 1
        epoch_loss.append(tot / nb)
        if epoch % a.epochs_per_round == 0:
            r = epoch // a.epochs_per_round
            probs = predict_probs(model, X_val, device)
            pe = probs[ev_idx].astype(np.float32)
            p_clip = logit_shift(probs, 0.0)[ev_idx]
            row = {'round': r, 'epoch': epoch,
                   'offset': float(p_clip.mean() - y_ev.mean()),          # protocol-v1 clipped path (primary)
                   'offset_unclipped': float(np.mean(pe.astype(np.float64)) - y_ev.mean()),
                   'auroc': float(roc_auc_score(y_ev, pe)),
                   'mean_pred': float(p_clip.mean()), 'eval_prevalence': float(y_ev.mean()),
                   'train_loss_last_epoch': epoch_loss[-1],
                   'elapsed_s': round(time.perf_counter() - t0, 1)}
            rows.append(row); probs_eval.append(pe)
            print(f"[{a.arm} s{a.seed}] r={r:02d} ep={epoch:03d} offset={row['offset']:+.5f} "
                  f"AUROC={row['auroc']:.4f} loss={row['train_loss_last_epoch']:.4f} t={row['elapsed_s']}s", flush=True)

    run_dir.mkdir(parents=True)
    import csv
    with open(run_dir / 'round_series.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    np.savez_compressed(run_dir / 'round_probs_eval.npz', probs_eval=np.stack(probs_eval),
                        rounds=np.arange(1, len(rows) + 1), ev_idx=ev_idx, y_eval=y_ev.astype(np.float32))
    cfg = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           'script': str(Path(__file__).name), 'script_sha256': sha256(Path(__file__)),
           'model_py': str(MODEL_FILE), 'model_py_sha256': sha256(MODEL_FILE),
           'data_file': str(DATA_FILE), 'data_sha256': sha256(DATA_FILE),
           'split_file': str(SPLIT_FILE), 'split_sha256': sha256(SPLIT_FILE),
           'split_reproduced_rng20251014': True, 'test_data_loaded': False,
           'n_train': int(n), 'n_eval': int(len(ev_idx)), 'optimizer_inits': n_resets,
           'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
           'torch_threads': torch.get_num_threads(), 'started_utc': started_utc,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': round(time.perf_counter() - t0, 1),
           'epoch_train_loss': epoch_loss}
    (run_dir / 'config.json').write_text(json.dumps(cfg, indent=2))
    print(f'DONE {a.arm} seed {a.seed}: optimizer inits={n_resets} wall={cfg["wall_seconds"]}s -> {run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
