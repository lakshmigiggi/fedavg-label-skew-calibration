"""Protocol v3, Block C1: FedAvg control with client calibration hold-out. MLP 38-64-32-1, E = 3, 60 rounds, 10
clients, no outage; one run = one (alpha, seed).

Training is results_v2/B2/train_B2.py with one change: each client trains on its TRAINING PORTION only
(results_v3/partitions/holdout/a<alpha>/holdout_seed<seed>.npz). Copied from train_B2.py unchanged:
  * random/numpy/torch seeded with the run seed before the global MLP is built;
  * local_train (per-(seed, round, client) shuffle + dropout stream via mix_seed; Adam lr 0.001 created fresh per
    client per round; unweighted BCE-with-logits, pos_weight 1.0; batch 128; 3 local epochs);
  * aggregate (FedAvg, weights n_k / N over the training portions); all 10 clients every round.
Saved (raw output LOGITS, float32) after each round r = 41..60 (protocol Section 4):
  * logits_cal   - every client's calibration set, concatenated in client order (cal_offsets);
  * logits_train - every client's training portion, concatenated in client order (train_offsets);
  * logits_val   - the full 2025 validation split (34,254 rows; the analysis selects the v1 EVAL half, as in v2);
  * logits_E     - E = BRFSS 2023 (418,492 rows).
CAL5/CAL1 are subsets of the calibration set; their rows are located by the analysis from the hold-out file.
No outcome value is computed or printed. The test split is never loaded; validation and E labels are never read.
SHA-256 of this script and of every input are recorded at start and end (config.json); the run fails if any changed.

--smoke-test (pre-freeze code test only; never used by run_C1_batch.py): 2 rounds, logits saved at rounds 1-2, and
predictions ONLY on the calibration sets and training portions; the validation split and E are not even loaded.
Writes only <out-root>/a<alpha>/seed_<seed>/ (via .partial), which must not exist.
"""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

HERE = Path(__file__).resolve().parent                  # .../brfss_2025/v3
BRFSS = HERE.parent
V2 = BRFSS / 'results_v2'
V3 = BRFSS / 'results_v3'
SCAFFOLD = BRFSS.parents[1]
sys.path.insert(0, str(SCAFFOLD))
from src.model import MLP  # noqa: E402

DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
E_FILE = V2 / 'data' / 'E_2023_processed.npz'
MODEL_FILE = SCAFFOLD / 'src' / 'model.py'
N_CLIENTS = 10
N_TRAIN_SPLIT = 239777
ROUNDS, SAVE_FIRST, SAVE_LAST = 60, 41, 60


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mix_seed(seed, round_id, client_id):  # verbatim from train_B2.py / run_fedavg_control_v8.py
    return (seed * 1_000_003 + round_id * 101 + client_id) % (2 ** 63 - 1)


def local_train(global_state, Xc, yc, *, seed, round_id, client_id, input_dim, epochs, batch_size, lr, device):
    """Verbatim from train_B2.py (run_fedavg_control_v8.local_train, adam, positive_weight=1.0, legacy_rng=False)."""
    model = MLP(input_dim=input_dim).to(device)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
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


def aggregate(updates):  # verbatim from train_B2.py
    total = sum(n for _, n, _ in updates)
    return {key: sum(state[key] * (n / total) for state, n, _ in updates) for key in updates[0][0]}


@torch.no_grad()
def predict_logits(model, X, device):  # verbatim from train_B2.py
    model.eval()
    out = []
    for start in range(0, len(X), 4096):
        out.append(model(torch.from_numpy(X[start:start + 4096]).to(device)).reshape(-1).cpu().numpy())
    z = np.concatenate(out).astype(np.float32)
    if not np.isfinite(z).all():
        raise RuntimeError('Non-finite logits')
    return z


def default_paths(alpha, seed, part_root):
    return (part_root / 'dirichlet' / f'a{float(alpha):g}' / f'brfss_client_partitions_seed{seed}.npz',
            part_root / 'holdout' / f'a{alpha}' / f'holdout_seed{seed}.npz')


def input_hashes(files):
    return {k: sha256(p) for k, p in files.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', choices=['0.2', '0.5', '1'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--partition-root', type=Path, default=V3 / 'partitions')
    ap.add_argument('--out-root', type=Path, default=V3 / 'C1' / 'runs')
    ap.add_argument('--smoke-test', action='store_true',
                    help='code test only: 2 rounds, save rounds 1-2, predict only on calibration sets and training portions')
    a = ap.parse_args()
    rounds, save_first, save_last = (2, 1, 2) if a.smoke_test else (ROUNDS, SAVE_FIRST, SAVE_LAST)
    part_file, hold_file = default_paths(a.alpha, a.seed, a.partition_root)
    run_dir = a.out_root / f'a{a.alpha}' / f'seed_{a.seed}'
    if run_dir.exists() or run_dir.with_name(run_dir.name + '.partial').exists():
        print(f'REFUSED: run dir exists: {run_dir}')
        return 2
    torch.set_num_threads(a.threads)
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    files = {'train_C1.py': Path(__file__), 'model.py': MODEL_FILE, 'brfss_processed.npz': DATA_FILE,
             'partition': part_file, 'holdout': hold_file}
    if not a.smoke_test:
        files['E_2023_processed.npz'] = E_FILE
    h_start = input_hashes(files)

    with np.load(DATA_FILE, allow_pickle=False) as d:          # train (+ validation features); test never loaded
        X_train = d['X_train'].astype(np.float32)
        y_train = d['y_train'].astype(np.float32)
        X_val = None if a.smoke_test else d['X_val'].astype(np.float32)
    X_E = None
    if not a.smoke_test:
        with np.load(E_FILE, allow_pickle=False) as d:
            X_E = d['X_E'].astype(np.float32)                   # labels of E are not read
    with np.load(part_file, allow_pickle=False) as d:
        clients = [d[f'client_{i}_indices'].copy() for i in range(N_CLIENTS)]
    with np.load(hold_file, allow_pickle=False) as d:
        tr = [d[f'client_{i}_train_indices'].copy() for i in range(N_CLIENTS)]
        cal = [d[f'client_{i}_cal_indices'].copy() for i in range(N_CLIENTS)]
    assert len(y_train) == N_TRAIN_SPLIT and X_train.shape[1] == 38
    assert np.array_equal(np.sort(np.concatenate(clients)), np.arange(N_TRAIN_SPLIT))
    for i in range(N_CLIENTS):
        assert np.array_equal(np.sort(np.concatenate([tr[i], cal[i]])), np.sort(clients[i]))
        assert len(np.intersect1d(tr[i], cal[i])) == 0
    if not a.smoke_test:
        assert X_val.shape[1] == X_E.shape[1] == 38
    client_tensors = [(torch.from_numpy(X_train[i]), torch.from_numpy(y_train[i]).reshape(-1, 1)) for i in tr]
    cal_index, train_index = np.concatenate(cal), np.concatenate(tr)
    cal_offsets = np.cumsum([0] + [len(c) for c in cal])
    train_offsets = np.cumsum([0] + [len(t) for t in tr])
    X_cal, X_trp = np.ascontiguousarray(X_train[cal_index]), np.ascontiguousarray(X_train[train_index])

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device('cpu')
    model = MLP(input_dim=38).to(device)
    z = {'cal': [], 'train': [], 'val': [], 'E': []}
    rows = []
    for round_id in range(1, rounds + 1):
        rs = time.perf_counter()
        global_state = copy.deepcopy(model.state_dict())
        updates = [local_train(global_state, *client_tensors[c], seed=a.seed, round_id=round_id, client_id=c,
                               input_dim=38, epochs=3, batch_size=128, lr=0.001, device=device)
                   for c in range(N_CLIENTS)]
        model.load_state_dict(aggregate(updates))
        if save_first <= round_id <= save_last:
            z['cal'].append(predict_logits(model, X_cal, device))
            z['train'].append(predict_logits(model, X_trp, device))
            if not a.smoke_test:
                z['val'].append(predict_logits(model, X_val, device))
                z['E'].append(predict_logits(model, X_E, device))
        loss = float(np.mean([u[2] for u in updates]))
        rows.append({'round': round_id, 'mean_client_loss': loss, 'seconds': round(time.perf_counter() - rs, 2)})
        print(f'[C1 a{a.alpha} s{a.seed}] round {round_id:02d}/{rounds} mean client train loss={loss:.4f} '
              f't={rows[-1]["seconds"]:.1f}s total={time.perf_counter() - t0:.0f}s', flush=True)

    h_end = input_hashes(files)
    if h_end != h_start:
        print('FAILED: an input or this script changed during the run:',
              [k for k in h_start if h_start[k] != h_end[k]], flush=True)
        return 4
    tmp = run_dir.with_name(run_dir.name + '.partial')
    tmp.mkdir(parents=True, exist_ok=False)
    arrays = {'logits_cal': np.stack(z['cal']), 'logits_train': np.stack(z['train']),
              'rounds': np.arange(save_first, save_last + 1), 'cal_index': cal_index, 'train_index': train_index,
              'cal_offsets': cal_offsets, 'train_offsets': train_offsets}
    if not a.smoke_test:
        arrays['logits_val'] = np.stack(z['val'])
        arrays['logits_E'] = np.stack(z['E'])
    np.savez_compressed(tmp / 'round_logits.npz', **arrays)
    with open(tmp / 'round_train_loss.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           'block': 'C1', 'protocol': 'v3', 'smoke_test': a.smoke_test, 'rounds': rounds,
           'saved_rounds': [save_first, save_last], 'script': Path(__file__).name,
           'input_files': {k: str(p) for k, p in files.items()}, 'sha256_start': h_start, 'sha256_end': h_end,
           'inputs_unchanged': True,
           'client_sizes': [int(len(i)) for i in clients], 'client_positives': [int(y_train[i].sum()) for i in clients],
           'train_portion_sizes': [int(len(i)) for i in tr],
           'train_portion_positives': [int(y_train[i].sum()) for i in tr],
           'cal_sizes': [int(len(i)) for i in cal], 'cal_positives': [int(y_train[i].sum()) for i in cal],
           'n_val': None if a.smoke_test else int(len(X_val)), 'n_E': None if a.smoke_test else int(len(X_E)),
           'test_data_loaded': False, 'val_labels_loaded': False, 'E_labels_loaded': False,
           'val_and_E_loaded': not a.smoke_test,
           'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
           'torch_threads': torch.get_num_threads(), 'started_utc': started_utc,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': round(time.perf_counter() - t0, 1)}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=2))
    tmp.rename(run_dir)
    print(f'DONE C1 a{a.alpha} seed {a.seed}{" (SMOKE TEST)" if a.smoke_test else ""}: wall={cfg["wall_seconds"]}s '
          f'-> {run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
