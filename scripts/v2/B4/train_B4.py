"""Protocol v2.1, Block B4: second model class, logistic regression (38 -> 1). Clarifications C1-C4 in deviation_log.md.

--mode fed (24 runs: alpha in {0.2, 0.5, 1} x 8 seeds): results_v2/B2/train_B2.py's training unchanged except for the
  model class and lr:
  * random/numpy/torch seeded with the run seed before the global model is built;
  * local_train verbatim (per-(seed, round, client) shuffle + torch stream via mix_seed; Adam created fresh per client
    per round; unweighted BCE-with-logits, pos_weight 1.0; batch 128; E = 3 local epochs), model = LogisticRegression,
    lr = 0.01;
  * aggregate verbatim (FedAvg, weights n_k / N); all 10 clients every round; 60 rounds; no outage;
  * partitions: the B2 Dirichlet files results_v2/partitions/a<alpha>/brfss_client_partitions_seed<seed>.npz.
--mode pooled (8 runs, one per seed): A3 arm C1 budget rule (results_centralized_A3/train_centralized_A3.py): the same
  model and seeding, continuous Adam lr 0.01 (never re-initialised), batch 128, all 239,777 training rows, 180 epochs,
  shuffling torch.Generator().manual_seed(seed); pooled "round" r = end of epoch 3r (r = 1..60).
Outputs after every (pooled-)round: raw output LOGITS (float32) on the full 2025 validation split (the analysis selects
the v1 EVAL half) and on E (BRFSS 2023). No outcome value is computed or printed. The test split is never loaded; E labels
are not read. Writes only <out-root>/fed/a<alpha>/seed_<seed>/ or <out-root>/pooled/seed_<seed>/ (via .partial), which
must not exist. src/model.py is not used or modified.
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

HERE = Path(__file__).resolve().parent                  # .../brfss_2025/results_v2/B4
V2 = HERE.parent
BRFSS = V2.parent
DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
E_FILE = V2 / 'data' / 'E_2023_processed.npz'
N_TRAIN = 239777
INPUT_DIM = 38


class LogisticRegression(torch.nn.Module):
    """38 -> 1 logistic regression (protocol B4); outputs logits."""

    def __init__(self, input_dim):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mix_seed(seed, round_id, client_id):  # verbatim from run_fedavg_control_v8.py / train_B2.py
    return (seed * 1_000_003 + round_id * 101 + client_id) % (2 ** 63 - 1)


def local_train(global_state, Xc, yc, *, seed, round_id, client_id, input_dim, epochs, batch_size, lr, device):
    """train_B2.local_train verbatim except model class (LogisticRegression instead of MLP)."""
    model = LogisticRegression(input_dim=input_dim).to(device)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
    shuffle_seed = mix_seed(seed, round_id, client_id)
    torch.manual_seed(shuffle_seed)  # per-client torch stream (kept verbatim; LR has no dropout)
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


def aggregate(updates):  # verbatim from run_fedavg_control_v8.py / train_B2.py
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


def run_fed(client_tensors, X_val, X_E, *, seed, rounds, epochs, batch_size, lr, device, tag=''):
    """train_B2's loop with LogisticRegression. Returns per-round logits and loss rows."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = LogisticRegression(input_dim=X_val.shape[1]).to(device)
    z_val, z_E, rows = [], [], []
    t0 = time.perf_counter()
    for round_id in range(1, rounds + 1):
        rs = time.perf_counter()
        global_state = copy.deepcopy(model.state_dict())
        updates = [local_train(global_state, *client_tensors[c], seed=seed, round_id=round_id, client_id=c,
                               input_dim=X_val.shape[1], epochs=epochs, batch_size=batch_size, lr=lr, device=device)
                   for c in range(len(client_tensors))]
        model.load_state_dict(aggregate(updates))
        z_val.append(predict_logits(model, X_val, device))
        z_E.append(predict_logits(model, X_E, device))
        loss = float(np.mean([u[2] for u in updates]))
        rows.append({'round': round_id, 'mean_client_loss': loss, 'seconds': round(time.perf_counter() - rs, 2)})
        print(f'[B4 {tag}] round {round_id:02d}/{rounds} mean client train loss={loss:.4f} '
              f't={rows[-1]["seconds"]:.1f}s total={time.perf_counter() - t0:.0f}s', flush=True)
    return z_val, z_E, rows


def run_pooled(X_train, y_train, X_val, X_E, *, seed, epochs, epochs_per_round, batch_size, lr, device, tag=''):
    """A3 C1 loop (continuous Adam) with LogisticRegression. Returns logits at the end of every epochs_per_round-th epoch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = LogisticRegression(input_dim=X_train.shape[1]).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()  # unweighted
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train).reshape(-1, 1)
    n = len(Xt)
    optimizer = None
    n_inits = 0
    z_val, z_E, rows = [], [], []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if optimizer is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            n_inits += 1
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, nb = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(Xt[idx]), yt[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            loss.backward()
            optimizer.step()
            tot += float(loss.item()); nb += 1
        if epoch % epochs_per_round == 0:
            r = epoch // epochs_per_round
            z_val.append(predict_logits(model, X_val, device))
            z_E.append(predict_logits(model, X_E, device))
            rows.append({'round': r, 'epoch': epoch, 'train_loss_last_epoch': tot / nb,
                         'elapsed_s': round(time.perf_counter() - t0, 1)})
            print(f'[B4 {tag}] round {r:02d} epoch {epoch:03d} train loss={tot / nb:.4f} t={rows[-1]["elapsed_s"]}s',
                  flush=True)
    return z_val, z_E, rows, n_inits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['fed', 'pooled'], required=True)
    ap.add_argument('--alpha', choices=['0.2', '0.5', '1'], default=None)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--local-epochs', type=int, default=3)
    ap.add_argument('--epochs-per-round', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out-root', type=Path, default=HERE / 'runs')
    a = ap.parse_args()
    if (a.mode == 'fed') != (a.alpha is not None):
        ap.error('--alpha is required for --mode fed and not allowed for --mode pooled')
    run_dir = (a.out_root / 'fed' / f'a{a.alpha}' / f'seed_{a.seed}' if a.mode == 'fed'
               else a.out_root / 'pooled' / f'seed_{a.seed}')
    if run_dir.exists() or run_dir.with_name(run_dir.name + '.partial').exists():
        print(f'REFUSED: run dir exists: {run_dir}')
        return 2
    torch.set_num_threads(a.threads)
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    with np.load(DATA_FILE, allow_pickle=False) as d:          # train + validation only
        X_train = d['X_train'].astype(np.float32)
        y_train = d['y_train'].astype(np.float32)
        X_val = d['X_val'].astype(np.float32)
    with np.load(E_FILE, allow_pickle=False) as d:
        X_E = d['X_E'].astype(np.float32)                       # labels of E are not read here
    assert len(y_train) == N_TRAIN and X_train.shape[1] == X_val.shape[1] == X_E.shape[1] == INPUT_DIM
    device = torch.device('cpu')
    extra = {}
    if a.mode == 'fed':
        part_file = V2 / 'partitions' / f'a{a.alpha}' / f'brfss_client_partitions_seed{a.seed}.npz'
        with np.load(part_file, allow_pickle=False) as d:
            n_clients = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
            clients = [d[f'client_{i}_indices'].copy() for i in range(n_clients)]
        combined = np.concatenate(clients)
        assert n_clients == 10 and len(combined) == N_TRAIN
        assert np.array_equal(np.sort(combined), np.arange(N_TRAIN))
        client_tensors = [(torch.from_numpy(X_train[i]), torch.from_numpy(y_train[i]).reshape(-1, 1)) for i in clients]
        z_val, z_E, rows = run_fed(client_tensors, X_val, X_E, seed=a.seed, rounds=a.rounds, epochs=a.local_epochs,
                                   batch_size=a.batch_size, lr=a.lr, device=device, tag=f'fed a{a.alpha} s{a.seed}')
        extra = {'partition_file': str(part_file), 'partition_sha256': sha256(part_file),
                 'client_sizes': [int(len(i)) for i in clients],
                 'client_positives': [int(y_train[i].sum()) for i in clients]}
    else:
        z_val, z_E, rows, n_inits = run_pooled(X_train, y_train, X_val, X_E, seed=a.seed,
                                               epochs=a.rounds * a.epochs_per_round,
                                               epochs_per_round=a.epochs_per_round, batch_size=a.batch_size, lr=a.lr,
                                               device=device, tag=f'pooled s{a.seed}')
        extra = {'epochs': a.rounds * a.epochs_per_round, 'optimizer_inits': n_inits, 'n_train': N_TRAIN}

    tmp = run_dir.with_name(run_dir.name + '.partial')
    tmp.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(tmp / 'round_logits.npz', logits_val=np.stack(z_val), logits_E=np.stack(z_E),
                        rounds=np.arange(1, len(z_val) + 1))
    with open(tmp / 'round_train_loss.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           'block': 'B4', 'protocol': 'v2.1', 'mode': a.mode, 'model': 'LogisticRegression(38 -> 1)',
           'n_parameters': INPUT_DIM + 1, 'script': Path(__file__).name, 'script_sha256': sha256(Path(__file__)),
           'data_file': str(DATA_FILE), 'data_sha256': sha256(DATA_FILE), 'E_file': str(E_FILE), 'E_sha256': sha256(E_FILE),
           **extra, 'n_val': int(len(X_val)), 'n_E': int(len(X_E)), 'test_data_loaded': False, 'E_labels_loaded': False,
           'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
           'torch_threads': torch.get_num_threads(), 'started_utc': started_utc,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': round(time.perf_counter() - t0, 1)}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=2))
    tmp.rename(run_dir)
    print(f'DONE B4 {a.mode} {("a" + a.alpha + " ") if a.alpha else ""}seed {a.seed}: wall={cfg["wall_seconds"]}s '
          f'-> {run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
