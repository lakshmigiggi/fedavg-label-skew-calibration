"""Protocol v2.1, Block B3: natural partition (9 US Census divisions), E = 3 local epochs, arms control and outage.

Training is results_v2/B2/train_B2.py unchanged (itself a port of v1 run_fedavg_control_v8.py, mode 'standard'):
  * random/numpy/torch seeded with the run seed before the global MLP is built;
  * local_train verbatim (per-(seed, round, client) shuffle + dropout stream via mix_seed; Adam lr 0.001 created fresh
    per client per round; unweighted BCE-with-logits; batch 128; 3 local epochs);
  * aggregate verbatim (FedAvg over the clients that trained this round, weights n_k / N_present); 60 rounds.
Only differences from B2 (clarification C2 in B3/deviation_log.md):
  * clients are the 9 Census divisions from results_v2/partitions/natural/brfss_census_divisions.npz (client id k-1 =
    division k; 3,728 excluded training rows are not used);
  * arm 'outage': client ids 4, 5, 6 (divisions 5 South Atlantic, 6 East South Central, 7 West South Central) do not
    train in rounds 21-40 and return at round 41; arm 'control': all 9 clients every round.
Outputs after every round: raw output LOGITS (float32) of the global model on the full 2025 validation split (the
analysis selects the v1 EVAL half) and on E (BRFSS 2023). No outcome value is computed or printed. The test split is
never loaded; E labels are not read. Writes only <out-root>/<arm>/seed_<seed>/ (via .partial), which must not exist.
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

HERE = Path(__file__).resolve().parent                  # .../brfss_2025/results_v2/B3
V2 = HERE.parent
BRFSS = V2.parent
SCAFFOLD = BRFSS.parents[1]
sys.path.insert(0, str(SCAFFOLD))
from src.model import MLP  # noqa: E402

DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
E_FILE = V2 / 'data' / 'E_2023_processed.npz'
MODEL_FILE = SCAFFOLD / 'src' / 'model.py'
PART_FILE = V2 / 'partitions' / 'natural' / 'brfss_census_divisions.npz'
N_CLIENTS = 9
N_RETAINED = 236049
OUTAGE_CLIENTS = (4, 5, 6)          # divisions 5, 6, 7
OUTAGE_FIRST, OUTAGE_LAST = 21, 40
ARMS = ('control', 'outage')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mix_seed(seed, round_id, client_id):  # verbatim from run_fedavg_control_v8.py / train_B2.py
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


def available_clients(arm, round_id, n_clients=N_CLIENTS):
    if arm == 'outage' and OUTAGE_FIRST <= round_id <= OUTAGE_LAST:
        return [c for c in range(n_clients) if c not in OUTAGE_CLIENTS]
    return list(range(n_clients))


def run_rounds(client_tensors, X_val, X_E, *, arm, seed, rounds, epochs, batch_size, lr, device, tag=''):
    """B2's training loop with the B3 availability schedule. Returns logits per round, loss rows and the schedule."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    input_dim = X_val.shape[1]
    model = MLP(input_dim=input_dim).to(device)
    z_val, z_E, rows, sched = [], [], [], []
    t0 = time.perf_counter()
    for round_id in range(1, rounds + 1):
        rs = time.perf_counter()
        avail = available_clients(arm, round_id, len(client_tensors))
        global_state = copy.deepcopy(model.state_dict())
        updates = [local_train(global_state, *client_tensors[c], seed=seed, round_id=round_id, client_id=c,
                               input_dim=input_dim, epochs=epochs, batch_size=batch_size, lr=lr, device=device)
                   for c in avail]
        model.load_state_dict(aggregate(updates))
        z_val.append(predict_logits(model, X_val, device))
        z_E.append(predict_logits(model, X_E, device))
        loss = float(np.mean([u[2] for u in updates]))
        sched.append(avail)
        rows.append({'round': round_id, 'n_clients_trained': len(avail), 'mean_client_loss': loss,
                     'seconds': round(time.perf_counter() - rs, 2)})
        print(f'[B3 {tag}] round {round_id:02d}/{rounds} clients={len(avail)} mean client train loss={loss:.4f} '
              f't={rows[-1]["seconds"]:.1f}s total={time.perf_counter() - t0:.0f}s', flush=True)
    return z_val, z_E, rows, sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=ARMS, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--local-epochs', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out-root', type=Path, default=HERE / 'runs')
    a = ap.parse_args()
    run_dir = a.out_root / a.arm / f'seed_{a.seed}'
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
    with np.load(PART_FILE, allow_pickle=False) as d:
        n_clients = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
        clients = [d[f'client_{i}_indices'].copy() for i in range(n_clients)]
        excluded = d['excluded_indices'].copy()
    combined = np.concatenate(clients)
    assert n_clients == N_CLIENTS and len(combined) == N_RETAINED and len(y_train) == 239777
    assert np.array_equal(np.sort(np.concatenate([combined, excluded])), np.arange(len(y_train)))
    assert X_train.shape[1] == X_val.shape[1] == X_E.shape[1] == 38
    client_tensors = [(torch.from_numpy(X_train[i]), torch.from_numpy(y_train[i]).reshape(-1, 1)) for i in clients]

    device = torch.device('cpu')
    z_val, z_E, rows, sched = run_rounds(client_tensors, X_val, X_E, arm=a.arm, seed=a.seed, rounds=a.rounds,
                                         epochs=a.local_epochs, batch_size=a.batch_size, lr=a.lr, device=device,
                                         tag=f'{a.arm} s{a.seed}')

    tmp = run_dir.with_name(run_dir.name + '.partial')
    tmp.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(tmp / 'round_logits.npz', logits_val=np.stack(z_val), logits_E=np.stack(z_E),
                        rounds=np.arange(1, a.rounds + 1))
    with open(tmp / 'round_train_loss.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           'block': 'B3', 'protocol': 'v2.1', 'arm': a.arm, 'script': Path(__file__).name,
           'script_sha256': sha256(Path(__file__)), 'model_py_sha256': sha256(MODEL_FILE),
           'data_file': str(DATA_FILE), 'data_sha256': sha256(DATA_FILE), 'E_file': str(E_FILE), 'E_sha256': sha256(E_FILE),
           'partition_file': str(PART_FILE), 'partition_sha256': sha256(PART_FILE),
           'client_sizes': [int(len(i)) for i in clients], 'client_positives': [int(y_train[i].sum()) for i in clients],
           'n_excluded': int(len(excluded)), 'outage_client_ids': list(OUTAGE_CLIENTS),
           'outage_rounds': [OUTAGE_FIRST, OUTAGE_LAST], 'clients_trained_per_round': sched,
           'n_val': int(len(X_val)), 'n_E': int(len(X_E)), 'test_data_loaded': False, 'E_labels_loaded': False,
           'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
           'torch_threads': torch.get_num_threads(), 'started_utc': started_utc,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': round(time.perf_counter() - t0, 1)}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=2))
    tmp.rename(run_dir)
    print(f'DONE B3 {a.arm} seed {a.seed}: wall={cfg["wall_seconds"]}s -> {run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
