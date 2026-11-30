"""Protocol v2.1, Block B1: local-training dose-response (no-outage control, Dirichlet alpha = 0.5, seeds 202..272).

Arms (protocol Section 4; clarifications C4/C5 in deviation_log.md):
  E1        FedAvg, 1 local epoch, 60 rounds
  E5        FedAvg, 5 local epochs, 60 rounds
  Prox0.01  FedAvg, 3 local epochs, FedProx mu = 0.01, 60 rounds
  Prox0.1   FedAvg, 3 local epochs, FedProx mu = 0.1, 60 rounds
  FedSGD    5,000 server steps: each client computes the mean BCE gradient on one fresh 1,024-row local minibatch
            (without replacement; stream mix_seed(seed, step, client)); the server averages gradients with weights
            n_k / N and takes one step of a single persistent Adam optimizer (lr 0.001); evaluate every 50 steps.
  (E3 = B2 alpha 0.5, not re-run.)

FedAvg arms are train_B2.py unchanged (port of run_fedavg_control_v8.py, mode 'standard'), except the number of local
epochs and, for FedProx, mu/2 * ||w - w_global||^2 added to every local minibatch loss (no term when mu = 0, so the
mu = 0 path is bit-identical to train_B2.py). Seeding/initialisation as B2: random/numpy/torch seeded with the run seed
before the global MLP is built. Dropout is active in training (model.train()).

Outputs: raw LOGITS (float32) of the global model after every evaluation on the full 2025 validation split and on E.
No outcome value is computed or printed. The test split is never loaded; E labels are not read.
Writes only <out-root>/<arm>/seed_<seed>/ (via .partial + rename), which must not exist.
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

HERE = Path(__file__).resolve().parent                  # .../brfss_2025/results_v2/B1
V2 = HERE.parent
BRFSS = V2.parent
SCAFFOLD = BRFSS.parents[1]
sys.path.insert(0, str(SCAFFOLD))
from src.model import MLP  # noqa: E402

DATA_FILE = BRFSS / 'results_validation' / 'brfss_processed.npz'
E_FILE = V2 / 'data' / 'E_2023_processed.npz'
MODEL_FILE = SCAFFOLD / 'src' / 'model.py'
ARMS = {'E1': {'epochs': 1, 'mu': 0.0}, 'E5': {'epochs': 5, 'mu': 0.0},
        'Prox0.01': {'epochs': 3, 'mu': 0.01}, 'Prox0.1': {'epochs': 3, 'mu': 0.1}, 'FedSGD': {}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mix_seed(seed, round_id, client_id):  # verbatim from run_fedavg_control_v8.py
    return (seed * 1_000_003 + round_id * 101 + client_id) % (2 ** 63 - 1)


def local_train(global_state, Xc, yc, *, seed, round_id, client_id, input_dim, epochs, batch_size, lr, device, mu):
    """train_B2.local_train (v8, adam, pos_weight 1.0, legacy_rng False) + optional FedProx term (mu > 0 only)."""
    model = MLP(input_dim=input_dim).to(device)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
    if mu > 0:
        anchor = [p.detach().clone() for p in model.parameters()]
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
            bce = float(loss.item())
            if mu > 0:
                loss = loss + (mu / 2.0) * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            loss.backward()
            optimizer.step()
            loss_total += bce
            batch_count += 1
    return copy.deepcopy(model.state_dict()), n, loss_total / batch_count


def aggregate(updates):  # verbatim from run_fedavg_control_v8.py
    total = sum(n for _, n, _ in updates)
    return {key: sum(state[key] * (n / total) for state, n, _ in updates) for key in updates[0][0]}


def fedsgd_step(model, optimizer, client_tensors, weights, *, seed, step, minibatch):
    """One FedSGD server step: per-client mean-BCE gradient on a fresh minibatch, n_k/N-weighted average, one Adam step."""
    model.train()
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0]))
    params = list(model.parameters())
    acc = [torch.zeros_like(p) for p in params]
    losses = []
    for c, (Xc, yc) in enumerate(client_tensors):
        s = mix_seed(seed, step, c)
        torch.manual_seed(s)  # per-client dropout stream
        gen = torch.Generator().manual_seed(s)
        idx = torch.randperm(len(Xc), generator=gen)[:minibatch]
        model.zero_grad(set_to_none=True)
        loss = criterion(model(Xc[idx]), yc[idx])
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss: step={step}, client={c}')
        loss.backward()
        for a_, p in zip(acc, params):
            a_.add_(p.grad, alpha=weights[c])
        losses.append(float(loss.item()))
    optimizer.zero_grad(set_to_none=True)
    for a_, p in zip(acc, params):
        p.grad = a_
    optimizer.step()
    return float(np.dot(weights, losses))


@torch.no_grad()
def predict_logits(model, X, device):
    model.eval()
    out = []
    for start in range(0, len(X), 4096):
        out.append(model(torch.from_numpy(X[start:start + 4096]).to(device)).reshape(-1).cpu().numpy())
    z = np.concatenate(out).astype(np.float32)
    if not np.isfinite(z).all():
        raise RuntimeError('Non-finite logits')
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=list(ARMS), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--minibatch', type=int, default=1024)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out-root', type=Path, default=HERE / 'runs')
    a = ap.parse_args()
    alpha = '0.5'
    part_file = V2 / 'partitions' / f'a{alpha}' / f'brfss_client_partitions_seed{a.seed}.npz'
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
    with np.load(part_file, allow_pickle=False) as d:
        n_clients = len([k for k in d.files if k.startswith('client_') and k.endswith('_indices')])
        clients = [d[f'client_{i}_indices'].copy() for i in range(n_clients)]
    combined = np.concatenate(clients)
    assert n_clients == 10 and len(combined) == len(y_train) == 239777
    assert np.array_equal(np.sort(combined), np.arange(len(combined)))
    assert X_train.shape[1] == X_val.shape[1] == X_E.shape[1] == 38
    client_tensors = [(torch.from_numpy(X_train[i]), torch.from_numpy(y_train[i]).reshape(-1, 1)) for i in clients]
    sizes = np.array([len(i) for i in clients], float)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device('cpu')
    model = MLP(input_dim=38).to(device)
    z_val, z_E, rows, evals = [], [], [], []
    if a.arm == 'FedSGD':
        assert sizes.min() >= a.minibatch, 'a client has fewer rows than the minibatch'
        assert a.steps % a.eval_every == 0
        weights = sizes / sizes.sum()
        optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
        ts, losses = time.perf_counter(), []
        for step in range(1, a.steps + 1):
            losses.append(fedsgd_step(model, optimizer, client_tensors, weights, seed=a.seed, step=step,
                                      minibatch=a.minibatch))
            if step % a.eval_every == 0:
                z_val.append(predict_logits(model, X_val, device))
                z_E.append(predict_logits(model, X_E, device))
                evals.append(step)
                rows.append({'eval': step, 'mean_weighted_minibatch_loss_since_last_eval': float(np.mean(losses)),
                             'seconds': round(time.perf_counter() - ts, 2)})
                print(f'[B1 FedSGD s{a.seed}] step {step}/{a.steps} train loss={rows[-1][list(rows[-1])[1]]:.4f} '
                      f't={rows[-1]["seconds"]:.1f}s total={time.perf_counter() - t0:.0f}s', flush=True)
                ts, losses = time.perf_counter(), []
        unit = 'server_step'
    else:
        ep, mu = ARMS[a.arm]['epochs'], ARMS[a.arm]['mu']
        for round_id in range(1, a.rounds + 1):
            rs = time.perf_counter()
            global_state = copy.deepcopy(model.state_dict())
            updates = [local_train(global_state, *client_tensors[c], seed=a.seed, round_id=round_id, client_id=c,
                                   input_dim=38, epochs=ep, batch_size=a.batch_size, lr=a.lr, device=device, mu=mu)
                       for c in range(n_clients)]
            model.load_state_dict(aggregate(updates))
            z_val.append(predict_logits(model, X_val, device))
            z_E.append(predict_logits(model, X_E, device))
            evals.append(round_id)
            loss = float(np.mean([u[2] for u in updates]))
            rows.append({'eval': round_id, 'mean_client_loss': loss, 'seconds': round(time.perf_counter() - rs, 2)})
            print(f'[B1 {a.arm} s{a.seed}] round {round_id:02d}/{a.rounds} mean client train loss={loss:.4f} '
                  f't={rows[-1]["seconds"]:.1f}s total={time.perf_counter() - t0:.0f}s', flush=True)
        unit = 'round'

    tmp = run_dir.with_name(run_dir.name + '.partial')
    tmp.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(tmp / 'eval_logits.npz', logits_val=np.stack(z_val), logits_E=np.stack(z_E),
                        evals=np.array(evals, dtype=np.int64))
    with open(tmp / 'train_loss.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           'block': 'B1', 'protocol': 'v2.1', 'arm': a.arm, 'arm_spec': ARMS[a.arm], 'alpha': alpha, 'eval_unit': unit,
           'script': Path(__file__).name, 'script_sha256': sha256(Path(__file__)),
           'model_py_sha256': sha256(MODEL_FILE), 'data_file': str(DATA_FILE), 'data_sha256': sha256(DATA_FILE),
           'E_file': str(E_FILE), 'E_sha256': sha256(E_FILE),
           'partition_file': str(part_file), 'partition_sha256': sha256(part_file),
           'client_sizes': [int(len(i)) for i in clients],
           'client_positives': [int(y_train[i].sum()) for i in clients],
           'n_val': int(len(X_val)), 'n_E': int(len(X_E)), 'test_data_loaded': False, 'E_labels_loaded': False,
           'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
           'torch_threads': torch.get_num_threads(), 'started_utc': started_utc,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': round(time.perf_counter() - t0, 1)}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=2))
    tmp.rename(run_dir)
    print(f'DONE B1 {a.arm} seed {a.seed}: wall={cfg["wall_seconds"]}s -> {run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
