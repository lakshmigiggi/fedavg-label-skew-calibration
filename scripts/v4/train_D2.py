"""Protocol v4 Block D2: FedAvg on the ten covariate clients, trained exactly as v3 C1. One run = one seed.

Training is v3/train_C1.py unchanged except for the inputs: the client partition is results_v4/partitions/
covariate_partition.npz and the hold-out is results_v4/partitions/holdout/holdout_seed<seed>.npz; outputs go to
results_v4/D2/runs/seed_<seed>/. Copied unchanged from train_C1.py: MLP 38-64-32-1 (src/model.py); random/numpy/torch
seeded with the run seed before the global MLP is built; local_train (per-(seed, round, client) shuffle and dropout
stream via mix_seed; Adam lr 0.001 created fresh per client per round; unweighted BCE-with-logits; batch 128; 3 local
epochs); FedAvg weights n_k / N over the training portions; all 10 clients every round; 60 rounds.
Saved (raw logits, float32) after each round r = 41..60: logits_cal, logits_train, logits_val (full 2025 validation
split), logits_E (BRFSS 2023), with cal_index / train_index / offsets, exactly as train_C1.py.
No outcome value is computed or printed. The test split is never loaded; validation and E labels are never read.
SHA-256 of this script and of every input are recorded at start and end (config.json); the run fails if any changed.
--smoke-test (code test only; never used by run_D2_batch.py): 2 rounds, logits saved at rounds 1-2 on the calibration
sets and training portions only; validation split and E not loaded.
--dry-run ROOT: synthetic project tree (data, model.py and partitions under ROOT); used by the tests only.
"""
from pathlib import Path
import argparse
import copy
import csv
import importlib.util
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)

N_CLIENTS = 10
ROUNDS, SAVE_FIRST, SAVE_LAST = 60, 41, 60


def load_mlp(model_file):
    spec = importlib.util.spec_from_file_location('model', model_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MLP


def mix_seed(seed, round_id, client_id):  # verbatim from train_C1.py
    return (seed * 1_000_003 + round_id * 101 + client_id) % (2 ** 63 - 1)


def local_train(MLP, global_state, Xc, yc, *, seed, round_id, client_id, input_dim, epochs, batch_size, lr, device):
    """Verbatim from train_C1.py (MLP class passed in)."""
    model = MLP(input_dim=input_dim).to(device)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
    shuffle_seed = mix_seed(seed, round_id, client_id)
    torch.manual_seed(shuffle_seed)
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


def aggregate(updates):  # verbatim from train_C1.py
    total = sum(n for _, n, _ in updates)
    return {key: sum(state[key] * (n / total) for state, n, _ in updates) for key in updates[0][0]}


@torch.no_grad()
def predict_logits(model, X, device):  # verbatim from train_C1.py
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
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--smoke-test', action='store_true')
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    rounds, save_first, save_last = (2, 1, 2) if a.smoke_test else (ROUNDS, SAVE_FIRST, SAVE_LAST)
    part_file = P['parts'] / 'covariate_partition.npz'
    hold_file = P['parts'] / 'holdout' / f'holdout_seed{a.seed}.npz'
    run_dir = P['D2'] / 'runs' / f'seed_{a.seed}'
    if run_dir.exists() or run_dir.with_name(run_dir.name + '.partial').exists():
        print(f'REFUSED: run dir exists: {run_dir}'); return 2
    torch.set_num_threads(a.threads)
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    files = {'train_D2.py': Path(__file__), 'model.py': P['model'], 'brfss_processed.npz': P['data'],
             'partition': part_file, 'holdout': hold_file}
    if not a.smoke_test:
        files['E_2023_processed.npz'] = P['E']
    h_start = {k: core.sha256(p) for k, p in files.items()}
    MLP = load_mlp(P['model'])

    with np.load(P['data'], allow_pickle=False) as d:              # train (+ validation features); test never loaded
        X_train = d['X_train'].astype(np.float32)
        y_train = d['y_train'].astype(np.float32)
        X_val = None if a.smoke_test else d['X_val'].astype(np.float32)
    X_E = None
    if not a.smoke_test:
        with np.load(P['E'], allow_pickle=False) as d:
            X_E = d['X_E'].astype(np.float32)                      # labels of E are not read
    with np.load(part_file, allow_pickle=False) as d:
        clients = [d[f'client_{i}_indices'].copy() for i in range(N_CLIENTS)]
    with np.load(hold_file, allow_pickle=False) as d:
        tr = [d[f'client_{i}_train_indices'].copy() for i in range(N_CLIENTS)]
        cal = [d[f'client_{i}_cal_indices'].copy() for i in range(N_CLIENTS)]
    n_split = len(y_train)
    assert X_train.shape[1] == 38
    assert np.array_equal(np.sort(np.concatenate(clients)), np.arange(n_split))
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
        updates = [local_train(MLP, global_state, *client_tensors[c], seed=a.seed, round_id=round_id, client_id=c,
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
        print(f'[D2 s{a.seed}] round {round_id:02d}/{rounds} mean client train loss={loss:.4f} '
              f't={rows[-1]["seconds"]:.1f}s total={time.perf_counter() - t0:.0f}s', flush=True)

    h_end = {k: core.sha256(p) for k, p in files.items()}
    if h_end != h_start:
        print('FAILED: an input or this script changed during the run:', [k for k in h_start if h_start[k] != h_end[k]])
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
           'block': 'D2', 'protocol': 'v4', 'dry_run': P['dry_run'], 'dry_run_stub': False, 'smoke_test': a.smoke_test,
           'rounds': rounds, 'saved_rounds': [save_first, save_last], 'script': Path(__file__).name,
           'input_files': {k: str(p) for k, p in files.items()}, 'sha256_start': h_start, 'sha256_end': h_end,
           'inputs_unchanged': True,
           'client_sizes': [int(len(i)) for i in clients], 'client_positives': [int(y_train[i].sum()) for i in clients],
           'train_portion_sizes': [int(len(i)) for i in tr], 'train_portion_positives': [int(y_train[i].sum()) for i in tr],
           'cal_sizes': [int(len(i)) for i in cal], 'cal_positives': [int(y_train[i].sum()) for i in cal],
           'n_val': None if a.smoke_test else int(len(X_val)), 'n_E': None if a.smoke_test else int(len(X_E)),
           'test_data_loaded': False, 'val_labels_loaded': False, 'E_labels_loaded': False,
           'val_and_E_loaded': not a.smoke_test,
           'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
           'torch_threads': torch.get_num_threads(), 'started_utc': started_utc,
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'wall_seconds': round(time.perf_counter() - t0, 1)}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=2))
    tmp.rename(run_dir)
    print(f'DONE D2 seed {a.seed}{" (SMOKE TEST)" if a.smoke_test else ""}: wall={cfg["wall_seconds"]}s -> {run_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
