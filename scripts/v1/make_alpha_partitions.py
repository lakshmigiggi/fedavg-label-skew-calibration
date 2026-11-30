"""Label-Dirichlet partitions at several concentration values, plus the matching outage schedule.

Same generator as partition_brfss_seeded.py (per-class Dirichlet + multinomial) but writes to
<out-dir>/a<alpha>/ so different alpha values never collide, and uses a RELAXED pre-declared
acceptance rule so very small alpha can be generated:
   every client >= --min-samples (100) rows and >= --min-pos (30) positives;
   every client prevalence in [--prev-min, --prev-max] = [0.002, 0.90].
(No max-client-fraction rule; extreme skew is the point of the sweep.)
The outage schedule uses the same rule as the main study: the k=4 clients with the highest training
prevalence are absent in rounds 21-40.

Clients are virtual survey-data partitions, NOT hospitals.

Example (project root):
  venv\\Scripts\\python.exe phase2_baseline_validation\\brfss_2025\\make_alpha_partitions.py --alpha 0.1 --seeds 42 52 62
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--clients', type=int, default=10)
    ap.add_argument('--data-dir', type=Path, default=HERE / 'results_validation')
    ap.add_argument('--out-dir', type=Path, default=HERE / 'results_alpha')
    ap.add_argument('--min-samples', type=int, default=100)
    ap.add_argument('--min-pos', type=int, default=30)
    ap.add_argument('--prev-min', type=float, default=0.002)
    ap.add_argument('--prev-max', type=float, default=0.90)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--fail-start', type=int, default=21)
    ap.add_argument('--fail-end', type=int, default=40)
    ap.add_argument('--max-attempts', type=int, default=300000)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    with np.load(a.data_dir / 'brfss_processed.npz', allow_pickle=False) as d:
        y = d['y_train'].astype(np.int64).reshape(-1)
    n_train = len(y)
    classes = np.unique(y)
    out = a.out_dir / f'a{a.alpha:g}'
    out.mkdir(parents=True, exist_ok=True)

    for seed in a.seeds:
        part = out / f'brfss_client_partitions_seed{seed}.npz'
        sched = out / f'schedule_seed{seed}_highest_prevalence_k{a.k}_r{a.fail_start}-{a.fail_end}.json'
        if (part.exists() or sched.exists()) and not a.force:
            raise SystemExit(f'{part.name} exists; use --force to overwrite')
        rng = np.random.default_rng(seed)
        cls_idx = {c: np.flatnonzero(y == c) for c in classes}
        clients = None
        for attempt in range(1, a.max_attempts + 1):
            # draw only the per-client COUNTS first (cheap); materialise indices once accepted
            counts = {c: rng.multinomial(len(cls_idx[c]), rng.dirichlet(np.full(a.clients, a.alpha)))
                      for c in classes}
            sizes = sum(counts[c] for c in classes)
            pos = counts[1] if 1 in counts else np.zeros(a.clients, dtype=np.int64)
            if sizes.min() < a.min_samples or pos.min() < a.min_pos:
                continue
            prev = pos / sizes
            if prev.min() < a.prev_min or prev.max() > a.prev_max:
                continue
            cand = [[] for _ in range(a.clients)]
            for c in classes:
                idx = cls_idx[c].copy()
                rng.shuffle(idx)
                for cid, chunk in enumerate(np.split(idx, np.cumsum(counts[c])[:-1])):
                    cand[cid].append(chunk)
            clients = [rng.permutation(np.concatenate(parts)).astype(np.int64) for parts in cand]
            accepted = attempt
            break
        if clients is None:
            raise SystemExit(f'alpha={a.alpha} seed={seed}: no acceptable partition; relax limits explicitly')
        assert np.array_equal(np.sort(np.concatenate(clients)), np.arange(n_train))
        np.savez_compressed(part, **{f'client_{i}_indices': c for i, c in enumerate(clients)})
        n = np.array([len(c) for c in clients])
        pos = np.array([int(y[c].sum()) for c in clients])
        prev = pos / n
        failed = sorted(np.argsort(-prev, kind='stable')[:a.k].tolist())
        avail = [c for c in range(a.clients) if c not in failed]
        sched.write_text(json.dumps({str(r): avail for r in range(a.fail_start, a.fail_end + 1)}))
        info = {'alpha': a.alpha, 'seed': seed, 'accepted_at_attempt': accepted,
                'failed_clients': failed, 'client_sizes': n.tolist(),
                'client_positive_rate': [round(float(p), 4) for p in prev],
                'failed_share_of_rows': float(n[failed].sum() / n.sum()),
                'failed_share_of_positives': float(pos[failed].sum() / pos.sum()),
                'prevalence_full': float(pos.sum() / n.sum()),
                'prevalence_remaining': float(pos[avail].sum() / n[avail].sum()),
                'constraints': {'min_samples': a.min_samples, 'min_positives': a.min_pos,
                                'prevalence_range': [a.prev_min, a.prev_max]}}
        (out / f'partition_info_seed{seed}.json').write_text(json.dumps(info, indent=2))
        print(f'alpha {a.alpha:g} seed {seed}: attempt {accepted}, sizes {n.min()}-{n.max()}, '
              f'prevalence {prev.min():.3f}-{prev.max():.3f}, failed {failed}, '
              f'positives removed {info["failed_share_of_positives"]:.1%}, '
              f'remaining prevalence {info["prevalence_remaining"]:.3f}')


if __name__ == '__main__':
    main()
