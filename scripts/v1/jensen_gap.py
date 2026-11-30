"""Test the 'intercept-averaging (Jensen) gap' explanation of FedAvg under-prediction.

Hypothesis: with label skew each client learns an intercept ~ logit(p_k). FedAvg averages the
parameters, so the global intercept is ~ sum_k w_k*logit(p_k), which is BELOW logit(pi) because
logit is concave for p<0.5. Predicted logit gap  G = sum_k w_k*logit(p_k) - logit(pi)  (w_k = n_k/N).
Observed logit gap = logit(mean predicted prob) - logit(validation prevalence).
Prints both per seed (last 10 rounds of a healthy history.csv) and their correlation.
The model also uses covariates, so expect the same sign and a smaller magnitude, not equality.

Usage (project root), partitions per seed, healthy histories from the final runs:
  venv\\Scripts\\python.exe phase2_baseline_validation\\brfss_2025\\jensen_gap.py
Optional: --partition-pattern, --history-pattern with {seed} placeholders.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def logit(x):
    return float(np.log(x / (1 - x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=HERE / 'results_validation' / 'brfss_processed.npz')
    ap.add_argument('--partition-pattern', default=str(HERE / 'results_validation' /
                    'brfss_client_partitions_seed{seed}.npz'))
    ap.add_argument('--history-pattern', default=str(HERE / 'results_fedavg_final' / 'healthy' /
                    'seed_{seed}' / 'standard' / 'history.csv'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62, 72, 82])
    a = ap.parse_args()
    with np.load(a.data, allow_pickle=False) as d:
        y = d['y_train'].astype(np.float64).reshape(-1)
        yv = d['y_val'].astype(np.float64).reshape(-1)
    prev_val = float(yv.mean())
    pred, obs = [], []
    print(f'{"seed":>5} {"pred_gap":>9} {"obs_gap":>9} {"obs/pred":>9} {"mean_pred":>10}')
    for s in a.seeds:
        with np.load(a.partition_pattern.format(seed=s), allow_pickle=False) as d:
            idx = [d[f'client_{i}_indices'] for i in range(len([k for k in d.files
                   if k.startswith('client_') and k.endswith('_indices')]))]
        n = np.array([len(i) for i in idx], float)
        p = np.array([y[i].mean() for i in idx])
        w = n / n.sum()
        pi = float((n * p).sum() / n.sum())
        g = float((w * np.log(p / (1 - p))).sum() - logit(pi))
        rows = list(csv.DictReader(open(a.history_pattern.format(seed=s), encoding='utf-8')))
        mp = float(np.mean([float(r['validation_mean_pred']) for r in rows[-10:]]))
        og = logit(mp) - logit(prev_val)
        pred.append(g); obs.append(og)
        print(f'{s:>5} {g:9.3f} {og:9.3f} {og / g:9.2f} {mp:10.4f}')
    if len(pred) > 2:
        print('\ncorrelation(pred_gap, obs_gap) =', round(float(np.corrcoef(pred, obs)[0, 1]), 3))


if __name__ == '__main__':
    main()
