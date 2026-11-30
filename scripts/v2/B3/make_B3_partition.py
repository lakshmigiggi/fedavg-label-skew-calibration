"""Protocol v2.1 Block B3: build the 9 Census-division natural partition (Appendix A) from the 2025 training split.

Reads ONLY y_train and state_train from brfss_processed.npz (no features, no validation/test arrays).
Client id k-1 = Census division k. Training rows whose _STATE code is not in Appendix A are excluded.
Refuses to write unless every count recorded before the freeze (cbm_v10/v2_prefreeze_facts.md section 3) is reproduced
exactly (deviation D1 in B3/deviation_log.md). Writes results_v2/partitions/natural/brfss_census_divisions.npz and
partition_record.json (SHA-256 of the npz, counts, counts-only quantities). Refuses if either exists.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
BR = V2.parent
DATA = BR / 'results_validation' / 'brfss_processed.npz'
OUTD = V2 / 'partitions' / 'natural'
NPZ = OUTD / 'brfss_census_divisions.npz'
REC = OUTD / 'partition_record.json'
IST = timezone(timedelta(hours=5, minutes=30))

DIVISIONS = {1: ('New England', [9, 23, 25, 33, 44, 50]), 2: ('Middle Atlantic', [34, 36, 42]),
             3: ('East North Central', [17, 18, 26, 39, 55]), 4: ('West North Central', [19, 20, 27, 29, 31, 38, 46]),
             5: ('South Atlantic', [10, 11, 12, 13, 24, 37, 45, 51, 54]), 6: ('East South Central', [1, 21, 28, 47]),
             7: ('West South Central', [5, 22, 40, 48]), 8: ('Mountain', [4, 8, 16, 30, 32, 35, 49, 56]),
             9: ('Pacific', [2, 6, 15, 41, 53])}
# Facts recorded before the freeze (v2_prefreeze_facts.md section 3)
EXP_N = [31890, 16672, 32896, 37245, 37948, 11623, 13773, 29172, 24830]
EXP_POS = [4199, 2243, 5380, 5522, 6578, 2276, 2433, 3684, 3217]
EXP_EXCL = {66: (1245, 237), 72: (2483, 510)}
EXP = {'g_a_All': -0.0090505918, 'm_All': -1.7395159240, 'm_S_out': -1.8164673437, 'delta_m': -0.0769514197,
       'logit_pi_All': -1.7304653323, 'pi_All': 0.1505280683}
OUTAGE_DIVISIONS = (5, 6, 7)
EPS = 1e-6


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def logit(p):
    return float(np.log(p / (1 - p)))


def counts_quantities(n, pos, members):
    n = np.asarray(n, float)[list(members)]
    p = np.clip(np.asarray(pos, float)[list(members)] / n, EPS, 1 - EPS)
    N = n.sum()
    pi = float((n * p).sum() / N)
    m = float(((n / N) * np.log(p / (1 - p))).sum())
    return {'N': int(N), 'pi': pi, 'm': m, 'logit_pi': logit(pi), 'g_a': m - logit(pi)}


def main():
    if NPZ.exists() or REC.exists():
        print('REFUSED: natural partition file or record already exists'); return 2
    with np.load(DATA, allow_pickle=False) as z:
        y = z['y_train'].astype(np.int64).reshape(-1)
        st_f = z['state_train'].reshape(-1).astype(float)
    if not np.all(st_f == np.round(st_f)):
        print('REFUSED: non-integer state codes'); return 3
    st = st_f.astype(np.int64)
    lookup = {s: k for k, (_, ss) in DIVISIONS.items() for s in ss}
    assert len(lookup) == 51
    div = np.array([lookup.get(int(s), 0) for s in st])
    clients = [np.where(div == k)[0].astype(np.int64) for k in range(1, 10)]
    excluded = np.where(div == 0)[0].astype(np.int64)
    n = [len(c) for c in clients]
    pos = [int(y[c].sum()) for c in clients]
    ex_codes = {int(c): (int((st[excluded] == c).sum()), int(y[excluded][st[excluded] == c].sum()))
                for c in np.unique(st[excluded])}
    allq = counts_quantities(n, pos, range(9))
    present = [k - 1 for k in range(1, 10) if k not in OUTAGE_DIVISIONS]
    outq = counts_quantities(n, pos, present)
    prev = np.array(pos) / np.array(n)
    top3 = sorted((np.argsort(-prev, kind='stable')[:3] + 1).tolist())
    obs = {'g_a_All': allq['g_a'], 'm_All': allq['m'], 'm_S_out': outq['m'], 'delta_m': outq['m'] - allq['m'],
           'logit_pi_All': allq['logit_pi'], 'pi_All': allq['pi']}
    problems = []
    if n != EXP_N: problems.append(f'n {n}')
    if pos != EXP_POS: problems.append(f'positives {pos}')
    if ex_codes != EXP_EXCL: problems.append(f'excluded {ex_codes}')
    if len(excluded) != 3728 or int(y[excluded].sum()) != 747: problems.append('excluded total')
    if sum(n) != 236049 or len(y) != 239777: problems.append('N')
    if top3 != sorted(OUTAGE_DIVISIONS): problems.append(f'top-3 prevalence divisions {top3}')
    for k, v in EXP.items():
        if abs(obs[k] - v) > 1e-9: problems.append(f'{k} {obs[k]!r} vs {v}')
    allidx = np.sort(np.concatenate(clients + [excluded]))
    if not np.array_equal(allidx, np.arange(len(y))): problems.append('indices not a partition of the training rows')
    if problems:
        print('REFUSED: does not reproduce the pre-freeze facts:', problems); return 4
    OUTD.mkdir(parents=True, exist_ok=True)
    np.savez(NPZ, **{f'client_{i}_indices': c for i, c in enumerate(clients)}, excluded_indices=excluded,
             division_of_client=np.arange(1, 10))
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'script': 'make_B3_partition.py', 'script_sha256': sha256(Path(__file__)),
           'source': str(DATA), 'source_sha256': sha256(DATA), 'arrays_read': ['y_train', 'state_train'],
           'partition_file': str(NPZ), 'partition_sha256': sha256(NPZ),
           'clients': [{'client_id': i, 'division': i + 1, 'name': DIVISIONS[i + 1][0], 'n': n[i], 'positives': pos[i],
                        'prevalence': float(prev[i])} for i in range(9)],
           'excluded': {'rows': int(len(excluded)), 'positives': int(y[excluded].sum()),
                        'by_state_code': {str(k): {'rows': v[0], 'positives': v[1]} for k, v in ex_codes.items()}},
           'outage_divisions': list(OUTAGE_DIVISIONS), 'outage_client_ids': [d - 1 for d in OUTAGE_DIVISIONS],
           'counts_only': {'All': allq, 'S_out_present_6': outq, 'delta_m': outq['m'] - allq['m'],
                           'delta_logit_pi': outq['logit_pi'] - allq['logit_pi'], 'S_out_share': outq['N'] / allq['N']},
           'matches_prefreeze_facts': True}
    REC.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
