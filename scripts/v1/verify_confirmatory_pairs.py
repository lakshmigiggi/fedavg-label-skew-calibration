"""Confirmatory pair verifier (protocol claude/protocol_confirmatory_v1_2026-10-17.md, section 8 item 1, gate G-C1/G-C3).

READ-ONLY. A new script; verify_control_matching.py is not modified. It trains nothing, opens no checkpoint (.pt files are
checked for existence only), no X_* array and no test array. Two sub-commands:

  pre    BEFORE training (gate G-C1). For each alpha x seed in --partition-root: partition npz, partition_info json and
         schedule json exist; partition covers the training rows exactly once; every client meets the acceptance limits
         (>= 100 rows, >= 30 positives, prevalence in [0.002, 0.90]); failed_clients equals the top-4 training prevalence
         (stable sort, ties to the lower client index); schedule lists the complement for rounds 21-40 only; optional
         comparison with the predicted table (accepted_at_attempt, absent clients). Reads ONLY the key y_train of --data-file.
  pairs  AFTER training (gate G-C3). For each alpha x seed: both arms' config.json, history.csv, round_probs.npz,
         labels_and_split.npz, round_calibration.csv, client_round_stats.csv and the six checkpoint files.

Every failed check is listed (the run does not stop at the first failure); exit code 0 only if all checks pass.
The report is created exclusively (mode 'x'); an existing report file is never overwritten.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path, PureWindowsPath

import numpy as np

N_CLIENTS = 10
K_ABSENT = 4
OUT_START, OUT_END = 21, 40
ROUNDS = 60
CKPT_ROUNDS = (20, 40, 41, 45, 50, 60)
PRE_ROUNDS = 20
ACCEPT = {'min_samples': 100, 'min_positives': 30, 'prevalence_range': [0.002, 0.9]}
DEFAULTS = {
    'data_sha256': '188cb127d2eab5328a354d2f287cb048595773f066fe4e99546548ed7bb4e341',
    'labels_sha256': 'fcae895e9769a413d2ebb3a04c767f7b0b267e4991fe93691b4c78998bb38dcf',
    'torch': '2.14.0+cpu', 'numpy': '2.5.2', 'python': '3.13.14',
}
EXPECTED_ARGS = {
    'rounds': 60, 'local_epochs': 3, 'batch_size': 128, 'lr': 0.001, 'mode': 'standard', 'optimizer': 'adam',
    'momentum': 0.0, 'freeze_round': 20, 'frozen_threshold': None, 'log_corrections': True, 'heldout_eval': True,
    'count_drift_sigma': 0.0, 'jensen_scale': 1.0, 'prior_correct': 'none', 'save_round_arrays': True,
    'no_test': True, 'legacy_rng': False,
}
ARG_IGNORE = {'out_root', 'schedule_file'}
V8_FILES = ['history.csv', 'summary.json', 'round_probs.npz', 'labels_and_split.npz', 'client_round_stats.csv',
            'round_calibration.csv'] + [f'ckpt_r{r}.pt' for r in CKPT_ROUNDS]
ALLOWED_NPZ = {'round_probs.npz': {'probs_eval', 'probs_fit', 'rounds'},
               'labels_and_split.npz': {'y_val', 'fit_idx', 'ev_idx', 'heldout'}}


class Checker:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, detail=''):
        self.rows.append((bool(ok), name, str(detail)))
        return bool(ok)

    @property
    def n_fail(self):
        return sum(1 for ok, _, _ in self.rows if not ok)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def top_absent(rates, k=K_ABSENT):
    """Clients with the k highest prevalence; stable sort, ties to the lower client index."""
    return sorted(np.argsort(-np.asarray(rates, dtype=np.float64), kind='stable')[:k].tolist())


def boundary_gap(rates, k=K_ABSENT):
    r = np.sort(np.asarray(rates, dtype=np.float64))[::-1]
    return float(r[k - 1] - r[k])


def resolve(project_root, rel):
    return Path(project_root).joinpath(*PureWindowsPath(str(rel)).parts)


def read_y_train(data_file):
    """Reads ONLY the key y_train (lazy npz: other arrays are never decoded)."""
    with np.load(data_file, allow_pickle=False) as d:
        return np.asarray(d['y_train']).astype(np.int64).reshape(-1)


# ----------------------------------------------------------------------------- pre-run (G-C1)
def load_expected(path):
    out = {}
    if not path:
        return out
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out[(float(r['alpha']), int(r['seed']))] = {
                'attempt': int(r['accepted_at_attempt']),
                'absent': sorted(int(x) for x in r['absent_clients'].replace('[', '').replace(']', '').split(',') if x.strip())}
    return out


def verify_pre(alpha, seed, a, y, chk):
    tag = f'a{alpha:g} seed {seed}'
    d = Path(a.partition_root) / f'a{alpha:g}'
    part = d / f'brfss_client_partitions_seed{seed}.npz'
    info = d / f'partition_info_seed{seed}.json'
    sched = d / f'schedule_seed{seed}_highest_prevalence_k{K_ABSENT}_r{OUT_START}-{OUT_END}.json'
    if not all(chk(f'{tag}: {p.name} exists', p.exists()) for p in (part, info, sched)):
        return
    with np.load(part, allow_pickle=False) as z:
        keys = sorted(z.files)
        chk(f'{tag}: partition keys are exactly client_0..{N_CLIENTS - 1}_indices',
            keys == sorted(f'client_{i}_indices' for i in range(N_CLIENTS)), str(keys))
        if keys != sorted(f'client_{i}_indices' for i in range(N_CLIENTS)):
            return
        clients = [z[f'client_{i}_indices'].astype(np.int64) for i in range(N_CLIENTS)]
    allidx = np.concatenate(clients)
    chk(f'{tag}: partition covers every training row exactly once',
        len(allidx) == len(y) and np.array_equal(np.sort(allidx), np.arange(len(y))))
    if not (len(allidx) == len(y) and np.array_equal(np.sort(allidx), np.arange(len(y)))):
        return
    n = np.array([len(c) for c in clients])
    pos = np.array([int(y[c].sum()) for c in clients])
    prev = pos / n
    chk(f'{tag}: every client >= {ACCEPT["min_samples"]} rows', n.min() >= ACCEPT['min_samples'], str(n.min()))
    chk(f'{tag}: every client >= {ACCEPT["min_positives"]} positives', pos.min() >= ACCEPT['min_positives'], str(pos.min()))
    chk(f'{tag}: prevalence within {ACCEPT["prevalence_range"]}',
        prev.min() >= ACCEPT['prevalence_range'][0] and prev.max() <= ACCEPT['prevalence_range'][1],
        f'{prev.min():.4f}-{prev.max():.4f}')
    absent = top_absent(prev)
    chk(f'{tag}: no prevalence tie at the 4th/5th boundary', boundary_gap(prev) > 1e-9, f'gap {boundary_gap(prev):.3e}')
    meta = json.loads(info.read_text(encoding='utf-8'))
    chk(f'{tag}: info alpha/seed match', math.isclose(meta['alpha'], alpha) and int(meta['seed']) == seed)
    chk(f'{tag}: info constraints equal the pre-declared limits', meta.get('constraints') == ACCEPT, str(meta.get('constraints')))
    chk(f'{tag}: info failed_clients equals top-4 prevalence', sorted(meta['failed_clients']) == absent,
        f'{meta["failed_clients"]} vs {absent}')
    chk(f'{tag}: info client_sizes equal the partition', list(meta['client_sizes']) == n.tolist())
    sch = {int(r): sorted(int(c) for c in v) for r, v in json.loads(sched.read_text(encoding='utf-8')).items()}
    chk(f'{tag}: schedule defines exactly rounds {OUT_START}-{OUT_END}', sorted(sch) == list(range(OUT_START, OUT_END + 1)))
    comp = [c for c in range(N_CLIENTS) if c not in absent]
    chk(f'{tag}: schedule lists the complement of the absent set in every round', all(v == comp for v in sch.values()),
        f'expected {comp}')
    exp = a.expected.get((float(alpha), seed))
    if a.expected:
        chk(f'{tag}: present in the predicted table', exp is not None)
    if exp is not None:
        chk(f'{tag}: accepted_at_attempt equals prediction', int(meta['accepted_at_attempt']) == exp['attempt'],
            f'{meta["accepted_at_attempt"]} vs {exp["attempt"]}')
        chk(f'{tag}: absent clients equal prediction', absent == exp['absent'], f'{absent} vs {exp["absent"]}')


def cmd_pre(a):
    chk = Checker()
    data_file = Path(a.data_file)
    chk('data file exists', data_file.exists())
    if data_file.exists():
        chk('data_sha256 equals the frozen value', sha256(data_file) == a.expect_data_sha, sha256(data_file))
        y = read_y_train(data_file)
        for al in a.alphas:
            for sd in a.seeds:
                verify_pre(float(al), int(sd), a, y, chk)
    return chk


# ----------------------------------------------------------------------------- post-run (G-C3)
def read_csv_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float('nan')


def same_num(x, y):
    return (math.isnan(x) and math.isnan(y)) or x == y


def verify_cfg(arm, cfg, seed, a, chk, tag):
    A = cfg.get('args', {})
    for k, v in EXPECTED_ARGS.items():
        chk(f'{tag} {arm}: arg {k} == {v!r}', A.get(k) == v, repr(A.get(k)))
    chk(f'{tag} {arm}: arg seed == {seed}', A.get('seed') == seed, repr(A.get('seed')))
    chk(f'{tag} {arm}: data_sha256 frozen', cfg.get('data_sha256') == a.expect_data_sha)
    chk(f'{tag} {arm}: torch version', cfg.get('torch') == a.expect_torch, str(cfg.get('torch')))
    chk(f'{tag} {arm}: numpy version', cfg.get('numpy') == a.expect_numpy, str(cfg.get('numpy')))
    chk(f'{tag} {arm}: python version', cfg.get('python') == a.expect_python, str(cfg.get('python')))
    chk(f'{tag} {arm}: test_data_loaded is False', cfg.get('test_data_loaded') is False)
    chk(f'{tag} {arm}: script is run_fedavg_control_v8.py', cfg.get('script') == 'run_fedavg_control_v8.py', str(cfg.get('script')))


def verify_npz(arm, root, tag, chk):
    mode = Path(root) / 'standard'
    out = {}
    for fn, allowed in ALLOWED_NPZ.items():
        with np.load(mode / fn, allow_pickle=False) as z:
            files = set(z.files)
            chk(f'{tag} {arm}: {fn} keys are exactly the allowed set', files == allowed, str(sorted(files)))
            chk(f'{tag} {arm}: {fn} has no test key', not any('test' in k.lower() for k in files))
            out[fn] = {k: z[k] for k in files & allowed}
    return out


def verify_pair(alpha, seed, a, chk):
    tag = f'a{alpha:g} seed {seed}'
    o = Path(a.outage_root) / f'a{alpha:g}' / f'seed_{seed}'
    c = Path(a.control_root) / f'a{alpha:g}' / f'seed_{seed}'
    cfgs, hist, arrs = {}, {}, {}
    for arm, root in (('outage', o), ('control', c)):
        ok = chk(f'{tag} {arm}: config.json exists', (root / 'config.json').exists())
        for fn in V8_FILES:
            ok &= chk(f'{tag} {arm}: {fn} exists', (root / 'standard' / fn).exists())
        if not ok:
            return
        cfgs[arm] = json.loads((root / 'config.json').read_text(encoding='utf-8'))
        verify_cfg(arm, cfgs[arm], seed, a, chk, tag)
        hist[arm] = read_csv_rows(root / 'standard' / 'history.csv')
        arrs[arm] = verify_npz(arm, root, tag, chk)
    co, cc = cfgs['outage'], cfgs['control']
    for k in ('data_sha256', 'partition_sha256', 'client_sizes', 'client_positive_rate', 'partition_file'):
        chk(f'{tag}: config {k} identical across arms', co.get(k) == cc.get(k))
    ao = {k: v for k, v in co['args'].items() if k not in ARG_IGNORE}
    ac = {k: v for k, v in cc['args'].items() if k not in ARG_IGNORE}
    diff = sorted(k for k in set(ao) | set(ac) if ao.get(k) != ac.get(k))
    chk(f'{tag}: all arguments identical across arms except out_root and schedule_file', not diff, str(diff))
    # schedule
    chk(f'{tag} control: no schedule file and no schedule hash', cc['args'].get('schedule_file') is None
        and cc.get('schedule_sha256') is None)
    sf = co['args'].get('schedule_file')
    chk(f'{tag} outage: has a schedule file and hash', bool(sf) and bool(co.get('schedule_sha256')))
    rates = co['client_positive_rate']
    absent = top_absent(rates)
    chk(f'{tag}: no prevalence tie at the 4th/5th boundary', boundary_gap(rates) > 1e-9, f'{boundary_gap(rates):.3e}')
    comp = [k for k in range(N_CLIENTS) if k not in absent]
    if sf:
        sp = resolve(a.project_root, sf)
        if chk(f'{tag} outage: schedule file readable', sp.exists(), str(sp)):
            chk(f'{tag} outage: schedule sha256 equals config', sha256(sp) == co.get('schedule_sha256'))
            sch = {int(r): sorted(int(x) for x in v) for r, v in json.loads(sp.read_text(encoding='utf-8')).items()}
            chk(f'{tag} outage: schedule defines exactly rounds {OUT_START}-{OUT_END}',
                sorted(sch) == list(range(OUT_START, OUT_END + 1)))
            chk(f'{tag} outage: schedule absent set equals top-4 training prevalence',
                all(v == comp for v in sch.values()), f'expected present {comp}')
    # histories
    ho, hc = hist['outage'], hist['control']
    chk(f'{tag}: both histories have {ROUNDS} rounds', len(ho) == len(hc) == ROUNDS, f'{len(ho)}/{len(hc)}')
    if len(ho) == len(hc) == ROUNDS:
        chk(f'{tag}: history columns identical across arms', list(ho[0]) == list(hc[0]))
        worst = 0.0
        exact = True
        for r in range(PRE_ROUNDS):
            for col in ho[0]:
                if col == 'seconds' or col == 'available_clients':
                    continue
                x, y = fnum(ho[r][col]), fnum(hc[r][col])
                if not same_num(x, y):
                    exact = False
                    worst = max(worst, abs(x - y)) if not (math.isnan(x) or math.isnan(y)) else worst
        chk(f'{tag}: rounds 1-{PRE_ROUNDS} identical in every history column (except seconds)', exact, f'max diff {worst:.3e}')
        want_c = ' '.join(map(str, range(N_CLIENTS)))
        want_o = ' '.join(map(str, comp))
        okc = all(h['available_clients'] == want_c for h in hc)
        chk(f'{tag} control: every client available in every round', okc)
        oko = all(h['available_clients'] == (want_o if OUT_START <= int(h['round']) <= OUT_END else want_c) for h in ho)
        chk(f'{tag} outage: available clients follow the schedule in every round', oko)
        chk(f'{tag}: rounds numbered 1..{ROUNDS} in order', [int(h['round']) for h in ho] == list(range(1, ROUNDS + 1))
            and [int(h['round']) for h in hc] == list(range(1, ROUNDS + 1)))
    # arrays
    lo, lc = arrs['outage']['labels_and_split.npz'], arrs['control']['labels_and_split.npz']
    for arm, root in (('outage', o), ('control', c)):
        chk(f'{tag} {arm}: labels_and_split sha256 equals the frozen split',
            sha256(root / 'standard' / 'labels_and_split.npz') == a.expect_labels_sha)
    chk(f'{tag}: y_val, fit_idx, ev_idx identical across arms',
        all(np.array_equal(lo[k], lc[k]) for k in ('y_val', 'fit_idx', 'ev_idx')))
    fit_idx, ev_idx, y_val = lc['fit_idx'], lc['ev_idx'], lc['y_val']
    chk(f'{tag}: FIT and EVAL disjoint and together cover the validation rows',
        len(np.intersect1d(fit_idx, ev_idx)) == 0 and np.array_equal(np.sort(np.concatenate([fit_idx, ev_idx])),
                                                                     np.arange(len(y_val))))
    for arm in ('outage', 'control'):
        rp = arrs[arm]['round_probs.npz']
        pe, pf = rp['probs_eval'], rp['probs_fit']
        chk(f'{tag} {arm}: round_probs shapes', pe.shape == (ROUNDS, len(ev_idx)) and pf.shape == (ROUNDS, len(fit_idx)),
            f'{pe.shape} {pf.shape}')
        chk(f'{tag} {arm}: probabilities finite and in [0,1]', bool(np.isfinite(pe).all() and np.isfinite(pf).all()
                                                               and pe.min() >= 0 and pe.max() <= 1
                                                               and pf.min() >= 0 and pf.max() <= 1))
        chk(f'{tag} {arm}: rounds array is 1..{ROUNDS}', np.array_equal(rp['rounds'], np.arange(1, ROUNDS + 1)))
    po, pc_ = arrs['outage']['round_probs.npz'], arrs['control']['round_probs.npz']
    chk(f'{tag}: saved probabilities identical across arms in rounds 1-{PRE_ROUNDS}',
        np.array_equal(po['probs_eval'][:PRE_ROUNDS], pc_['probs_eval'][:PRE_ROUNDS])
        and np.array_equal(po['probs_fit'][:PRE_ROUNDS], pc_['probs_fit'][:PRE_ROUNDS]))
    # ECE consistency and client stats
    for arm, root, hh in (('outage', o, ho), ('control', c, hc)):
        rc = read_csv_rows(root / 'standard' / 'round_calibration.csv')
        by = {int(r['round']): fnum(r['eval_ece']) for r in rc}
        d = [abs(by[int(h['round'])] - fnum(h['pcr_ece'])) for h in hh if int(h['round']) in by]
        chk(f'{tag} {arm}: round_calibration eval_ece equals history pcr_ece', len(d) == ROUNDS and max(d) < 1e-9,
            f'n {len(d)} max {max(d) if d else "na"}')
        cs = read_csv_rows(root / 'standard' / 'client_round_stats.csv')
        chk(f'{tag} {arm}: client_round_stats has rounds x clients rows', len(cs) == ROUNDS * N_CLIENTS, str(len(cs)))
        if arm == 'outage' and sf and len(cs) == ROUNDS * N_CLIENTS:
            bad = [r for r in cs if int(r['available']) != (0 if (OUT_START <= int(r['round']) <= OUT_END
                                                                   and int(r['client']) in absent) else 1)]
            chk(f'{tag} outage: client_round_stats availability flags follow the schedule', not bad, str(len(bad)))


def cmd_pairs(a):
    chk = Checker()
    for al in a.alphas:
        for sd in a.seeds:
            verify_pair(float(al), int(sd), a, chk)
    return chk


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('pre', 'pairs'):
        s = sub.add_parser(name)
        s.add_argument('--alphas', nargs='+', required=True)
        s.add_argument('--seeds', nargs='+', required=True, type=int)
        s.add_argument('--report', default=None)
        s.add_argument('--expect-data-sha', default=DEFAULTS['data_sha256'])
        if name == 'pre':
            s.add_argument('--partition-root', required=True)
            s.add_argument('--data-file', required=True)
            s.add_argument('--expected-table', default=None, help='CSV alpha,seed,accepted_at_attempt,absent_clients')
        else:
            s.add_argument('--outage-root', required=True)
            s.add_argument('--control-root', required=True)
            s.add_argument('--project-root', required=True)
            s.add_argument('--expect-labels-sha', default=DEFAULTS['labels_sha256'])
            s.add_argument('--expect-torch', default=DEFAULTS['torch'])
            s.add_argument('--expect-numpy', default=DEFAULTS['numpy'])
            s.add_argument('--expect-python', default=DEFAULTS['python'])
    a = p.parse_args(argv)
    if a.report and Path(a.report).exists():
        sys.exit(f'refusing to overwrite {a.report}')
    if a.cmd == 'pre':
        a.expected = load_expected(a.expected_table)
    chk = cmd_pre(a) if a.cmd == 'pre' else cmd_pairs(a)
    lines = [f'{"PASS" if ok else "FAIL"}  {name} {detail}'.rstrip() for ok, name, detail in chk.rows]
    lines.append('')
    lines.append(f'script_sha256 {sha256(__file__)}')
    lines.append(f'command {a.cmd}; alphas {a.alphas}; seeds {a.seeds}')
    lines.append(f'{len(chk.rows)} checks, {chk.n_fail} failed. ALL PASSED: {chk.n_fail == 0}')
    text = '\n'.join(lines)
    print(text)
    if a.report:
        with open(a.report, 'x', encoding='utf-8') as f:
            f.write(text + '\n')
    return 0 if chk.n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
