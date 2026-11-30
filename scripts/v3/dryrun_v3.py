"""Protocol v3.1 Section 8 step 1: pre-freeze DRY RUN of the batch, analysis, Holm and record scripts, end to end, on
small synthetic data in a scratch folder outside the project (and outside results_v3/). Trains no model; never reads E,
EVAL, the validation split or the test split of the real data (the only real files read are the v3 scripts, model.py
and make_alpha_partitions.py for hashing/partitioning, and protocol_v3.1_FINAL.md / clarification_log.md, which are
copied into the synthetic tree).

  python -I dryrun_v3.py run <scratch>        build two synthetic worlds and run every step:
      world 'normal'      : all fits succeed -> H5 and H6 evaluated; Q and N re-computed independently
      world 'fir_failure' : the calibration logits of run a0.5/seed312 are pushed to +60, so FIR has no root in [-5, 5]
                            in all 20 rounds -> H6 must be 'not evaluable', descriptives must exclude that run
      plus refusal gates: tampered outage-schedule file before launch, second batch / analysis / record / Holm call.
  python -I dryrun_v3.py fake-train --alpha A --seed S --root ROOT
      stand-in for train_C1.py used by run_C1_batch.py --dry-run: writes round_logits.npz, round_train_loss.csv and
      config.json in train_C1.py's format with synthetic logits (rounds 41-60), marked dry_run_stub = true.
"""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REAL_ROOT = HERE.parent
SCAFFOLD = REAL_ROOT.parents[1]
PROTOCOL = 'protocol_v3.1_FINAL.md'
SEEDS = list(range(302, 493, 10))
ALPHAS = ['0.2', '0.5', '1']
N_TR, N_VAL, N_E = 60000, 4000, 8000
INJECT = 'a0.5/seed312'
IST = timezone(timedelta(hours=5, minutes=30))
RESULTS = []


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


def ok(cond, msg):
    RESULTS.append((bool(cond), msg))
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)


# ------------------------------------------------------------------------------------------- synthetic world
def ev_index_independent(y_val):                 # the v1 EVAL rule, re-implemented here (rng 20251014)
    rs = np.random.default_rng(20251014)
    ei = []
    for cls in (0, 1):
        ix = np.flatnonzero(y_val.astype(int) == cls)
        rs.shuffle(ix)
        ei.append(ix[len(ix) // 2:])
    return np.sort(np.concatenate(ei))


def build_world(root, inject):
    g = np.random.default_rng(20261127)
    w = g.normal(0.0, 0.35, 38)
    mk = lambda n, shift: (lambda X: (X, (g.random(n) < sig(X @ w - 1.75 + shift)).astype(np.float32)))(
        g.normal(0.0, 1.0, (n, 38)).astype(np.float32))
    X_tr, y_tr = mk(N_TR, 0.0)
    X_v, y_v = mk(N_VAL, 0.0)
    X_E, y_E = mk(N_E, -0.08)
    (root / 'results_validation').mkdir(parents=True)
    np.savez_compressed(root / 'results_validation' / 'brfss_processed.npz', X_train=X_tr, y_train=y_tr, X_val=X_v, y_val=y_v)
    (root / 'results_v2' / 'data').mkdir(parents=True)
    np.savez_compressed(root / 'results_v2' / 'data' / 'E_2023_processed.npz', X_E=X_E, y_E=y_E)
    sp = root / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard'
    sp.mkdir(parents=True)
    np.savez_compressed(sp / 'labels_and_split.npz', ev_idx=ev_index_independent(y_v))
    shutil.copyfile(REAL_ROOT / PROTOCOL, root / PROTOCOL)
    shutil.copyfile(REAL_ROOT / 'clarification_log.md', root / 'clarification_log.md')
    (root / 'v3_freeze_record.json').write_text(json.dumps(
        {'dry_run': True, 'protocol_file': PROTOCOL, 'sha256': sha256(root / PROTOCOL),
         'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), 'note': 'SYNTHETIC DRY-RUN FREEZE RECORD'}))
    (root / 'dry_run_manifest.json').write_text(json.dumps(
        {'N_E': N_E, 'POS_E': int(y_E.sum()), 'N_VAL': N_VAL, 'N_TRAIN': N_TR, 'w': w.tolist(), 'inject': inject}))


# ------------------------------------------------------------------------------------------- stub "training"
def fake_train(alpha, seed, root):
    root = Path(root).resolve()
    man = json.loads((root / 'dry_run_manifest.json').read_text())
    part_root = root / 'results_v3' / 'partitions'
    pfile = part_root / 'dirichlet' / f'a{float(alpha):g}' / f'brfss_client_partitions_seed{seed}.npz'
    hfile = part_root / 'holdout' / f'a{alpha}' / f'holdout_seed{seed}.npz'
    data, efile = root / 'results_validation' / 'brfss_processed.npz', root / 'results_v2' / 'data' / 'E_2023_processed.npz'
    run_dir = root / 'results_v3' / 'C1' / 'runs' / f'a{alpha}' / f'seed_{seed}'
    if run_dir.exists():
        print('REFUSED: run dir exists'); return 2
    files = {'train_C1.py': HERE / 'train_C1.py', 'model.py': SCAFFOLD / 'src' / 'model.py', 'brfss_processed.npz': data,
             'partition': pfile, 'holdout': hfile, 'E_2023_processed.npz': efile}
    h0 = {k: sha256(p) for k, p in files.items()}
    with np.load(data) as d:
        X_tr, y_tr, X_v = d['X_train'], d['y_train'], d['X_val']
    with np.load(efile) as d:
        X_E = d['X_E']
    with np.load(hfile) as d:
        tr = [d[f'client_{c}_train_indices'] for c in range(10)]
        cal = [d[f'client_{c}_cal_indices'] for c in range(10)]
    with np.load(pfile) as d:
        clients = [d[f'client_{c}_indices'] for c in range(10)]
    w = np.array(man['w'])
    cal_index, train_index = np.concatenate(cal), np.concatenate(tr)
    g = np.random.default_rng([seed, ALPHAS.index(alpha)])
    bias = -0.12 - 0.15 * (2 - ALPHAS.index(alpha)) + 0.04 * g.normal()
    L = {k: [] for k in ('cal', 'train', 'val', 'E')}
    for _ in range(41, 61):
        b = bias + 0.01 * g.normal()
        for k, X in (('cal', X_tr[cal_index]), ('train', X_tr[train_index]), ('val', X_v), ('E', X_E)):
            L[k].append((X @ w - 1.75 + b + 0.05 * g.normal(size=len(X))).astype(np.float32))
    if man['inject'] == f'a{alpha}/seed{seed}':
        L['cal'] = [z + np.float32(60.0) for z in L['cal']]      # FIR: no root in [-5, 5] -> failed fit
    tmp = run_dir.with_name(run_dir.name + '.partial')
    tmp.mkdir(parents=True)
    np.savez_compressed(tmp / 'round_logits.npz', logits_cal=np.stack(L['cal']), logits_train=np.stack(L['train']),
                        logits_val=np.stack(L['val']), logits_E=np.stack(L['E']), rounds=np.arange(41, 61),
                        cal_index=cal_index, train_index=train_index,
                        cal_offsets=np.cumsum([0] + [len(c) for c in cal]), train_offsets=np.cumsum([0] + [len(t) for t in tr]))
    with open(tmp / 'round_train_loss.csv', 'x', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['round', 'mean_client_loss', 'seconds'])
        wr.writerows([[r, 'nan', 0.0] for r in range(1, 61)])
    h1 = {k: sha256(p) for k, p in files.items()}
    cfg = {'dry_run_stub': True, 'block': 'C1', 'protocol': 'v3', 'smoke_test': False, 'rounds': 60, 'saved_rounds': [41, 60],
           'input_files': {k: str(p) for k, p in files.items()}, 'sha256_start': h0, 'sha256_end': h1,
           'inputs_unchanged': h0 == h1, 'client_sizes': [len(c) for c in clients],
           'client_positives': [int(y_tr[c].sum()) for c in clients],
           'train_portion_sizes': [len(t) for t in tr], 'train_portion_positives': [int(y_tr[t].sum()) for t in tr],
           'cal_sizes': [len(c) for c in cal], 'cal_positives': [int(y_tr[c].sum()) for c in cal],
           'n_val': len(X_v), 'n_E': len(X_E), 'test_data_loaded': False, 'val_labels_loaded': False,
           'E_labels_loaded': False, 'val_and_E_loaded': True, 'torch_threads': 1}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=1))
    tmp.rename(run_dir)
    print(f'DRY-RUN STUB a{alpha} seed {seed}: synthetic logits written -> {run_dir}')
    return 0


# ------------------------------------------------------------------------------------------- orchestration
def step(world_dir, name, args, expect=0, must_contain=None):
    log = world_dir / 'logs' / f'{name}.log'
    r = subprocess.run([sys.executable, '-I', *map(str, args)], capture_output=True, text=True)
    log.write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    good = r.returncode == expect and (must_contain is None or must_contain in r.stdout)
    ok(good, f'{world_dir.name}: {name} -> exit {r.returncode} (expected {expect})'
             + (f', output contains "{must_contain}"' if must_contain else ''))
    if not good:
        print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def independent_QN(root):
    """Q and N per seed on E, recomputed with independent code (scipy brentq FIR; direct g_a formula)."""
    from scipy.optimize import brentq
    with np.load(root / 'results_validation' / 'brfss_processed.npz') as d:
        y_tr = d['y_train'].astype(np.float64)
    with np.load(root / 'results_v2' / 'data' / 'E_2023_processed.npz') as d:
        y_E = d['y_E'].astype(np.float64)
    out = {}
    for s in SEEDS:
        q, n = [], []
        for a in ALPHAS:
            with np.load(root / 'results_v3' / 'partitions' / 'holdout' / f'a{a}' / f'holdout_seed{s}.npz') as h:
                tr = [h[f'client_{c}_train_indices'] for c in range(10)]
            nk = np.array([len(t) for t in tr], float)
            pk = np.clip(np.array([y_tr[t].sum() for t in tr]) / nk, 1e-6, 1 - 1e-6)
            pi = (nk * pk).sum() / nk.sum()
            dla = -(((nk / nk.sum()) * np.log(pk / (1 - pk))).sum() - np.log(pi / (1 - pi)))
            with np.load(root / 'results_v3' / 'C1' / 'runs' / f'a{a}' / f'seed_{s}' / 'round_logits.npz') as z:
                zc, ci, zE = z['logits_cal'].astype(np.float64), z['cal_index'], z['logits_E'].astype(np.float64)
            yc = y_tr[ci]
            cq, cn = [], []
            for r in range(20):
                dfir = brentq(lambda d: sig(zc[r] + d).mean() - yc.mean(), -5, 5, xtol=1e-14)
                raw = abs(sig(zE[r]).mean() - y_E.mean())
                la = abs(sig(zE[r] + dla).mean() - y_E.mean())
                fir = abs(sig(zE[r] + dfir).mean() - y_E.mean())
                cq.append(la - raw)
                cn.append(la - fir)
            q.append(np.mean(cq)); n.append(np.mean(cn))
        out[s] = (float(np.mean(q)), float(np.mean(n)))
    return out


def run_world(scratch, world):
    wd = scratch / world
    root = wd / 'brfss_2025'
    (wd / 'logs').mkdir(parents=True)
    build_world(root, INJECT if world == 'fir_failure' else None)
    V3 = HERE
    step(wd, '01_make_v3_partitions', [V3 / 'make_v3_partitions.py', '--dry-run', root])
    step(wd, '02_write_prelaunch_C1', [V3 / 'write_prelaunch_C1.py', '--dry-run', root])
    if world == 'fir_failure':                    # gate: a changed (unused) outage-schedule file must stop the launch
        sched = root / 'results_v3' / 'partitions' / 'dirichlet' / 'a1' / 'schedule_seed492_highest_prevalence_k4_r21-40.json'
        orig = sched.read_bytes()
        sched.write_bytes(orig + b' ')
        step(wd, '03_batch_refused_tampered_schedule', [V3 / 'run_C1_batch.py', '--dry-run', root], expect=3,
             must_contain='input schedule a1/seed492 differs')
        sched.write_bytes(orig)
        ok(sha256(sched) == json.loads((root / 'results_v3' / 'C1' / 'C1_prelaunch_record.json').read_text())
           ['inputs']['schedule a1/seed492'], f'{world}: schedule file restored to its recorded hash')
    step(wd, '04_run_C1_batch', [V3 / 'run_C1_batch.py', '--dry-run', root])
    step(wd, '05_batch_second_call', [V3 / 'run_C1_batch.py', '--dry-run', root], expect=2, must_contain='REFUSED')
    r = step(wd, '06_analyze_C1', [V3 / 'analyze_C1.py', '--dry-run', root])
    (root / 'results_v3' / 'C1' / 'analyze_C1_console.log').write_text(r.stdout, encoding='utf-8')
    step(wd, '07_analyze_second_call', [V3 / 'analyze_C1.py', '--dry-run', root], expect=2, must_contain='REFUSED')
    step(wd, '08_write_outputs_record', [V3 / 'write_C1_outputs_record.py', '--dry-run', root])
    step(wd, '09_outputs_record_second_call', [V3 / 'write_C1_outputs_record.py', '--dry-run', root], expect=2)
    step(wd, '10_holm_v3', [V3 / 'holm_v3.py', '--dry-run', root])
    step(wd, '11_holm_second_call', [V3 / 'holm_v3.py', '--dry-run', root], expect=2, must_contain='REFUSED')

    C1 = root / 'results_v3' / 'C1'
    log = json.loads((C1 / 'run_log.json').read_text())
    ok(log['n_runs'] == 60 and log['all_exit_zero'] and log['all_script_unchanged'] and log['inputs_unchanged']
       and log['dry_run'] and log['ac_power_throughout'] and log['keep_awake_set'],
       f'{world}: run_log - 60 runs exit 0, scripts and inputs unchanged, AC power throughout, sleep blocked, dry_run')
    prec = json.loads((root / 'results_v3' / 'partitions' / 'partition_record.json').read_text())
    pre = json.loads((C1 / 'C1_prelaunch_record.json').read_text())
    ok(all(pre['inputs'][f'{k} a{a}/seed{s}'] == prec['cells'][f'a{a}/seed{s}'][f'{k}_sha256']
           for a in ALPHAS for s in SEEDS for k in ('schedule', 'partition_info'))
       and all(not c['schedule_used'] for c in prec['cells'].values()),
       f'{world}: 60 outage-schedule and 60 partition-info files hashed in record and pre-launch record, marked unused')
    dec = json.loads((C1 / 'analysis' / 'C1_H5_H6_and_decision.json').read_text())
    holm = json.loads((C1 / 'holm' / 'holm_v3_results.json').read_text())
    orec = json.loads((C1 / 'C1_analysis_outputs_record.json').read_text())
    ok(all(sha256(C1 / k) == v for k, v in orec['outputs_sha256'].items()) and len(orec['outputs_sha256']) >= 7,
       f'{world}: outputs record hashes {len(orec["outputs_sha256"])} files, all match')
    p5 = dec['H5_primary_E']['signflip_p']
    if world == 'normal':
        ind = independent_QN(root)
        per_seed = {int(r['seed']): r for r in csv.DictReader(open(C1 / 'analysis' / 'C1_per_seed.csv'))}
        dq = max(abs(float(per_seed[s]['E_Q']) - ind[s][0]) for s in SEEDS)
        dn = max(abs(float(per_seed[s]['E_N']) - ind[s][1]) for s in SEEDS)
        ok(dq < 1e-12 and dn < 1e-9, f'normal: Q and N per seed equal independent recomputation (max diff Q {dq:.1e}, N {dn:.1e})')
        h6 = dec['H6_primary_E']
        ok(h6['evaluable'] and dec['failed_fits']['n_failed_round_fits_by_method']['FIR'] == 0,
           'normal: no failed FIR fit; H6 evaluable')
        p6 = h6['signflip_p']
        exp5, exp6 = (min(1, 2 * p5), max(min(1, 2 * p5), p6)) if (p5, 0) <= (p6, 1) else (max(min(1, 2 * p6), p5), min(1, 2 * p6))
        ok(abs(holm['results']['H5']['p_holm'] - exp5) < 1e-15 and abs(holm['results']['H6']['p_holm'] - exp6) < 1e-15,
           f'normal: Holm-adjusted p values reproduce (H5 {holm["results"]["H5"]["p_holm"]:.3g}, H6 {holm["results"]["H6"]["p_holm"]:.3g})')
        aur = [r for r in csv.DictReader(open(C1 / 'analysis' / 'C1_results.csv'))
               if r['quantity'] == 'max_abs_auroc_diff_vs_RAW' and r['group'] == 'mean over alpha']
        ok(len(aur) == 14 and all(float(r['max']) < 1e-12 for r in aur),
           f'normal: AUROC checked for all 7 corrected methods on E and EVAL (max |diff| = {max(float(r["max"]) for r in aur):.1e})')
    else:
        h6 = dec['H6_primary_E']
        ff = dec['failed_fits']
        ok(h6['evaluable'] is False and h6['n_failed_FIR_fits'] == 20 and h6['n_runs_with_failed_FIR'] == 1
           and dec['sensitivity_EVAL']['H6']['evaluable'] is False,
           f'fir_failure: H6 not evaluable on E and EVAL with 20 failed FIR fits in 1 run ({ff["n_failed_round_fits_by_method"]})')
        ok(holm['results']['H6']['final_status'] == 'not met (not evaluable)'
           and holm['section7_rows']['H6'].startswith('H6 not met (not evaluable')
           and abs(holm['results']['H5']['p_holm'] - min(1, 2 * p5)) < 1e-15,
           f'fir_failure: Holm - H6 "{holm["section7_rows"]["H6"]}", H5 adjusted with H6 at p = 1')
        rows = list(csv.DictReader(open(C1 / 'analysis' / 'C1_results.csv')))
        pick = lambda g, m, q: next(r for r in rows if r['set'] == 'E' and r['group'] == g and r['method'] == m and r['quantity'] == q)
        r_all, r_a5, r_la = pick('mean over alpha', 'FIR', 'offset'), pick('alpha=0.5', 'FIR', 'offset'), pick('alpha=0.5', 'LA', 'offset')
        r_a2 = pick('alpha=0.2', 'FIR', 'offset')
        ok(r_all['n_runs_failed_fit'] == '1' and r_all['n'] == '19' and r_all['n_excluded'] == '1' and r_all['mean'] != 'nan'
           and r_a5['n'] == '19' and r_a5['n_excluded'] == '1' and r_a2['n'] == '20' and r_a2['n_excluded'] == '0'
           and r_la['n'] == '20' and r_la['n_runs_failed_fit'] == '0',
           'fir_failure: seed-level FIR row drops seed 312 (n = 19, 1 seed dropped); per-alpha rows use every run with a '
           'value (alpha=0.5: n = 19, alpha=0.2: n = 20); LA unaffected (n = 20)')
        per_run = {(r['alpha'], int(r['seed'])): r for r in csv.DictReader(open(C1 / 'analysis' / 'C1_per_run.csv'))}
        ok(per_run[('0.5', 312)]['n_failed_rounds_FIR'] == '20' and per_run[('0.5', 312)]['n_failed_rounds_FIR-5'] == '20'
           and sum(int(r['n_failed_rounds_FIR']) for r in per_run.values()) == 20,
           'fir_failure: per-run failed-fit counts (FIR, FIR-5) recorded for a0.5/seed312 only')
        ok(dec['H5_primary_E']['n'] == 20 and isinstance(p5, float), 'fir_failure: H5 (no fit) still evaluated on 20 seeds')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('scratch', type=Path)
    f = sub.add_parser('fake-train')
    f.add_argument('--alpha', required=True); f.add_argument('--seed', type=int, required=True)
    f.add_argument('--root', type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'fake-train':
        return fake_train(a.alpha, a.seed, a.root)
    scratch = a.scratch.resolve()
    if scratch.exists() or 'results_v3' in scratch.parts or REAL_ROOT in scratch.parents:
        print('REFUSED: scratch must be new and outside the project root'); return 2
    scratch.mkdir(parents=True)
    for world in ('normal', 'fir_failure'):
        run_world(scratch, world)
    n_fail = sum(not x for x, _ in RESULTS)
    print(f'\nDRY RUN SUMMARY: {len(RESULTS) - n_fail} PASS, {n_fail} FAIL')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
