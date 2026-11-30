"""Protocol v4 pre-freeze DRY RUN: every v4 script end to end on synthetic data in a scratch folder outside the project.
Trains no model; reads no real data (the only real files read are the v4 scripts, src/model.py (hashed and copied),
and protocol_v4.1_FINAL.md, clarification_log_v4.md and check_proposition.py, copied into the synthetic tree).

  python -I dryrun_v4.py run <scratch>
     world 'normal'       : synthetic raw survey-like data -> the v1 preprocessing pipeline (fitted here) -> 38
                            features; D2 partition, pre-launch, batch (stub), analysis, outputs record, Holm; D1 (dry
                            seeds), D3 (synthetic v3 C1 tree), D4 (synthetic v1 outage files), D5 (synthetic series),
                            each followed by its outputs record and a refused second call; independent re-computation
                            of the key numbers.
     world 'mmt_failure'  : as above for D2, with the training-portion logits of seed 512 pushed to +60 so MMT has no
                            root in [-5, 5] in all 20 rounds -> H8 'not evaluable', not met, p = 1 in Holm; plus a
                            tampered hold-out file that must stop the launch.
  python -I dryrun_v4.py fake-train --seed S --root ROOT
     stand-in for train_D2.py under run_D2_batch.py --dry-run: synthetic logits in train_D2.py's format.
"""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import importlib.util
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)
rc = core.rc
REAL_ROOT = HERE.parent
SCAFFOLD = REAL_ROOT.parents[1]
PROTOCOL = 'protocol_v4.1_FINAL.md'
D2_SEEDS = list(range(502, 693, 10))
V3_SEEDS = list(range(302, 493, 10))
ALPHAS = ['0.2', '0.5', '1']
N_TR, N_VAL, N_E = 20000, 4000, 8000
INJECT_SEED = 512
RESULTS = []
NUMERIC = ["_AGE80", "_BMI5", "PHYSHLTH", "MENTHLTH"]
CATEGORICAL = ["SEXVAR", "GENHLTH", "EXERANY2", "SMOKE100", "BPHIGH6", "TOLDHI3", "EDUCA", "INCOME3"]
CATS = {"SEXVAR": 2, "GENHLTH": 5, "EXERANY2": 2, "SMOKE100": 2, "BPHIGH6": 4, "TOLDHI3": 2, "EDUCA": 6, "INCOME3": 11}


def ok(cond, msg):
    RESULTS.append((bool(cond), msg))
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)


def sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


# ------------------------------------------------------------------------------------------- synthetic world
def raw_sample(g, n, year_shift=0.0):
    import pandas as pd
    age = np.where(g.random(n) < 0.08, 80, g.integers(18, 80, n))
    bmi = np.round(np.clip(g.normal(28.3, 6.0, n), 12.0, 90.0) * 100) / 100
    bmi[g.random(n) < 0.09] = np.nan
    df = pd.DataFrame({'_AGE80': age.astype(float), '_BMI5': bmi,
                       'PHYSHLTH': np.where(g.random(n) < 0.03, np.nan, g.integers(0, 31, n)).astype(float),
                       'MENTHLTH': np.where(g.random(n) < 0.03, np.nan, g.integers(0, 31, n)).astype(float)})
    for c, k in CATS.items():
        v = g.integers(1, k + 1, n).astype(object)
        if c == 'INCOME3':
            v[g.random(n) < 0.15] = np.nan
        df[c] = [str(int(x)) if x == x and x is not None else np.nan for x in v]
    inc = df['INCOME3'].astype(float).fillna(7).to_numpy()
    eta = -4.3 + 0.045 * (age - 18) + 0.07 * (np.nan_to_num(bmi, nan=27.4) - 28) + 0.25 * (df['SEXVAR'] == '1') \
        - 0.06 * (inc - 6) + 0.3 * (df['GENHLTH'].astype(int) - 3) + year_shift
    y = (g.random(n) < sig(eta)).astype(np.int64)
    return df, y


def fit_preprocessor(df):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    pre = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL)], sparse_threshold=0)
    pre.fit(df[NUMERIC + CATEGORICAL])
    return pre


def build_world(root, inject):
    import joblib
    from sklearn.linear_model import LogisticRegression
    g = np.random.default_rng(20261128)
    df_tr, y_tr = raw_sample(g, N_TR)
    df_v, y_v = raw_sample(g, N_VAL)
    df_E, y_E = raw_sample(g, N_E, year_shift=-0.07)
    pre = fit_preprocessor(df_tr)
    X = {k: np.asarray(pre.transform(d[NUMERIC + CATEGORICAL]), dtype=np.float32) for k, d in (('tr', df_tr), ('v', df_v), ('E', df_E))}
    assert X['tr'].shape[1] == 38, X['tr'].shape
    (root / 'results_validation').mkdir(parents=True)
    np.savez_compressed(root / 'results_validation' / 'brfss_processed.npz', X_train=X['tr'], y_train=y_tr,
                        X_val=X['v'], y_val=y_v)
    joblib.dump(pre, root / 'results_validation' / 'preprocessor.joblib')
    (root / 'results_validation' / 'metadata.json').write_text(json.dumps(
        {'numeric_features': NUMERIC, 'categorical_features': CATEGORICAL, 'input_dimension': 38,
         'feature_names': pre.get_feature_names_out().tolist()}))
    (root / 'results_v2' / 'data').mkdir(parents=True)
    np.savez_compressed(root / 'results_v2' / 'data' / 'E_2023_processed.npz', X_E=X['E'], y_E=y_E)
    sp = root / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard'
    sp.mkdir(parents=True)
    np.savez_compressed(sp / 'labels_and_split.npz', ev_idx=core.ev_index(y_v.astype(float)))
    (root / 'src').mkdir()
    shutil.copyfile(SCAFFOLD / 'src' / 'model.py', root / 'src' / 'model.py')
    shutil.copyfile(REAL_ROOT / PROTOCOL, root / PROTOCOL)
    shutil.copyfile(REAL_ROOT / 'clarification_log_v4.md', root / 'clarification_log_v4.md')
    shutil.copyfile(REAL_ROOT / 'check_proposition.py', root / 'check_proposition.py')
    lr = LogisticRegression(max_iter=2000).fit(X['tr'], y_tr)
    raw = {'age_tr': df_tr['_AGE80'].to_numpy(), 'bmi_tr': df_tr['_BMI5'].to_numpy(),
           'age_E': df_E['_AGE80'].to_numpy(), 'sex_E': df_E['SEXVAR'].astype(int).to_numpy(),
           'inc_E': df_E['INCOME3'].astype(float).to_numpy(), 'age_v': df_v['_AGE80'].to_numpy(),
           'bmi_v': df_v['_BMI5'].to_numpy()}
    np.savez(root.parent / 'raw_truth.npz', **raw)
    (root / 'dry_run_manifest.json').write_text(json.dumps(
        {'N_TRAIN': N_TR, 'N_VAL': N_VAL, 'N_E': N_E, 'w': lr.coef_[0].tolist(), 'b': float(lr.intercept_[0]),
         'inject_mmt_failure_seed': inject}))
    build_v3_tree(root, X, y_tr, lr)
    build_v1_tree(root)
    build_gr12(root)
    scripts = {k: core.sha256(HERE / k) for k in core.V4_SCRIPTS}
    (root / 'v4_freeze_record.json').write_text(json.dumps(
        {'dry_run': True, 'freeze_IST': core.now_ist(), 'protocol_file': PROTOCOL,
         'protocol_sha256': core.sha256(root / PROTOCOL), 'clarification_log_sha256': core.sha256(root / 'clarification_log_v4.md'),
         'check_proposition_sha256': core.sha256(root / 'check_proposition.py'),
         'scripts_sha256': scripts, 'note': 'SYNTHETIC DRY-RUN FREEZE RECORD'}, indent=1))


def build_v3_tree(root, X, y_tr, lr):
    """Synthetic results_v3/C1 (60 runs, rounds 41-60) and hold-outs, with the records analyze_D3 checks."""
    mp = core.load_module('make_v4_covariate_partition')
    w, b = lr.coef_[0], float(lr.intercept_[0])
    g = np.random.default_rng(3303)
    C1, parts = root / 'results_v3' / 'C1', root / 'results_v3' / 'partitions'
    ins = {'brfss_processed.npz': core.sha256(root / 'results_validation' / 'brfss_processed.npz'),
           'E_2023_processed.npz': core.sha256(root / 'results_v2' / 'data' / 'E_2023_processed.npz')}
    runs = []
    for al in ALPHAS:
        for s in V3_SEEDS:
            pr = g.dirichlet(np.full(10, float(al)), size=2)                  # label-skewed clients
            cl = np.empty(N_TR, dtype=np.int64)
            for cls in (0, 1):
                ix = np.flatnonzero(y_tr == cls)
                cl[ix] = g.choice(10, size=len(ix), p=pr[cls])
            clients = [np.flatnonzero(cl == k) for k in range(10)]
            if any(len(c) < 60 or y_tr[c].sum() < 5 for c in clients):
                clients = np.array_split(g.permutation(N_TR), 10)
            tr, cal, c5, c1 = mp.holdout_split(clients, y_tr, s, code={'0.2': 2, '0.5': 5, '1': 10}[al])
            hd = parts / 'holdout' / f'a{al}'
            hd.mkdir(parents=True, exist_ok=True)
            hf = hd / f'holdout_seed{s}.npz'
            np.savez_compressed(hf, **{f'client_{c}_{k}_indices': v[c] for c in range(10)
                                       for k, v in (('train', tr), ('cal', cal), ('cal5', c5), ('cal1', c1))})
            ins[f'holdout a{al}/seed{s}'] = core.sha256(hf)
            ci, ti = np.concatenate(cal), np.concatenate(tr)
            bias = -0.15 - 0.1 * ALPHAS.index(al) + 0.05 * g.normal()
            L = {k: [] for k in ('cal', 'train', 'val', 'E')}
            for _ in range(20):
                bb = bias + 0.01 * g.normal()
                for k, XX in (('cal', X['tr'][ci]), ('train', X['tr'][ti]), ('val', X['v']), ('E', X['E'])):
                    L[k].append((XX @ w + b + bb + 0.05 * g.normal(size=len(XX))).astype(np.float32))
            rd = C1 / 'runs' / f'a{al}' / f'seed_{s}'
            rd.mkdir(parents=True)
            np.savez_compressed(rd / 'round_logits.npz', logits_cal=np.stack(L['cal']), logits_train=np.stack(L['train']),
                                logits_val=np.stack(L['val']), logits_E=np.stack(L['E']), rounds=np.arange(41, 61),
                                cal_index=ci, train_index=ti, cal_offsets=np.cumsum([0] + [len(c) for c in cal]),
                                train_offsets=np.cumsum([0] + [len(t) for t in tr]))
            runs.append({'alpha': al, 'seed': s, 'exit_code': 0, 'inputs_unchanged': True})
    (C1 / 'run_log.json').write_text(json.dumps({'n_runs': 60, 'all_exit_zero': True, 'all_script_unchanged': True,
                                                 'inputs_unchanged': True, 'dry_run': True, 'runs': runs}))
    (C1 / 'C1_prelaunch_record.json').write_text(json.dumps({'dry_run': True, 'inputs': ins}))


def build_v1_tree(root):
    """Synthetic v1 outage files for D4: client_round_stats (3 arms), slope_scores (H, control), random4_per_cell."""
    g = np.random.default_rng(1101)
    ra = root / 'results_alpha'
    r4rows, truth = [], {}
    for al in ALPHAS:
        slope_rows = []
        for s in range(92, 163, 10):
            n = g.integers(400, 60000, 10)
            p = np.clip(g.beta(0.6, 2.0, 10), 0.01, 0.95)
            absent_H = sorted(np.argsort(-p)[:4].tolist())
            absent_R = sorted(g.choice(10, 4, replace=False).tolist())
            m = lambda S: float(((n[S] / n[S].sum()) * np.log(p[S] / (1 - p[S]))).sum())
            allc = list(range(10))
            dm = {a: m([k for k in allc if k not in ab]) - m(allc) for a, ab in (('H', absent_H), ('R', absent_R))}
            truth[(al, s)] = dm
            a1 = {'control': 0.3 + 0.02 * g.normal(size=60)}
            for arm in ('H', 'R'):
                x = a1['control'].copy()
                x[20:40] += -0.8 * dm[arm] + 0.01 * g.normal(size=20)
                a1[arm] = x
            for arm, ab in (('control', []), ('H', absent_H), ('R', absent_R)):
                d = ra / {'control': 'runs_v8_confirm_control', 'H': 'runs_v8_confirm_outage', 'R': 'runs_v8_random4'}[arm] \
                    / f'a{al}' / f'seed_{s}' / 'standard'
                d.mkdir(parents=True, exist_ok=True)
                with open(d / 'client_round_stats.csv', 'w', newline='') as f:
                    wr = csv.writer(f)
                    wr.writerow(['round', 'client', 'available', 'n', 'prevalence', 'mean_prob', 'mean_logit', 'mean_prob_minus_prev'])
                    for r in range(1, 61):
                        for k in range(10):
                            av = 0 if (21 <= r <= 40 and k in ab) else 1
                            wr.writerow([r, k, av, int(n[k]), repr(float(p[k])), 0.1, -2.0, 0.0])
            for arm, name in (('control', 'control'), ('H', 'outage')):
                for r in range(1, 61):
                    slope_rows.append({'alpha': al, 'arm': name, 'seed': s, 'round': r, 'variant': 'raw',
                                       'status_a1': 'ok', 'a1': repr(float(a1[arm][r - 1]))})
                    if r == 60:
                        slope_rows.append({'alpha': al, 'arm': name, 'seed': s, 'round': r, 'variant': 'TS',
                                           'status_a1': 'ok', 'a1': '9.9'})
            dR = float(np.mean(a1['R'][20:40] - a1['control'][20:40]))
            dH = float(np.mean(a1['H'][20:40] - a1['control'][20:40]))
            r4rows.append({'alpha': al, 'seed': s, 'absent_R': ' '.join(map(str, absent_R)),
                           'absent_H': ' '.join(map(str, absent_H)), 'D_R_intercept_a1_OUT': repr(dR),
                           'H_minus_R_intercept_a1_OUT': repr(dH - dR)})
        sd = ra / 'confirm_analysis' / f'slope_a{al}'
        sd.mkdir(parents=True)
        with open(sd / 'slope_scores.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(slope_rows[0]))
            wr.writeheader(); wr.writerows(slope_rows)
    d4 = root / 'gr4_random4_analysis_2026-10-31'
    d4.mkdir()
    with open(d4 / 'random4_per_cell.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(r4rows[0]))
        wr.writeheader(); wr.writerows(r4rows)
    (root.parent / 'd4_truth.json').write_text(json.dumps({f'{k[0]}/{k[1]}': v for k, v in truth.items()}))


def build_gr12(root):
    g = np.random.default_rng(1212)
    d = root / 'gr12_absolute_calibration_2026-11-01' / 'out'
    d.mkdir(parents=True)
    with open(d / 'per_cell_round_series.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['alpha', 'seed', 'round', 'citl_control', 'citl_H', 'citl_R', 'auroc_control', 'auroc_H', 'auroc_R'])
        for al in ALPHAS:
            for s in range(92, 163, 10):
                base = -0.05 + 0.01 * g.normal()
                for r in range(1, 61):
                    c = base + 0.002 * g.normal()
                    h = c - (0.034 if 21 <= r <= 40 else 0) + 0.001 * g.normal()
                    rr = c + (0.021 if 21 <= r <= 40 else 0) + 0.001 * g.normal()
                    wr.writerow([al, s, r, repr(c), repr(h), repr(rr), 0.81, 0.81, 0.81])


# ------------------------------------------------------------------------------------------- stub "training"
def fake_train(seed, root):
    P = core.project_paths(root)
    man = P['manifest']
    pfile, hfile = P['parts'] / 'covariate_partition.npz', P['parts'] / 'holdout' / f'holdout_seed{seed}.npz'
    run_dir = P['D2'] / 'runs' / f'seed_{seed}'
    if run_dir.exists():
        print('REFUSED: run dir exists'); return 2
    files = {'train_D2.py': HERE / 'train_D2.py', 'model.py': P['model'], 'brfss_processed.npz': P['data'],
             'partition': pfile, 'holdout': hfile, 'E_2023_processed.npz': P['E']}
    h0 = {k: core.sha256(p) for k, p in files.items()}
    with np.load(P['data']) as d:
        X_tr, y_tr, X_v = d['X_train'], d['y_train'], d['X_val']
    with np.load(P['E']) as d:
        X_E = d['X_E']
    with np.load(hfile) as d:
        tr = [d[f'client_{c}_train_indices'] for c in range(10)]
        cal = [d[f'client_{c}_cal_indices'] for c in range(10)]
    with np.load(pfile) as d:
        clients = [d[f'client_{c}_indices'] for c in range(10)]
    w, b = np.array(man['w']), man['b']
    ci, ti = np.concatenate(cal), np.concatenate(tr)
    g = np.random.default_rng([seed, 4])
    bias = 0.03 * g.normal()
    L = {k: [] for k in ('cal', 'train', 'val', 'E')}
    for _ in range(20):
        bb = bias + 0.01 * g.normal()
        for k, XX in (('cal', X_tr[ci]), ('train', X_tr[ti]), ('val', X_v), ('E', X_E)):
            L[k].append((XX @ w + b + bb + 0.05 * g.normal(size=len(XX))).astype(np.float32))
    if man.get('inject_mmt_failure_seed') == seed:
        L['train'] = [z + np.float32(60.0) for z in L['train']]           # MMT: no root in [-5, 5] -> failed fit
    tmp = run_dir.with_name(run_dir.name + '.partial')
    tmp.mkdir(parents=True)
    np.savez_compressed(tmp / 'round_logits.npz', logits_cal=np.stack(L['cal']), logits_train=np.stack(L['train']),
                        logits_val=np.stack(L['val']), logits_E=np.stack(L['E']), rounds=np.arange(41, 61),
                        cal_index=ci, train_index=ti, cal_offsets=np.cumsum([0] + [len(c) for c in cal]),
                        train_offsets=np.cumsum([0] + [len(t) for t in tr]))
    h1 = {k: core.sha256(p) for k, p in files.items()}
    cfg = {'dry_run': True, 'dry_run_stub': True, 'block': 'D2', 'protocol': 'v4', 'smoke_test': False, 'rounds': 60,
           'saved_rounds': [41, 60], 'input_files': {k: str(p) for k, p in files.items()}, 'sha256_start': h0,
           'sha256_end': h1, 'inputs_unchanged': h0 == h1, 'client_sizes': [len(c) for c in clients],
           'train_portion_sizes': [len(t) for t in tr], 'train_portion_positives': [int(y_tr[t].sum()) for t in tr],
           'n_val': len(X_v), 'n_E': len(X_E), 'test_data_loaded': False, 'torch_threads': 1}
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=1))
    tmp.rename(run_dir)
    print(f'DRY-RUN STUB D2 seed {seed}: synthetic logits written -> {run_dir}')
    return 0


# ------------------------------------------------------------------------------------------- orchestration
def step(wd, name, args, expect=0, must_contain=None, save_console=None):
    r = subprocess.run([sys.executable, '-I', *map(str, args)], capture_output=True, text=True)
    (wd / 'logs' / f'{name}.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    if save_console is not None:
        save_console.write_text(r.stdout, encoding='utf-8')
    good = r.returncode == expect and (must_contain is None or must_contain in r.stdout)
    ok(good, f'{wd.name}: {name} -> exit {r.returncode} (expected {expect})' + (f', output contains "{must_contain}"' if must_contain else ''))
    if not good:
        print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def independent_D2(root):
    """Q_c and M_c per seed on EVAL, recomputed with independent code (direct g_a formula, scipy brentq MMT)."""
    from scipy.optimize import brentq
    with np.load(root / 'results_validation' / 'brfss_processed.npz') as d:
        y_tr, y_v = d['y_train'].astype(float), d['y_val'].astype(float)
    with np.load(root / 'results_alpha' / 'runs_v8_confirm_control' / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz') as z:
        ev = z['ev_idx']
    yE = y_v[ev]
    out = {}
    for s in D2_SEEDS:
        with np.load(root / 'results_v4' / 'partitions' / 'holdout' / f'holdout_seed{s}.npz') as h:
            tr = [h[f'client_{c}_train_indices'] for c in range(10)]
        nk = np.array([len(t) for t in tr], float)
        pk = np.clip(np.array([y_tr[t].sum() for t in tr]) / nk, 1e-6, 1 - 1e-6)
        pi = (nk * pk).sum() / nk.sum()
        dla = -(((nk / nk.sum()) * np.log(pk / (1 - pk))).sum() - math.log(pi / (1 - pi)))
        with np.load(root / 'results_v4' / 'D2' / 'runs' / f'seed_{s}' / 'round_logits.npz') as z:
            zt, zv = z['logits_train'].astype(float), z['logits_val'][:, ev].astype(float)
        q, m = [], []
        for r in range(20):
            try:
                dm = brentq(lambda d: sig(zt[r] + d).mean() - pi, -5, 5, xtol=1e-14)
                mmt = abs(sig(zv[r] + dm).mean() - yE.mean())
            except ValueError:
                mmt = float('nan')
            raw = abs(sig(zv[r]).mean() - yE.mean())
            la = abs(sig(zv[r] + dla).mean() - yE.mean())
            q.append(la - raw); m.append(la - mmt)
        out[s] = (float(np.mean(q)), float(np.mean(m)))
    return out


def run_world(scratch, world):
    wd = scratch / world
    root = wd / 'brfss_2025'
    (wd / 'logs').mkdir(parents=True)
    root.mkdir()
    build_world(root, INJECT_SEED if world == 'mmt_failure' else None)
    V = HERE
    D2 = root / 'results_v4' / 'D2'
    step(wd, '01_make_v4_covariate_partition', [V / 'make_v4_covariate_partition.py', '--dry-run', root])
    step(wd, '01b_partition_second_call', [V / 'make_v4_covariate_partition.py', '--dry-run', root], expect=2, must_contain='REFUSED')
    step(wd, '02_write_prelaunch_D2', [V / 'write_prelaunch_D2.py', '--dry-run', root])
    if world == 'mmt_failure':
        hf = root / 'results_v4' / 'partitions' / 'holdout' / 'holdout_seed692.npz'
        orig = hf.read_bytes()
        hf.write_bytes(orig + b' ')
        step(wd, '03_batch_refused_tampered_holdout', [V / 'run_D2_batch.py', '--dry-run', root], expect=3,
             must_contain='input holdout seed692 differs')
        hf.write_bytes(orig)
        ok(core.sha256(hf) == json.loads((D2 / 'D2_prelaunch_record.json').read_text())['inputs']['holdout seed692'],
           f'{world}: hold-out file restored to its recorded hash')
    step(wd, '04_run_D2_batch', [V / 'run_D2_batch.py', '--dry-run', root])
    step(wd, '05_batch_second_call', [V / 'run_D2_batch.py', '--dry-run', root], expect=2, must_contain='REFUSED')
    step(wd, '06_analyze_D2', [V / 'analyze_D2.py', '--dry-run', root], save_console=D2 / 'analyze_D2_console.log')
    step(wd, '07_analyze_second_call', [V / 'analyze_D2.py', '--dry-run', root], expect=2, must_contain='REFUSED')
    step(wd, '08_outputs_record_D2', [V / 'write_v4_outputs_record.py', '--block', 'D2', '--dry-run', root])
    step(wd, '09_outputs_record_second_call', [V / 'write_v4_outputs_record.py', '--block', 'D2', '--dry-run', root], expect=2)
    step(wd, '10_holm_v4', [V / 'holm_v4.py', '--dry-run', root])
    step(wd, '11_holm_second_call', [V / 'holm_v4.py', '--dry-run', root], expect=2, must_contain='REFUSED')

    log = json.loads((D2 / 'run_log.json').read_text())
    ok(log['n_runs'] == 20 and log['all_exit_zero'] and log['all_script_unchanged'] and log['inputs_unchanged']
       and log['dry_run'] and log['ac_power_throughout'] and log['keep_awake_set'],
       f'{world}: run_log - 20 runs exit 0, scripts and inputs unchanged, AC power throughout, sleep blocked, dry_run')
    prec = json.loads((root / 'results_v4' / 'partitions' / 'partition_record.json').read_text())
    raw = np.load(wd / 'raw_truth.npz')
    age, bmi = raw['age_tr'], raw['bmi_tr']
    bmi_imp = np.where(np.isnan(bmi), np.nanmedian(bmi), bmi)
    rng5 = prec['rules']['age5']
    a5 = sum(((age >= lo) & (age <= hi)) * gi for gi, (lo, hi) in enumerate(rng5))
    cl_ind = 2 * a5 + (np.round(bmi_imp * 100) / 100 >= prec['rules']['bmi_median'] - 1e-9)
    with np.load(root / 'results_v4' / 'partitions' / 'covariate_partition.npz') as z:
        same = all(np.array_equal(np.flatnonzero(cl_ind == c), z[f'client_{c}_indices']) for c in range(10))
    sizes5 = [int(((age >= lo) & (age <= hi)).sum()) for lo, hi in rng5]
    ok(same and abs(prec['rules']['bmi_median'] - float(np.median(np.round(bmi_imp * 100) / 100))) < 1e-9
       and max(sizes5) - min(sizes5) < 0.25 * N_TR / 5,
       f'{world}: covariate clients equal an independent assignment from the RAW age and BMI (age5 {rng5}, sizes {sizes5})')
    s0 = prec['seeds']['502']
    n_ = np.array([c['train_n'] for c in s0['clients']], float); p_ = np.array([c['train_pos'] for c in s0['clients']]) / n_
    lo_ = np.log(p_ / (1 - p_)); w_ = n_ / n_.sum(); pi_ = (n_ * p_).sum() / n_.sum()
    ga = (w_ * lo_).sum() - math.log(pi_ / (1 - pi_)); ta = math.sqrt((w_ * (lo_ - (w_ * lo_).sum()) ** 2).sum())
    ok(abs(s0['g_a_All'] - ga) < 1e-12 and abs(s0['tau'] - ta) < 1e-12 and abs(s0['delta_LA'] + ga) < 1e-12,
       f'{world}: partition record g_a(All) {ga:+.4f}, tau {ta:.4f}, delta_LA equal independent formulas (seed 502)')
    dec = json.loads((D2 / 'analysis' / 'D2_H7_H8_and_decision.json').read_text())
    holm = json.loads((D2 / 'holm' / 'holm_v4_results.json').read_text())
    orec = json.loads((D2 / 'D2_outputs_record.json').read_text())
    ok(all(core.sha256(D2 / k) == v for k, v in orec['outputs_sha256'].items()) and len(orec['outputs_sha256']) >= 8,
       f'{world}: D2 outputs record hashes {len(orec["outputs_sha256"])} files, all match')
    ind = independent_D2(root)
    per_run = {int(r['seed']): r for r in csv.DictReader(open(D2 / 'analysis' / 'D2_per_run.csv'))}
    dq = max(abs(float(per_run[s]['EVAL_Qc']) - ind[s][0]) for s in D2_SEEDS)
    fin = [s for s in D2_SEEDS if np.isfinite(ind[s][1])]
    dm = max(abs(float(per_run[s]['EVAL_Mc']) - ind[s][1]) for s in fin)
    ok(dq < 1e-12 and dm < 1e-9, f'{world}: Q_c and M_c per seed (EVAL) equal independent recomputation '
                                 f'(max diff Q_c {dq:.1e}, M_c {dm:.1e}; {len(fin)} seeds with M_c)')
    p7 = dec['H7_primary_EVAL']['signflip_p']
    if world == 'normal':
        h8 = dec['H8_primary_EVAL']
        p8 = h8['signflip_p']
        e7, e8 = (min(1, 2 * p7), max(min(1, 2 * p7), p8)) if (p7, 0) <= (p8, 1) else (max(min(1, 2 * p8), p7), min(1, 2 * p8))
        ok(h8['evaluable'] and abs(holm['results']['H7']['p_holm'] - e7) < 1e-15 and abs(holm['results']['H8']['p_holm'] - e8) < 1e-15,
           f'normal: H8 evaluable; Holm-adjusted p values reproduce (H7 {e7:.3g}, H8 {e8:.3g}); row "{holm["section11_row"]}"')
        aur = [r for r in csv.DictReader(open(D2 / 'analysis' / 'D2_results.csv')) if r['quantity'] == 'max_abs_auroc_diff_vs_RAW']
        ok(len(aur) == 14 and all(float(r['max']) < 1e-12 for r in aur), 'normal: AUROC of all 7 corrected methods equals RAW on EVAL and E')
        pc = list(csv.DictReader(open(D2 / 'analysis' / 'D2_per_client_offsets.csv')))
        ok(len(pc) == 2 * 10 * 3 and all(r['n'] == '20' for r in pc), 'normal: per-client offsets after RAW, LA, MMT for 10 clients x 2 sets (n = 20 each)')
        run_D1_D3_D4_D5(wd, root)
    else:
        h8 = dec['H8_primary_EVAL']
        ff = dec['failed_fits']['n_failed_round_fits_by_method']
        ok(h8['evaluable'] is False and h8['n_failed_MMT_fits'] == 20 and h8['n_runs_with_failed_MMT'] == 1
           and dec['sensitivity_E']['H8']['evaluable'] is False and ff['MMT'] == 20,
           f'mmt_failure: H8 not evaluable on EVAL and E, 20 failed MMT fits in 1 run (failed fits by method {ff})')
        ok(holm['results']['H8']['final_status'] == 'not met (not evaluable)' and holm['results']['H8']['p_used_in_holm'] == 1.0
           and abs(holm['results']['H7']['p_holm'] - min(1, 2 * p7)) < 1e-15 and 'H8 not evaluable' in holm['section11_row'],
           f'mmt_failure: Holm - H8 not met (not evaluable) with p = 1, H7 adjusted as one of two; row "{holm["section11_row"]}"')
        rows = list(csv.DictReader(open(D2 / 'analysis' / 'D2_results.csv')))
        pick = lambda m, q: next(r for r in rows if r['set'] == 'EVAL' and r['method'] == m and r['quantity'] == q)
        ok(pick('MMT', 'offset')['n'] == '19' and pick('MMT', 'offset')['n_excluded'] == '1' and pick('LA', 'offset')['n'] == '20'
           and dec['H7_primary_EVAL']['n'] == 20, 'mmt_failure: MMT descriptives n = 19 (1 excluded); LA n = 20; H7 on 20 seeds')


def run_D1_D3_D4_D5(wd, root):
    V = HERE
    for blk, script in (('D1', 'synthetic_D1.py'), ('D3', 'analyze_D3_subgroups.py'), ('D4', 'analyze_D4_outage.py'),
                        ('D5', 'redraw_fig3.py')):
        bdir = root / 'results_v4' / blk
        bdir.mkdir(parents=True, exist_ok=True)
        step(wd, f'{blk}_run', [V / script, '--dry-run', root], save_console=bdir / f'{Path(script).stem}_console.log')
        step(wd, f'{blk}_second_call', [V / script, '--dry-run', root], expect=2, must_contain='REFUSED')
        step(wd, f'{blk}_outputs_record', [V / 'write_v4_outputs_record.py', '--block', blk, '--dry-run', root])
        rec = json.loads((bdir / f'{blk}_outputs_record.json').read_text())
        ok(all(core.sha256(bdir / k) == v for k, v in rec['outputs_sha256'].items()), f'normal: {blk} outputs record hashes {len(rec["outputs_sha256"])} files, all match')
    d1 = json.loads((root / 'results_v4' / 'D1' / 'output' / 'D1_summary.json').read_text())
    ok(d1['seeds'] == [8001, 8002, 8003] and d1['n_failed_local_fits'] == 0 and len(d1['by_lambda']) == 5,
       f'normal: D1 dry run on seeds 8001-8003, 5 lambdas, no failed local fit ({d1["wall_seconds"]} s for 15 settings at 1/10 size)')
    # D3: one cell re-computed independently (RAW offset, sex = 1, E, run a0.2 seed 302)
    d3 = {(r['alpha'], int(r['seed']), r['set'], r['variable'], r['group'], r['method']): r
          for r in csv.DictReader(open(root / 'results_v4' / 'D3' / 'output' / 'D3_per_run.csv'))}
    raw = np.load(wd / 'raw_truth.npz')
    with np.load(root / 'results_v2' / 'data' / 'E_2023_processed.npz') as d:
        yE = d['y_E'].astype(float)
    with np.load(root / 'results_v3' / 'C1' / 'runs' / 'a0.2' / 'seed_302' / 'round_logits.npz') as z:
        zE = z['logits_E'].astype(float)
    msk = raw['sex_E'] == 1
    ref = float(np.mean([sig(zE[r][msk]).mean() - yE[msk].mean() for r in range(20)]))
    got = float(d3[('0.2', 302, 'E', 'sex', '1', 'RAW')]['offset'])
    a3 = np.select([raw['age_E'] <= 44, raw['age_E'] <= 64], [0, 1], 2)
    labs_ok = True
    summ = json.loads((root / 'results_v4' / 'D3' / 'output' / 'D3_summary.json').read_text())
    for gi in range(3):
        labs_ok &= summ['subgroup_sizes']['E'][f'age3={gi}']['n'] == int((a3 == gi).sum())
    inc = np.where(np.isnan(raw['inc_E']), summ['decoder']['income_imputed_code'], raw['inc_E'])   # mode imputation
    rules = summ['rules']['income3']
    for gi, (lo, hi) in enumerate(rules):
        labs_ok &= summ['subgroup_sizes']['E'][f'income3={gi}']['n'] == int(((inc >= lo) & (inc <= hi)).sum())
    lbl = summ['group_labels']['income3']
    imp = summ['decoder']['income_imputed_code']
    labs_ok &= all(('or missing' in lbl[str(gi)]) == (lo <= imp <= hi) for gi, (lo, hi) in enumerate(rules))
    ok(abs(ref - got) < 1e-12 and labs_ok,
       f'normal: D3 subgroup labels (age band, income tertile) equal the raw variables; RAW offset in sex = 1 on E equals '
       f'independent recomputation (diff {abs(ref - got):.1e})')
    d4 = json.loads((root / 'results_v4' / 'D4' / 'output' / 'D4_summary.json').read_text())
    truth = json.loads((wd / 'd4_truth.json').read_text())
    cells = list(csv.DictReader(open(root / 'results_v4' / 'D4' / 'output' / 'D4_per_cell.csv')))
    mx = max(abs(float(c['dm_H']) - truth[f'{c["alpha"]}/{c["seed"]}']['H']) + abs(float(c['dm_R']) - truth[f'{c["alpha"]}/{c["seed"]}']['R'])
             for c in cells)
    v = d4['prediction_by_arm']
    ok(mx < 1e-12 and v['R']['n_cells_opposite_sign'] == 24 and v['H']['n_cells_opposite_sign'] == 24
       and v['R']['prediction_met'] and v['H']['prediction_met'] and abs(d4['pooled']['ols_slope'] + 0.8) < 0.05
       and d4['max_abs_diff_H_slope_scores_vs_random4'] < 1e-12,
       f'normal: D4 dm equals the generating values (max diff {mx:.1e}); synthetic a1 = -0.8 dm recovered '
       f'(slope {d4["pooled"]["ols_slope"]:.3f}); opposite signs per arm R {v["R"]["n_cells_opposite_sign"]}/24, '
       f'H {v["H"]["n_cells_opposite_sign"]}/24, prediction met in both; H cross-checked against H_minus_R')
    # (a failed prediction is unit-tested in test_v4.py; here the per-cell file must match the per-arm count)
    d4w = sum(1 for c in cells if np.sign(float(c['obs_R'])) == -np.sign(float(c['dm_R'])))
    ok(d4w == 24, 'normal: D4 per-cell file agrees with the per-arm count (R)')
    ser = list(csv.DictReader(open(root / 'results_v4' / 'D5' / 'output' / 'Figure3_series.csv')))
    src = list(csv.DictReader(open(root / 'gr12_absolute_calibration_2026-11-01' / 'out' / 'per_cell_round_series.csv')))
    r30 = [r for r in src if r['round'] == '30']
    ref_b = np.mean([float(r['citl_R']) - float(r['citl_control']) for r in r30])
    ok(abs(float(ser[29]['B_R_minus_control']) - ref_b) < 1e-15 and (root / 'results_v4' / 'D5' / 'output' / 'Figure3_redrawn.png').stat().st_size > 10000,
       'normal: D5 plotted values equal the source series (round 30, R - control) and the PNG was written')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('scratch', type=Path)
    f = sub.add_parser('fake-train')
    f.add_argument('--seed', type=int, required=True); f.add_argument('--root', type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == 'fake-train':
        return fake_train(a.seed, a.root)
    scratch = a.scratch.resolve()
    if scratch.exists() or REAL_ROOT in scratch.parents:
        print('REFUSED: scratch must be new and outside the project root'); return 2
    scratch.mkdir(parents=True)
    for world in ('normal', 'mmt_failure'):
        run_world(scratch, world)
    n_fail = sum(not x for x, _ in RESULTS)
    print(f'\nDRY RUN SUMMARY: {len(RESULTS) - n_fail} PASS, {n_fail} FAIL')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
