"""Synthetic tests for the G-R2 launcher, G-R3 verifier and G-R4 analysis. Never touches real project data or the real
training script: every test builds a fixture project in a temporary folder, with a FAKE trainer standing in for the training
script. The only real files read are the frozen launcher (copied, to obtain the exact FIXED_ARGS text) and the validated
G1a library (imported by the analysis under its hash check).
Run:  venv\\Scripts\\python.exe -B test_gr2_synthetic.py      (exit code 0 only if every test passes)
"""
import contextlib
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_common as C  # noqa: E402
import run_random4_batch as LAUNCH  # noqa: E402
import verify_random4_pairs as VER  # noqa: E402
import random4_analysis as AN  # noqa: E402

REAL_LAUNCHER = HERE.parent / 'run_confirmatory_batch.py'
N_EV, N_FIT = 160, 150
RES = []


def check(name, cond, detail=''):
    RES.append((bool(cond), name, detail))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


FAKE_TRAINER = r'''
import argparse, json, os, shutil, sys, hashlib
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
for flag in ('--mode','--rounds','--local-epochs','--batch-size','--lr','--optimizer','--freeze-round','--count-drift-sigma','--seed','--partition-file','--out-root','--schedule-file'):
    ap.add_argument(flag)
for flag in ('--no-test','--log-corrections','--heldout-eval','--save-round-arrays'):
    ap.add_argument(flag, action='store_true')
a = ap.parse_args()
if os.environ.get('FAKE_MODE') == 'crash':
    sys.exit(3)
alpha = Path(a.out_root).name
ctrl = Path(os.environ['FAKE_CONTROL_ROOT']) / alpha / f'seed_{a.seed}'
sd = Path(a.out_root) / f'seed_{a.seed}'
(sd / 'standard').mkdir(parents=True, exist_ok=False)
cfg = json.loads((ctrl / 'config.json').read_text())
cfg['args']['schedule_file'] = a.schedule_file
cfg['args']['out_root'] = a.out_root
cfg['schedule_sha256'] = hashlib.sha256(Path(a.schedule_file).read_bytes()).hexdigest()
(sd / 'config.json').write_text(json.dumps(cfg))
sched = json.loads(Path(a.schedule_file).read_text())
z = np.load(ctrl / 'standard' / 'round_probs.npz')
pe, pf = z['probs_eval'].copy(), z['probs_fit'].copy()
d = -0.01 - 0.001 * (int(a.seed) % 7)
pe[20:40] = np.clip(pe[20:40] + d, 0.001, 0.999).astype(np.float32)
pf[20:40] = np.clip(pf[20:40] + d, 0.001, 0.999).astype(np.float32)
e = 0.0004 * ((int(a.seed) % 5) - 2) + 0.0001
pe[40:] = np.clip(pe[40:] + e, 0.001, 0.999).astype(np.float32)
pf[40:] = np.clip(pf[40:] + e, 0.001, 0.999).astype(np.float32)
np.savez_compressed(sd / 'standard' / 'round_probs.npz', probs_eval=pe, probs_fit=pf, rounds=np.arange(1, 61))
for f in ('labels_and_split.npz', 'summary.json', 'round_calibration.csv', 'client_round_stats.csv') + tuple(f'ckpt_r{r}.pt' for r in (20, 40, 41, 45, 50, 60)):
    shutil.copyfile(ctrl / 'standard' / f, sd / 'standard' / f)
lines = (ctrl / 'standard' / 'history.csv').read_text().splitlines()
hdr = lines[0].split(',')
ai = hdr.index('available_clients')
out = [lines[0]]
for ln in lines[1:]:
    parts = ln.split(',')
    r = parts[0]
    if r in sched:
        parts[ai] = ' '.join(map(str, sched[r]))
    out.append(','.join(parts))
(sd / 'standard' / 'history.csv').write_text('\n'.join(out) + '\n')
print('fake trainer done', a.seed, alpha)
'''

H_SETS = [(6, 7, 8, 9), (0, 1, 2, 3), (2, 4, 6, 8), (1, 3, 5, 7)]
HIST_COLS = ['round', 'n_available', 'available_clients', 'mean_client_loss', 'validation_brier', 'validation_ece',
             'validation_mean_pred', 'pcr_mean_pred', 'pcr_ece', 'pcr_brier']


def make_world(root):
    project = root / 'proj'
    brfss = project / 'phase2_baseline_validation' / 'brfss_2025'
    brfss.mkdir(parents=True)
    (brfss / 'run_fedavg_control_v8.py').write_text(FAKE_TRAINER, encoding='utf-8')
    shutil.copyfile(REAL_LAUNCHER, brfss / 'run_confirmatory_batch.py')
    (brfss / 'amendment.md').write_text('fixture amendment', encoding='utf-8')
    (brfss / 'addendum.md').write_text('fixture addendum', encoding='utf-8')
    rng = np.random.default_rng(5)
    y = (rng.uniform(size=N_EV + N_FIT) < 0.15).astype(np.float32)
    y[:3] = 1; y[-3:] = 0
    perm = rng.permutation(N_EV + N_FIT)
    fit_idx, ev_idx = np.sort(perm[:N_FIT]), np.sort(perm[N_FIT:])
    buf = io.BytesIO()
    np.savez_compressed(buf, y_val=y, fit_idx=fit_idx, ev_idx=ev_idx, heldout=np.array(True))
    labels_bytes = buf.getvalue()
    gc1_lines, rows = [], []
    r_sets = {}
    k = 0
    for a in C.ALPHAS:
        for s in C.SEEDS:
            r_sets[(a, s)] = tuple(sorted(rng.choice(10, 4, replace=False).tolist()))
            k += 1
    r_sets[('1', 132)] = r_sets[('0.5', 152)]           # identical schedule content across different cells (as in A2-F2)
    for i, a in enumerate(C.ALPHAS):
        pdir = brfss / 'results_alpha_confirm' / f'a{a}'
        sdir = brfss / 'results_alpha_random4' / f'a{a}'
        pdir.mkdir(parents=True); sdir.mkdir(parents=True)
        for j, s in enumerate(C.SEEDS):
            part = pdir / f'brfss_client_partitions_seed{s}.npz'
            np.savez_compressed(part, client_0_indices=np.arange(s + i), marker=np.array([s, i]))
            hset = H_SETS[(i + j) % 4]
            hs = pdir / f'schedule_seed{s}_highest_prevalence_k4_r21-40.json'
            hs.write_text(json.dumps({str(r): [c for c in range(10) if c not in hset] for r in range(21, 41)}), encoding='ascii')
            for p in (part, hs):
                gc1_lines.append(f'{sha(p).upper()}  {p}')
            rs = sdir / f'schedule_seed{s}_random4_k4_r21-40.json'
            rs.write_text(json.dumps({str(r): [c for c in range(10) if c not in r_sets[(a, s)]] for r in range(21, 41)}), encoding='ascii')
            base_args = {'rounds': 60, 'local_epochs': 3, 'batch_size': 128, 'lr': 0.001, 'seed': s, 'mode': 'standard',
                         'data_dir': 'X', 'partition_file': str(Path('phase2_baseline_validation/brfss_2025/results_alpha_confirm') / f'a{a}' / part.name),
                         'schedule_file': None, 'out_root': None, 'freeze_round': 20, 'frozen_threshold': None, 'optimizer': 'adam',
                         'momentum': 0.0, 'log_corrections': True, 'heldout_eval': True, 'count_drift_sigma': 0.0, 'jensen_scale': 1.0,
                         'prior_correct': 'none', 'save_round_arrays': True, 'no_test': True, 'legacy_rng': False}
            pc = rng.uniform(0.05, 0.5, size=(60, N_EV + N_FIT)).astype(np.float32)
            for arm, root_name in (('control', 'runs_v8_confirm_control'), ('H', 'runs_v8_confirm_outage')):
                d = brfss / 'results_alpha' / root_name / f'a{a}' / f'seed_{s}'
                (d / 'standard').mkdir(parents=True)
                args = dict(base_args)
                args['out_root'] = str(Path('phase2_baseline_validation/brfss_2025/results_alpha') / root_name / f'a{a}')
                p = pc.copy()
                if arm == 'H':
                    args['schedule_file'] = str(Path('phase2_baseline_validation/brfss_2025/results_alpha_confirm') / f'a{a}' / hs.name)
                    p[20:40] = np.clip(p[20:40] - 0.03 - 0.0005 * j, 0.001, 0.999)
                cfg = {'args': args, 'git_commit': None, 'python': '3.13.14', 'torch': '2.14.0+cpu', 'numpy': '2.5.2', 'data_sha256': 'DATA',
                       'partition_file': args['partition_file'], 'partition_sha256': sha(part),
                       'schedule_sha256': sha(hs) if arm == 'H' else None, 'client_sizes': [100 + c for c in range(10)],
                       'client_positive_rate': [0.1 + 0.01 * c for c in range(10)], 'script': 'run_fedavg_control_v8.py',
                       'torch_threads': 4, 'test_data_loaded': False}
                (d / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
                np.savez_compressed(d / 'standard' / 'round_probs.npz', probs_eval=p[:, ev_idx].astype(np.float32),
                                    probs_fit=p[:, fit_idx].astype(np.float32), rounds=np.arange(1, 61))
                (d / 'standard' / 'labels_and_split.npz').write_bytes(labels_bytes)
                with open(d / 'standard' / 'history.csv', 'w', newline='', encoding='utf-8') as f:
                    w = csv.writer(f)
                    w.writerow(HIST_COLS)
                    for r in range(1, 61):
                        av = [c for c in range(10) if not (arm == 'H' and 21 <= r <= 40 and c in hset)]
                        w.writerow([r, len(av), ' '.join(map(str, av)), 0.3, 0.12, 0.05, 0.1, 0.1, 0.05, 0.12])
                for f_ in ('summary.json', 'round_calibration.csv', 'client_round_stats.csv') + tuple(f'ckpt_r{r}.pt' for r in C.CKPT_ROUNDS):
                    (d / 'standard' / f_).write_text('x', encoding='utf-8')
            ctrl = brfss / 'results_alpha' / 'runs_v8_confirm_control' / f'a{a}' / f'seed_{s}'
            hrun = brfss / 'results_alpha' / 'runs_v8_confirm_outage' / f'a{a}' / f'seed_{s}'
            rows.append({'alpha': a, 'seed': s, 'subset_index': 0, 'absent_R': ' '.join(map(str, r_sets[(a, s)])),
                         'available_R': ' '.join(str(c) for c in range(10) if c not in r_sets[(a, s)]),
                         'schedule_file': str(rs.relative_to(project)), 'schedule_sha256': sha(rs),
                         'absent_H': ' '.join(map(str, hset)), 'H_schedule_sha256': sha(hs), 'R_equals_H': False,
                         'overlap_with_H': len(set(hset) & set(r_sets[(a, s)])), 'G_R': repr(-0.01 * (j % 3)), 'G_H': repr(0.05 + 0.005 * j),
                         'removed_row_share_R': repr(0.3 + 0.01 * j), 'removed_row_share_H': repr(0.2), 'removed_positive_share_R': repr(0.3),
                         'partition_sha256': sha(part), 'H_round_probs_sha256': sha(hrun / 'standard' / 'round_probs.npz'),
                         'H_config_sha256': sha(hrun / 'config.json'), 'control_round_probs_sha256': sha(ctrl / 'standard' / 'round_probs.npz'),
                         'control_config_sha256': sha(ctrl / 'config.json'), 'planned_output_root': 'x'})
    (brfss / 'gc1.txt').write_text('\n'.join(gc1_lines) + '\n', encoding='utf-8')
    man = brfss / 'manifest.csv'
    write_manifest(man, rows)
    return project, brfss, labels_bytes


def write_manifest(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_manifest(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def cfg_for(project, labels_bytes):
    brfss = project / 'phase2_baseline_validation' / 'brfss_2025'
    return C.Config(project=project, brfss=brfss, training_script=brfss / 'run_fedavg_control_v8.py',
                    training_script_sha=sha(brfss / 'run_fedavg_control_v8.py'), frozen_launcher=brfss / 'run_confirmatory_batch.py',
                    frozen_launcher_sha=sha(brfss / 'run_confirmatory_batch.py'), amendment=brfss / 'amendment.md',
                    amendment_sha=sha(brfss / 'amendment.md'), addendum=brfss / 'addendum.md', addendum_sha=sha(brfss / 'addendum.md'),
                    manifest=brfss / 'manifest.csv', manifest_sha=sha(brfss / 'manifest.csv'), gc1_listing=brfss / 'gc1.txt',
                    gc1_listing_sha=sha(brfss / 'gc1.txt'), labels_sha=hashlib.sha256(labels_bytes).hexdigest(),
                    python_exe=Path(sys.executable), r_runs_root=brfss / 'results_alpha' / 'runs_v8_random4',
                    log_dir=brfss / 'gr2_logs_random4', archive_root=brfss / 'results_alpha' / '_gr2_incomplete',
                    h_root=brfss / 'results_alpha' / 'runs_v8_confirm_outage', control_root=brfss / 'results_alpha' / 'runs_v8_confirm_control',
                    partition_root=brfss / 'results_alpha_confirm', schedule_root=brfss / 'results_alpha_random4')


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def launch(cfg, tmp, *extra):
    rep = tmp / f'rep_{len(list(tmp.glob("rep_*")))}.txt'
    rc = quiet(LAUNCH.main, ['--report', str(rep), '--allow-other-python', *extra], cfg=cfg)
    return rc, rep.read_text(encoding='utf-8') if rep.exists() else ''


def verify(cfg, tmp):
    rep = tmp / f'ver_{len(list(tmp.glob("ver_*")))}.txt'
    rc = quiet(VER.main, ['--report', str(rep)], cfg=cfg)
    return rc, rep, rep.read_text(encoding='utf-8')


def clone(src_root, tmp, name):
    dst = tmp / name
    shutil.copytree(src_root, dst)
    return dst / 'proj'


def recfg(project, labels_bytes, manifest_rows=None):
    brfss = project / 'phase2_baseline_validation' / 'brfss_2025'
    if manifest_rows is not None:
        write_manifest(brfss / 'manifest.csv', manifest_rows)
    return cfg_for(project, labels_bytes)


def main():
    tmp = Path(tempfile.mkdtemp(prefix='gr2_synth_'))
    import os
    try:
        base_root = tmp / 'base'
        project, brfss, lab = make_world(base_root)
        cfg = cfg_for(project, lab)

        # ---------------- launcher: positive dry run
        rc, rep = launch(cfg, tmp)
        check('launcher dry run passes on a valid fixture (24 cells, 24 commands)', rc == 0 and 'PREFLIGHT PASSED' in rep and rep.count('--schedule-file') == 24, rep[-300:])
        check('dry run creates no output, log or archive folder', not cfg.r_runs_root.exists() and not cfg.log_dir.exists() and not cfg.archive_root.exists())
        check('commands use the frozen FIXED_ARGS and the bound partition/schedule paths',
              all(f'--seed {s} --partition-file' in rep for s in C.SEEDS) and ' '.join(C.EXPECTED_FIXED_ARGS) in rep)

        # ---------------- launcher: negative preflight tests (fresh clones)
        def neg(name, mutate, expect='REFUSED'):
            p = clone(base_root, tmp, name)
            c2 = cfg_for(p, lab)
            c2 = mutate(p, c2) or c2
            r, txt = launch(c2, tmp)
            check(f'launcher rejects: {name}', r == 2 and expect in txt, txt[-250:])

        def swap_partition_files(p, c2):
            a = c2.partition_root / 'a0.2' / 'brfss_client_partitions_seed92.npz'
            b = c2.partition_root / 'a0.2' / 'brfss_client_partitions_seed102.npz'
            ta, tb = a.read_bytes(), b.read_bytes(); a.write_bytes(tb); b.write_bytes(ta)
        neg('swapped partition files on disk', swap_partition_files)

        def swap_partition_hashes(p, c2):
            rows = read_manifest(c2.manifest)
            rows[0]['partition_sha256'], rows[1]['partition_sha256'] = rows[1]['partition_sha256'], rows[0]['partition_sha256']
            return recfg(p, lab, rows)
        neg('swapped partition hashes in the manifest', swap_partition_hashes)

        def swap_seeds(p, c2):
            rows = read_manifest(c2.manifest)
            rows[0]['seed'], rows[1]['seed'] = rows[1]['seed'], rows[0]['seed']
            return recfg(p, lab, rows)
        neg('swapped seeds in the manifest', swap_seeds)

        def swap_identical_schedules(p, c2):
            rows = read_manifest(c2.manifest)
            ia = [i for i, r in enumerate(rows) if (r['alpha'], r['seed']) == ('0.5', '152')][0]
            ib = [i for i, r in enumerate(rows) if (r['alpha'], r['seed']) == ('1', '132')][0]
            assert rows[ia]['schedule_sha256'] == rows[ib]['schedule_sha256']
            rows[ia]['schedule_file'] = rows[ib]['schedule_file']          # same content, other cell's path
            return recfg(p, lab, rows)
        neg('schedule of another cell with IDENTICAL content (hash matches, path does not)', swap_identical_schedules)

        def modify_schedule(p, c2):
            f = c2.schedule_root / 'a1' / 'schedule_seed162_random4_k4_r21-40.json'
            d = json.loads(f.read_text()); d['30'] = d['30'][:-1]; f.write_text(json.dumps(d))
        neg('modified schedule contents', modify_schedule)

        def changed_args(p, c2):
            t = c2.frozen_launcher.read_text(encoding='utf-8').replace("'--lr', '0.001'", "'--lr', '0.01'")
            c2.frozen_launcher.write_text(t, encoding='utf-8')
            return recfg(p, lab)                                            # hash updated: only the argument check can catch it
        neg('changed frozen training arguments (launcher hash re-recorded)', changed_args, 'FIXED_ARGS differ')

        def wrong_launcher_hash(p, c2):
            c2.frozen_launcher.write_text(c2.frozen_launcher.read_text(encoding='utf-8') + '\n# x\n', encoding='utf-8')
        neg('frozen launcher modified (hash mismatch)', wrong_launcher_hash, 'frozen launcher SHA-256')

        def wrong_script_hash(p, c2):
            c2.training_script.write_text(c2.training_script.read_text(encoding='utf-8') + '\n# x\n', encoding='utf-8')
        neg('training script modified (hash mismatch)', wrong_script_hash, 'training script SHA-256')

        def wrong_amendment(p, c2):
            c2.amendment_sha = '0' * 64
        neg('frozen protocol hash mismatch', wrong_amendment, 'amendment A2 v1.0 SHA-256')

        def missing_cell(p, c2):
            rows = read_manifest(c2.manifest)[:-1]
            return recfg(p, lab, rows)
        neg('missing cell', missing_cell, 'missing cells')

        def duplicate_cell(p, c2):
            rows = read_manifest(c2.manifest)
            rows.append(dict(rows[3]))
            return recfg(p, lab, rows)
        neg('duplicate cell', duplicate_cell, 'duplicate cell')

        def unknown_cell(p, c2):
            rows = read_manifest(c2.manifest)
            rows[5]['alpha'] = '5'
            return recfg(p, lab, rows)
        neg('unknown cell', unknown_cell, 'unknown cell')

        def manifest_hash(p, c2):
            rows = read_manifest(c2.manifest); rows[2]['G_R'] = '0.5'; write_manifest(c2.manifest, rows)
        neg('manifest edited without updating the frozen hash', manifest_hash, 'A2-F2 manifest SHA-256')

        def changed_comparator(p, c2):
            f = c2.control_root / 'a0.5' / 'seed_122' / 'standard' / 'round_probs.npz'
            f.write_bytes(f.read_bytes() + b'\0')
        neg('existing control run changed since A2-F2', changed_comparator, 'changed since A2-F2')

        def existing_output_no_log(p, c2):
            (c2.r_runs_root / 'a0.2' / 'seed_112').mkdir(parents=True)
        neg('existing output folder without a run log (ambiguous)', existing_output_no_log, 'output folder exists without a run log')

        # ---------------- launcher execute (fake trainer) and interruption policy
        os.environ['FAKE_CONTROL_ROOT'] = str(cfg.control_root)
        exec_root = tmp / 'exec'
        shutil.copytree(base_root, exec_root)
        pe_ = exec_root / 'proj'
        ce = cfg_for(pe_, lab)
        os.environ['FAKE_CONTROL_ROOT'] = str(ce.control_root)
        rc, rep = launch(ce, tmp, '--execute')
        logs = sorted(ce.log_dir.glob('random4_*.log'))
        check('execute with the fake trainer: 24 runs, all EXIT CODE 0', rc == 0 and len(logs) == 24 and all(C.parse_log(l)['exits'] == [0] for l in logs), rep[-300:])
        lg0 = logs[0].read_text(encoding='utf-8')
        check('run log records cell, partition/schedule hashes, script hash before/after, env, timestamps, command',
              all(t in lg0 for t in ('CELL alpha=', 'PARTITION ', 'SCHEDULE ', 'verified immediately before launch', 'TRAINING_SCRIPT_SHA256_AFTER',
                                     'ENV {', 'START_UTC', 'END_UTC', 'COMMAND ')))
        check('launcher console output saved to a new file in the log folder', len(list(ce.log_dir.glob('launcher_console_*.txt'))) == 1)
        rc, rep = launch(ce, tmp)
        check('complete outputs present: refused without --resume-batch', rc == 2 and 'existing complete outputs' in rep, rep[-200:])
        rc, rep = launch(ce, tmp, '--resume-batch')
        check('complete outputs with --resume-batch: dry run passes, 0 runs to launch', rc == 0 and '0 runs to launch' in rep, rep[-200:])

        # verifier positive
        rc, vrep_path, vtxt = verify(ce, tmp)
        check('verifier passes all 24 fake runs', rc == 0 and 'ALL PASSED: True' in vtxt, vtxt[-400:])

        # analysis positive with exact expected primary values
        outd = tmp / 'analysis_ok'
        rc = quiet(AN.main, ['--verifier-report', str(vrep_path), '--out-dir', str(outd)], cfg=ce)
        prim = json.loads((outd / 'random4_primary.json').read_text()) if rc == 0 else {}
        with np.load(ce.control_root / 'a0.2' / 'seed_92' / 'standard' / 'labels_and_split.npz') as L_:
            yev = L_['y_val'][L_['ev_idx']].astype(np.float64)
        exp = []
        for s in C.SEEDS:
            v = []
            for a in C.ALPHAS:
                with np.load(ce.h_root / f'a{a}' / f'seed_{s}' / 'standard' / 'round_probs.npz') as zh, \
                        np.load(ce.r_runs_root / f'a{a}' / f'seed_{s}' / 'standard' / 'round_probs.npz') as zr:
                    v.append(np.mean([np.mean(zh['probs_eval'][t], dtype=np.float64) - np.mean(zr['probs_eval'][t], dtype=np.float64) for t in range(20, 40)]))
            exp.append(np.mean(v))
        got = [prim['per_seed'][str(s)] for s in C.SEEDS] if prim else []
        check('analysis: per-seed Delta_s equals an independent computation (max diff < 1e-12)',
              bool(got) and max(abs(x - y) for x, y in zip(got, exp)) < 1e-12, f'{got[:2]} vs {exp[:2]}')
        check('analysis: all 8 Delta_s negative gives exact two-sided p = 2/256 and 8 negative seeds',
              bool(prim) and abs(prim['signflip_p'] - 2 / 256) < 1e-15 and prim['n_neg'] == 8)
        check('analysis: report states the symmetry assumption, policy interpretation and no-equivalence wording',
              rc == 0 and all(t in (outd / 'random4_report.txt').read_text() for t in ('symmetry assumption', 'POLICIES', 'not an equivalence margin', 'R = H sensitivity')))
        sec = read_manifest(outd / 'random4_secondary.csv') if rc == 0 else []
        check('analysis: secondary families (a)-(f) present', all(any(r['family'].startswith(f) for r in sec) for f in ('(a)', '(b)', '(d)', '(e)', '(f)')))
        check('analysis: associations reported (law vs zero predictor, removed share, G)',
              rc == 0 and all(k in json.loads((outd / 'random4_associations.json').read_text()) for k in ('RMSE_difference_law_minus_zero', 'pearson_D_R_vs_removed_share_R', 'mean_removed_share_R')))
        rc2 = quiet(AN.main, ['--verifier-report', str(vrep_path), '--out-dir', str(outd)], cfg=ce)
        check('analysis refuses an existing out-dir', rc2 == 2)
        badrep = tmp / 'bad_verifier.txt'
        badrep.write_text(vtxt.replace('PASS  ', 'FAIL  ', 1).replace('ALL PASSED: True', 'ALL PASSED: False'), encoding='utf-8')
        check('analysis refuses a verifier report with failures', quiet(AN.main, ['--verifier-report', str(badrep), '--out-dir', str(tmp / 'an_bad')], cfg=ce) == 2)

        # ---------------- verifier negative tests (clones of the executed world)
        def vneg(name, mutate):
            p = clone(exec_root, tmp, 'v_' + str(abs(hash(name)) % 10 ** 8))
            c2 = cfg_for(p, lab)
            mutate(c2)
            r, _, t = verify(c2, tmp)
            check(f'verifier rejects: {name}', r == 1 and 'ALL PASSED: False' in t, t[-200:])

        def rcfg_edit(c2, cell, fn):
            f = c2.r_runs_root / f'a{cell[0]}' / f'seed_{cell[1]}' / 'config.json'
            d = json.loads(f.read_text()); fn(d); f.write_text(json.dumps(d))
        vneg('seed swapped in the R run config', lambda c2: rcfg_edit(c2, ('0.2', 92), lambda d: d['args'].__setitem__('seed', 102)))
        vneg('R run used the identical-content schedule of another cell (path mismatch)', lambda c2: rcfg_edit(
            c2, ('0.5', 152), lambda d: d['args'].__setitem__('schedule_file', str(Path('phase2_baseline_validation/brfss_2025/results_alpha_random4/a1/schedule_seed132_random4_k4_r21-40.json')))))
        vneg('R run partition path swapped', lambda c2: rcfg_edit(c2, ('1', 92), lambda d: d['args'].__setitem__(
            'partition_file', str(Path('phase2_baseline_validation/brfss_2025/results_alpha_confirm/a1/brfss_client_partitions_seed102.npz')))))
        vneg('changed training argument (lr) in the R run', lambda c2: rcfg_edit(c2, ('0.5', 92), lambda d: d['args'].__setitem__('lr', 0.01)))
        vneg('test data loaded', lambda c2: rcfg_edit(c2, ('0.5', 102), lambda d: d.__setitem__('test_data_loaded', True)))

        def probs_edit(c2, cell, fn):
            f = c2.r_runs_root / f'a{cell[0]}' / f'seed_{cell[1]}' / 'standard' / 'round_probs.npz'
            with np.load(f) as z:
                pe, pf, rr = z['probs_eval'].copy(), z['probs_fit'].copy(), z['rounds'].copy()
            pe, pf, rr = fn(pe, pf, rr)
            f.unlink()
            np.savez_compressed(f, probs_eval=pe, probs_fit=pf, rounds=rr)
        vneg('non-finite saved probabilities', lambda c2: probs_edit(c2, ('1', 122), lambda pe, pf, rr: (np.where(np.arange(pe.size).reshape(pe.shape) == 5, np.nan, pe).astype(np.float32), pf, rr)))
        vneg('incomplete arrays (59 rounds)', lambda c2: probs_edit(c2, ('1', 142), lambda pe, pf, rr: (pe[:59], pf[:59], rr[:59])))
        vneg('pre-outage round differs from the control (FIT half)', lambda c2: probs_edit(c2, ('0.2', 132), lambda pe, pf, rr: (pe, np.where(np.arange(pf.size).reshape(pf.shape) == 7, pf + np.float32(1e-6), pf).astype(np.float32), rr)))

        def hist_edit(c2):
            f = c2.r_runs_root / 'a0.2' / 'seed_152' / 'standard' / 'history.csv'
            lines = f.read_text().splitlines(); parts = lines[30].split(','); parts[2] = '0 1 2 3 4 5 6 7 8 9'; lines[30] = ','.join(parts)
            f.write_text('\n'.join(lines) + '\n')
        vneg('availability in an outage round not equal to the schedule', hist_edit)

        def hist_trunc(c2):
            f = c2.r_runs_root / 'a0.5' / 'seed_132' / 'standard' / 'history.csv'
            lines = f.read_text().splitlines(); f.write_text('\n'.join(lines[:-1]) + '\n')
        vneg('history with 59 rounds', hist_trunc)
        vneg('missing checkpoint file', lambda c2: (c2.r_runs_root / 'a1' / 'seed_152' / 'standard' / 'ckpt_r45.pt').unlink())

        def log_hash(c2):
            f = c2.log_dir / 'random4_a1_seed162.log'
            f.write_text(f.read_text().replace(c2.training_script_sha, 'f' * 64))
        vneg('run log records a wrong training-script hash', log_hash)

        def comp_change(c2):
            f = c2.h_root / 'a0.2' / 'seed_92' / 'config.json'; f.write_text(f.read_text() + ' ')
        vneg('original H comparator changed', comp_change)

        # ---------------- interruption policy
        p = clone(exec_root, tmp, 'intr')
        ci = cfg_for(p, lab)
        os.environ['FAKE_CONTROL_ROOT'] = str(ci.control_root)
        cell_lg = ci.log_dir / 'random4_a0.5_seed122.log'
        cell_sd = ci.r_runs_root / 'a0.5' / 'seed_122'
        t = cell_lg.read_text().split('\nEND_UTC')[0]
        cell_lg.write_text(t + '\n')                                          # no EXIT CODE: interrupted
        (cell_sd / 'standard' / 'summary.json').unlink()                       # partial outputs
        rc, rep = launch(ci, tmp, '--resume-batch')
        check('interrupted attempt: refused without --archive-interrupted', rc == 2 and 'interrupted attempts' in rep, rep[-200:])
        before = {q.relative_to(cell_sd).as_posix(): sha(q) for q in cell_sd.rglob('*') if q.is_file()}
        rc, rep = launch(ci, tmp, '--resume-batch', '--execute', '--archive-interrupted', 'test: simulated shutdown')
        arch = list(ci.archive_root.glob('a0.5_seed122_attempt1_*'))
        rec = json.loads((arch[0] / 'archive_record.json').read_text()) if arch else {}
        moved = {k_.split('/', 1)[1]: v for k_, v in rec.get('file_sha256', {}).items() if k_.startswith('seed_dir/')}
        check('interrupted attempt archived (never deleted) to a unique attempt path with a record and verified hashes',
              rc == 0 and len(arch) == 1 and moved == before and rec.get('operator_note') == 'test: simulated shutdown'
              and (arch[0] / 'run.log').exists(), rep[-300:])
        check('interrupted cell restarted from round 1 and completed; other cells skipped',
              C.classify(ci, [c for c in C.load_cells(ci) if c.key == ('0.5', 122)][0])[0] == 'complete' and rep.count('complete, skipped') == 23)
        t = cell_lg.read_text().split('\nEND_UTC')[0]
        cell_lg.write_text(t + '\n')
        (cell_sd / 'standard' / 'summary.json').unlink()
        rc, rep = launch(ci, tmp, '--resume-batch', '--execute', '--archive-interrupted', 'second')
        check('second interruption archived as attempt 2 (earlier archive untouched)',
              rc == 0 and len(list(ci.archive_root.glob('a0.5_seed122_attempt2_*'))) == 1 and (arch[0] / 'archive_record.json').exists())
        lgf = ci.log_dir / 'random4_a1_seed92.log'
        lgf.write_text(lgf.read_text().replace('EXIT CODE 0', 'EXIT CODE 1'))
        rc, rep = launch(ci, tmp, '--resume-batch', '--execute', '--archive-interrupted', 'x')
        check('failed run (EXIT CODE 1): refused even with --archive-interrupted', rc == 2 and 'failed' in rep and 'a1 s92' in rep, rep[-250:])
        lgf.write_text(lgf.read_text().replace('EXIT CODE 1', 'EXIT CODE 0'))
        (ci.r_runs_root / 'a1' / 'seed_92' / 'standard' / 'round_probs.npz').unlink()
        rc, rep = launch(ci, tmp, '--resume-batch')
        check('EXIT CODE 0 but outputs incomplete: ambiguous, refused', rc == 2 and 'ambiguous' in rep, rep[-250:])
        lg2 = ci.log_dir / 'random4_a1_seed102.log'
        lg2.write_text(lg2.read_text() + 'EXIT CODE 0\n')
        rc, rep = launch(ci, tmp, '--resume-batch')
        check('two EXIT CODE lines: ambiguous, refused', rc == 2 and 'more than one EXIT CODE' in rep, rep[-250:])

        # crash path: the batch stops at the first non-zero exit
        p = clone(base_root, tmp, 'crash')
        cc = cfg_for(p, lab)
        os.environ['FAKE_CONTROL_ROOT'] = str(cc.control_root)
        os.environ['FAKE_MODE'] = 'crash'
        rc, rep = launch(cc, tmp, '--execute')
        os.environ.pop('FAKE_MODE')
        logs = sorted(cc.log_dir.glob('random4_*.log'))
        check('trainer failure: batch stops after the first run (exit 3 logged), nothing retried', rc == 1 and len(logs) == 1 and C.parse_log(logs[0])['exits'] == [3], rep[-200:])
        rc, rep = launch(cc, tmp)
        check('after a failure the next preflight refuses (failed state never auto-rerun)', rc == 2 and 'failed' in rep)

        rp = tmp / 'exists.txt'; rp.write_text('x')
        check('launcher refuses an existing report file', quiet(LAUNCH.main, ['--report', str(rp)], cfg=cfg) == 2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for ok, name, detail in RES:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  [{detail}]' if detail and not ok else ''))
    nf = sum(1 for ok, _, _ in RES if not ok)
    print(f'\n{len(RES)} tests, {nf} failed')
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
