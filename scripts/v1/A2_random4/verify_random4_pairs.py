"""G-R3 verifier for the 24 random-four (R) runs (Amendment A2 v1.0, gate V6 and V0). Read-only; trains nothing.

Per cell (bound by alpha, seed, partition path+hash, schedule path+hash):
  run log: G-R2 header, exactly one EXIT CODE 0, training-script SHA-256 before and after = frozen, logged partition/schedule
           hashes = manifest;
  files:   all expected outputs present (config, history, round_probs, labels_and_split, summary, round_calibration,
           client_round_stats, six checkpoints - checkpoints are not opened);
  config:  script name; seed; partition_file / schedule_file / out_root = the bound paths; partition/schedule SHA-256 = manifest;
           every other training argument identical to the matched H run; data hash, Python/torch/numpy versions and torch
           threads identical to H; test_data_loaded False; client sizes and positive rates identical to the control;
  history: 60 rows, rounds 1..60; rounds 21-40 available = the frozen R complement; all 10 clients otherwise; key metric
           columns finite;
  arrays:  round_probs keys, shapes (60, n_EVAL) and (60, n_FIT), rounds 1..60, finite, within [0, 1];
           labels_and_split hash = frozen and identical to the control;
           rounds 1-20 probs_eval AND probs_fit bit-identical to the matched existing control;
  comparators: H and control round_probs/config unchanged since A2-F2.
Writes one NEW report file (--report). Exit code 0 only if every check passes.
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_common as C  # noqa: E402

HIST_FINITE = ('pcr_mean_pred', 'pcr_ece', 'pcr_brier', 'validation_brier', 'validation_ece', 'validation_mean_pred', 'mean_client_loss')
ARG_EXCEPT = ('schedule_file', 'out_root')


def verify_cell(cfg, c, chk):
    t = c.tag
    sd, lg = C.seed_dir(cfg, c), C.log_path(cfg, c)
    if not chk(sd.is_dir() and lg.is_file(), f'{t}: output folder and run log exist'):
        return
    info = C.parse_log(lg)
    chk(info['has_header'] and info['exits'] == [0], f'{t}: run log has the G-R2 header and exactly one EXIT CODE 0', str(info['exits']))
    txt = info['text']
    chk(f'sha256={cfg.training_script_sha} (verified immediately before launch)' in txt
        and f'TRAINING_SCRIPT_SHA256_AFTER {cfg.training_script_sha}' in txt, f'{t}: log records the frozen training-script SHA-256 before and after')
    chk(f'sha256={c.partition_sha}' in txt and f'{cfg.rel(c.schedule)} sha256={c.schedule_sha}' in txt,
        f'{t}: log records the bound partition and schedule (path + SHA-256)')
    missing = [f for f in C.RUN_FILES if not (sd / f).is_file()]
    if not chk(not missing, f'{t}: all expected output files present', str(missing)):
        return
    cfgR = json.loads((sd / 'config.json').read_text(encoding='utf-8'))
    cfgH = json.loads((c.h_run / 'config.json').read_text(encoding='utf-8'))
    cfgC = json.loads((c.control_run / 'config.json').read_text(encoding='utf-8'))
    a = cfgR.get('args', {})
    chk(cfgR.get('script') == 'run_fedavg_control_v8.py', f'{t}: config script name')
    chk(a.get('seed') == c.seed, f'{t}: seed identity', str(a.get('seed')))
    chk(os.path.normcase(str(a.get('partition_file'))) == os.path.normcase(cfg.rel(c.partition))
        and cfgR.get('partition_sha256') == c.partition_sha, f'{t}: partition identity (path + SHA-256)')
    chk(os.path.normcase(str(a.get('schedule_file'))) == os.path.normcase(cfg.rel(c.schedule))
        and cfgR.get('schedule_sha256') == c.schedule_sha, f'{t}: schedule identity (path + SHA-256)', str(a.get('schedule_file')))
    chk(os.path.normcase(str(a.get('out_root'))) == os.path.normcase(cfg.rel(C.out_root(cfg, c))), f'{t}: out_root is the bound R root')
    diff = sorted(k for k in set(a) | set(cfgH['args']) if k not in ARG_EXCEPT and a.get(k) != cfgH['args'].get(k))
    chk(not diff, f'{t}: every other training argument identical to the matched H run', str(diff))
    same = [k for k in ('data_sha256', 'python', 'torch', 'numpy', 'torch_threads') if cfgR.get(k) != cfgH.get(k)]
    chk(not same, f'{t}: data hash, versions and torch threads identical to H', str(same))
    chk(cfgR.get('test_data_loaded') is False and a.get('no_test') is True, f'{t}: no test data loaded')
    chk(cfgR.get('client_sizes') == cfgC.get('client_sizes') and cfgR.get('client_positive_rate') == cfgC.get('client_positive_rate'),
        f'{t}: client sizes and positive rates identical to the control')
    with open(sd / 'standard' / 'history.csv', newline='', encoding='utf-8') as f:
        hist = list(csv.DictReader(f))
    ok_rows = chk(len(hist) == 60 and [int(r['round']) for r in hist] == list(range(1, 61)), f'{t}: history has 60 rounds 1..60', str(len(hist)))
    if ok_rows:
        av = [sorted(int(x) for x in r['available_clients'].split()) for r in hist]
        chk(all(av[r - 1] == (c.available if r in C.OUTAGE_ROUNDS else list(range(10))) for r in range(1, 61)),
            f'{t}: availability = frozen R complement in rounds 21-40, all 10 clients otherwise')
        bad = [(r['round'], k) for r in hist for k in HIST_FINITE if not math.isfinite(float(r[k]))]
        chk(not bad, f'{t}: key history metrics finite', str(bad[:5]))
    lab_sha = C.sha256(sd / 'standard' / 'labels_and_split.npz')
    chk(lab_sha == cfg.labels_sha and lab_sha == C.sha256(c.control_run / 'standard' / 'labels_and_split.npz'),
        f'{t}: labels_and_split hash frozen and identical to the control')
    with np.load(sd / 'standard' / 'labels_and_split.npz', allow_pickle=False) as L:
        n_ev, n_fit = len(L['ev_idx']), len(L['fit_idx'])
    with np.load(sd / 'standard' / 'round_probs.npz', allow_pickle=False) as z, \
            np.load(c.control_run / 'standard' / 'round_probs.npz', allow_pickle=False) as zc:
        keys_ok = chk(set(z.files) == {'probs_eval', 'probs_fit', 'rounds'}, f'{t}: round_probs keys', str(z.files))
        if not keys_ok:
            return
        pe, pf, rr = z['probs_eval'], z['probs_fit'], z['rounds']
        shp = chk(pe.shape == (60, n_ev) and pf.shape == (60, n_fit) and rr.tolist() == list(range(1, 61)),
                  f'{t}: round_probs shapes (60, {n_ev}) / (60, {n_fit}) and rounds 1..60', f'{pe.shape} {pf.shape}')
        chk(np.isfinite(pe).all() and np.isfinite(pf).all() and pe.min() >= 0 and pe.max() <= 1 and pf.min() >= 0 and pf.max() <= 1,
            f'{t}: probabilities finite and within [0, 1]')
        if shp:
            chk(np.array_equal(pe[:20], zc['probs_eval'][:20]) and np.array_equal(pf[:20], zc['probs_fit'][:20]),
                f'{t}: rounds 1-20 probs_eval and probs_fit bit-identical to the matched control')
    for nm, p, h in (('H round_probs', c.h_run / 'standard' / 'round_probs.npz', c.row['H_round_probs_sha256']),
                     ('H config', c.h_run / 'config.json', c.row['H_config_sha256']),
                     ('control round_probs', c.control_run / 'standard' / 'round_probs.npz', c.row['control_round_probs_sha256']),
                     ('control config', c.control_run / 'config.json', c.row['control_config_sha256'])):
        chk(C.sha256(p) == h, f'{t}: comparator {nm} unchanged since A2-F2')


def main(argv=None, cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', required=True, help='NEW report file')
    ap.add_argument('--g1a-input-manifest', default=None, help='optional: recheck every hash in the G1a input manifest (V0)')
    a = ap.parse_args(argv)
    cfg = cfg or C.real_config()
    rep = Path(a.report)
    if rep.exists():
        print(f'refusing: report exists: {rep}')
        return 2
    lines = []

    def chk(cond, msg, detail=''):
        lines.append(f"{'PASS' if cond else 'FAIL'}  {msg}" + (f'  [{detail}]' if detail and not cond else ''))
        return bool(cond)

    try:
        C.verify_frozen_files(cfg)
        chk(True, 'frozen hashes: amendment, addendum, manifest, G-C1 listing, training script, frozen launcher')
        cells = C.load_cells(cfg)
        chk(len(cells) == 24, '24 cells bound; partitions, schedules and comparators match the frozen manifest')
        for c in cells:
            verify_cell(cfg, c, chk)
        if a.g1a_input_manifest:
            with open(a.g1a_input_manifest, newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            bad = [r['path'] for r in rows if C.sha256(cfg.project / r['path']) != r['sha256']]
            chk(not bad, f'V0: all {len(rows)} files of the original 48 runs unchanged (G1a input manifest)', str(bad[:3]))
    except C.Refuse as e:
        chk(False, f'REFUSED: {e}')
    nf = sum(1 for x in lines if x.startswith('FAIL'))
    lines.append(f'\n{len(lines)} checks, {nf} failed. ALL PASSED: {nf == 0}')
    with open(rep, 'x', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(lines[-1].strip())
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
