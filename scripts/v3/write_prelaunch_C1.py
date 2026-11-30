"""Protocol v3: writes results_v3/C1/C1_prelaunch_record.json after the freeze and after the partitions exist, before
any C1 run: SHA-256 of the protocol (must match v3_freeze_record.json), of every v3 script and of every input in
run_C1_batch.input_paths() (data, E, model, make_alpha_partitions.py, partition record, v1 EVAL split, clarification
log, and per cell the Dirichlet partition, hold-out file, partition-info and outage-schedule files; the last two are
kept, hashed and not used). Refuses if the record exists or the batch has started, if the protocol does not match the
freeze record, if make_alpha_partitions.py differs from its recorded hash, or if any per-cell file differs from
partition_record.json.
--dry-run ROOT (pre-freeze dry run only): all project-root paths re-based to ROOT (run_C1_batch.rebase)."""
import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
IST = timezone(timedelta(hours=5, minutes=30))
CELL_FILES = (('dirichlet', 'dirichlet_sha256'), ('holdout', 'holdout_sha256'),
              ('partition_info', 'partition_info_sha256'), ('schedule', 'schedule_sha256'))


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    drv = load('run_C1_batch')
    if a.dry_run is not None:
        drv.rebase(a.dry_run)
    C1, rec_file = drv.C1, drv.PRELAUNCH
    if rec_file.exists() or any((C1 / x).exists() for x in ('run_log.json', 'logs', 'runs', 'analysis')):
        print('REFUSED: pre-launch record exists or the batch has started'); return 2
    frz = json.loads(drv.FREEZE.read_text(encoding='utf-8'))
    psha = drv.sha256(drv.BRFSS / frz['protocol_file'])
    if psha != frz['sha256']:
        print('REFUSED: protocol does not match v3_freeze_record.json'); return 3
    ins = drv.inputs()
    mp = load('make_v3_partitions')
    if ins['make_alpha_partitions.py'] != mp.GEN_SHA256:
        print('REFUSED: make_alpha_partitions.py differs from its recorded hash'); return 4
    prec = json.loads((drv.V3 / 'partitions' / 'partition_record.json').read_text())
    if bool(prec.get('dry_run')) != drv.DRY_RUN:
        print('REFUSED: partition record dry_run flag does not match this mode'); return 5
    bad = [f'{k} a{al}/seed{s}' for al in drv.ALPHAS for s in drv.SEEDS for k, f in CELL_FILES
           if ins[f'{k} a{al}/seed{s}'] != prec['cells'][f'a{al}/seed{s}'][f]]
    if bad:
        print('REFUSED: partition files differ from partition_record.json:', bad[:5]); return 5
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), 'dry_run': drv.DRY_RUN,
           'protocol_file': frz['protocol_file'], 'protocol_sha256': psha, 'freeze_record_sha256': drv.sha256(drv.FREEZE),
           'scripts': {k: drv.sha256(HERE / k) for k in drv.SCRIPTS},
           'clarification_log.md': ins['clarification_log.md'],
           'partitions_match_partition_record': True, 'inputs': ins}
    C1.mkdir(parents=True, exist_ok=True)
    rec_file.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v if k != 'inputs' else f'{len(v)} files') for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
