"""Protocol v4: writes results_v4/D2/D2_prelaunch_record.json after the freeze and after the covariate partition exists,
before any D2 run: SHA-256 of the protocol (must match v4_freeze_record.json), of every v4 script (must match the
freeze record) and of every input in run_D2_batch.input_paths() (data, E, model, preprocessor, metadata, partition
record, covariate partition, v1 EVAL split, clarification_log_v4.md, check_proposition.py, the 20 hold-out files).
Refuses if the record
exists or the batch has started, if the protocol or any script differs from the freeze record, if the partition or any
hold-out file differs from partition_record.json, or if dry-run flags disagree with the mode.
--dry-run ROOT (pre-freeze dry run only)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    drv = core.load_module('run_D2_batch')
    D2 = P['D2']
    rec_file = D2 / 'D2_prelaunch_record.json'
    if rec_file.exists() or any((D2 / x).exists() for x in ('run_log.json', 'logs', 'runs', 'analysis')):
        print('REFUSED: pre-launch record exists or the batch has started'); return 2
    frz = json.loads(P['freeze'].read_text(encoding='utf-8'))
    psha = core.sha256(P['root'] / frz['protocol_file'])
    if psha != frz['protocol_sha256']:
        print('REFUSED: protocol does not match v4_freeze_record.json'); return 3
    scripts = {k: core.sha256(HERE / k) for k in core.V4_SCRIPTS}
    bad = [k for k, v in scripts.items() if frz['scripts_sha256'].get(k) != v]
    if bad:
        print('REFUSED: scripts differ from the v4 freeze record:', bad); return 3
    if bool(frz.get('dry_run')) != P['dry_run']:
        print('REFUSED: freeze record dry_run flag does not match this mode'); return 5
    ins = drv.inputs(P)
    prec = json.loads((P['parts'] / 'partition_record.json').read_text())
    if bool(prec.get('dry_run')) != P['dry_run']:
        print('REFUSED: partition record dry_run flag does not match this mode'); return 5
    bad = ([] if ins['covariate_partition.npz'] == prec['partition_sha256'] else ['covariate_partition.npz'])
    bad += [f'holdout seed{s}' for s in drv.SEEDS if ins[f'holdout seed{s}'] != prec['seeds'][str(s)]['holdout_sha256']]
    if bad:
        print('REFUSED: partition files differ from partition_record.json:', bad[:5]); return 5
    rec = {'written_IST': core.now_ist(), 'dry_run': P['dry_run'], 'protocol_file': frz['protocol_file'],
           'protocol_sha256': psha, 'freeze_record_sha256': core.sha256(P['freeze']), 'scripts': scripts,
           'partitions_match_partition_record': True, 'inputs': ins}
    D2.mkdir(parents=True, exist_ok=True)
    rec_file.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v if k != 'inputs' else f'{len(v)} files') for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
