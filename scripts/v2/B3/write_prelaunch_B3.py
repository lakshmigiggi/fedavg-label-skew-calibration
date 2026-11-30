"""Writes B3_prelaunch_record.json: SHA-256 of every B3 script and input (including the natural-partition file, its
builder and record, and the deviation/clarification log as it stood before launch). Refuses if the batch has started
or the record exists, if the protocol does not match its freeze record, or if the partition record does not confirm
the pre-freeze facts or does not match the partition file."""
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
CBM = Path(r'F:\Research_work2\cbm_v10')
IST = timezone(timedelta(hours=5, minutes=30))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    if any((HERE / x).exists() for x in ('run_log.json', 'logs', 'runs', 'analysis', 'B3_prelaunch_record.json')):
        print('REFUSED: B3 batch already started or record exists'); return 2
    spec = importlib.util.spec_from_file_location('analyze_B3', HERE / 'analyze_B3.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    if sha256(CBM / 'protocol_v2.md') != frz['sha256']:
        print('REFUSED: protocol does not match freeze record'); return 3
    paths = mod.prelaunch_inputs()
    ins = {k: sha256(p) for k, p in sorted(paths.items())}
    prec = json.loads(paths['natural_partition_record.json'].read_text())
    if not (prec['matches_prefreeze_facts'] is True and prec['partition_sha256'] == ins['natural_partition.npz']
            and prec['script_sha256'] == ins['make_B3_partition.py']):
        print('REFUSED: partition record does not confirm the pre-freeze facts or does not match the files'); return 4
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_v2.md': ins['protocol_v2.md'], 'v2_freeze_record.json': ins['v2_freeze_record.json'],
           'train_B3.py': sha256(HERE / 'train_B3.py'), 'analyze_B3.py': sha256(HERE / 'analyze_B3.py'),
           'run_B3_batch.py': sha256(HERE / 'run_B3_batch.py'), 'write_prelaunch_B3.py': sha256(Path(__file__)),
           'make_B3_partition.py': ins['make_B3_partition.py'],
           'deviation_log.md_at_prelaunch': sha256(HERE / 'deviation_log.md'),
           'brfss_processed.npz': ins['brfss_processed.npz'], 'E_2023_processed.npz': ins['E_2023_processed.npz'],
           'model.py': ins['model.py'], 'natural_partition.npz': ins['natural_partition.npz'],
           'partition_matches_prefreeze_facts': True, 'inputs': ins}
    (HERE / 'B3_prelaunch_record.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v if k != 'inputs' else f'{len(v)} files') for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
