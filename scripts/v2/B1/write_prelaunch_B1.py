"""Writes B1_prelaunch_record.json: SHA-256 of every B1 script and input (incl. the E3 runs taken from B2 and the
deviation/clarification log as it stood before launch). Refuses if the batch has started or the record exists, if the
protocol does not match its freeze record, or if any alpha-0.5 partition differs from B2_prelaunch_record.json."""
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
CBM = Path(r'F:\Research_work2\cbm_v10')
IST = timezone(timedelta(hours=5, minutes=30))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    if any((HERE / x).exists() for x in ('run_log.json', 'logs', 'runs', 'analysis', 'B1_prelaunch_record.json')):
        print('REFUSED: B1 batch already started or record exists'); return 2
    spec = importlib.util.spec_from_file_location('analyze_B1', HERE / 'analyze_B1.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    if sha256(CBM / 'protocol_v2.md') != frz['sha256']:
        print('REFUSED: protocol does not match freeze record'); return 3
    b2pre = json.loads((V2 / 'B2' / 'B2_prelaunch_record.json').read_text())
    paths = mod.prelaunch_inputs()
    ins = {k: sha256(p) for k, p in sorted(paths.items())}
    parts = {f'a0.5/seed{s}': ins[f'partition a0.5/seed{s}'] for s in mod.SEEDS}
    bad = [k for k, v in parts.items() if b2pre['partitions'][k] != v]
    if bad:
        print('REFUSED: partitions differ from B2 pre-launch record', bad); return 4
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_v2.md': ins['protocol_v2.md'], 'v2_freeze_record.json': ins['v2_freeze_record.json'],
           'train_B1.py': sha256(HERE / 'train_B1.py'), 'analyze_B1.py': sha256(HERE / 'analyze_B1.py'),
           'run_B1_batch.py': sha256(HERE / 'run_B1_batch.py'), 'write_prelaunch_B1.py': sha256(Path(__file__)),
           'deviation_log.md_at_prelaunch': sha256(HERE / 'deviation_log.md'),
           'brfss_processed.npz': ins['brfss_processed.npz'], 'E_2023_processed.npz': ins['E_2023_processed.npz'],
           'model.py': ins['model.py'], 'partitions': parts, 'partitions_match_B2_prelaunch': True, 'inputs': ins}
    (HERE / 'B1_prelaunch_record.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v if k not in ('inputs', 'partitions') else f'{len(v)} files') for k, v in rec.items()},
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
