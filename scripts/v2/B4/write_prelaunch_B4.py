"""Writes B4_prelaunch_record.json: SHA-256 of every B4 script (train, analysis, driver, this writer, and the Holm script
results_v2/holm/holm_v2.py), the clarification log as it stood before launch, and every input (protocol, freeze record,
data, E, v1 split file, B2 pre-launch record and per-run table, the 24 Dirichlet partitions). Refuses if the batch has
started or the record exists, if the protocol does not match its freeze record, or if any partition differs from the hash
recorded before B2."""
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
    if any((HERE / x).exists() for x in ('run_log.json', 'logs', 'runs', 'analysis', 'B4_prelaunch_record.json')) \
            or (V2 / 'holm' / 'holm_results.json').exists():
        print('REFUSED: B4 batch already started or record exists'); return 2
    spec = importlib.util.spec_from_file_location('analyze_B4', HERE / 'analyze_B4.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    if sha256(CBM / 'protocol_v2.md') != frz['sha256']:
        print('REFUSED: protocol does not match freeze record'); return 3
    paths = mod.prelaunch_inputs()
    ins = {k: sha256(p) for k, p in sorted(paths.items())}
    b2 = json.loads(paths['B2_prelaunch_record.json'].read_text())
    parts = {k.split(' ', 1)[1]: v for k, v in ins.items() if k.startswith('partition ')}
    if len(parts) != 24 or any(b2['partitions'][k] != v for k, v in parts.items()):
        print('REFUSED: a Dirichlet partition differs from B2_prelaunch_record.json'); return 4
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_v2.md': ins['protocol_v2.md'], 'v2_freeze_record.json': ins['v2_freeze_record.json'],
           'train_B4.py': sha256(HERE / 'train_B4.py'), 'analyze_B4.py': sha256(HERE / 'analyze_B4.py'),
           'run_B4_batch.py': sha256(HERE / 'run_B4_batch.py'), 'write_prelaunch_B4.py': sha256(Path(__file__)),
           'holm_v2.py': sha256(V2 / 'holm' / 'holm_v2.py'),
           'deviation_log.md_at_prelaunch': sha256(HERE / 'deviation_log.md'),
           'brfss_processed.npz': ins['brfss_processed.npz'], 'E_2023_processed.npz': ins['E_2023_processed.npz'],
           'partitions': parts, 'partitions_match_B2_prelaunch_record': True, 'inputs': ins}
    (HERE / 'B4_prelaunch_record.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v if k not in ('inputs', 'partitions') else f'{len(v)} files') for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
