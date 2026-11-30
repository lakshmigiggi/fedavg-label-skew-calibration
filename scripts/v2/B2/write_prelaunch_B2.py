"""Writes B2_prelaunch_record.json: SHA-256 of every B2 script and input, recorded before the B2 batch is launched.
Refuses if the batch has started (run_log.json, logs/ or runs/ exists)."""
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
BRFSS = V2.parent
SCAFFOLD = BRFSS.parents[1]
CBM = Path(r'F:\Research_work2\cbm_v10')
IST = timezone(timedelta(hours=5, minutes=30))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    if any((HERE / x).exists() for x in ('run_log.json', 'logs', 'runs', 'analysis')):
        print('REFUSED: B2 batch already started'); return 2
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_v2.md': sha256(CBM / 'protocol_v2.md'), 'v2_freeze_record.json': sha256(CBM / 'v2_freeze_record.json'),
           'protocol_matches_freeze_record': sha256(CBM / 'protocol_v2.md') == frz['sha256'],
           'train_B2.py': sha256(HERE / 'train_B2.py'), 'analyze_B2.py': sha256(HERE / 'analyze_B2.py'),
           'run_B2_batch.py': sha256(HERE / 'run_B2_batch.py'), 'write_prelaunch_B2.py': sha256(Path(__file__)),
           'brfss_processed.npz': sha256(BRFSS / 'results_validation' / 'brfss_processed.npz'),
           'preprocessor.joblib': sha256(BRFSS / 'results_validation' / 'preprocessor.joblib'),
           'E_2023_processed.npz': sha256(V2 / 'data' / 'E_2023_processed.npz'),
           'prep_E_2023.py': sha256(V2 / 'data' / 'prep_E_2023.py'),
           'model.py': sha256(SCAFFOLD / 'src' / 'model.py'),
           'make_alpha_partitions.py': sha256(BRFSS / 'make_alpha_partitions.py'),
           'partitions': {f'a{a}/seed{s}': sha256(V2 / 'partitions' / f'a{a}' / f'brfss_client_partitions_seed{s}.npz')
                          for a in ('0.2', '0.5', '1') for s in (202, 212, 222, 232, 242, 252, 262, 272)}}
    if not rec['protocol_matches_freeze_record']:
        print('REFUSED: protocol does not match freeze record'); return 3
    (HERE / 'B2_prelaunch_record.json').write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: (v if k != 'partitions' else f'{len(v)} files') for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
