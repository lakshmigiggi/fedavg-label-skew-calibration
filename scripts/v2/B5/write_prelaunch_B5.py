"""Writes B5_prelaunch_record.json: SHA-256 of analyze_B5.py, the protocol and every B5 input, before the run.
Refuses if analysis/ or the record already exists. Uses analyze_B5.input_paths() so the lists cannot diverge."""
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
    if (HERE / 'analysis').exists() or (HERE / 'B5_prelaunch_record.json').exists():
        print('REFUSED: analysis/ or B5_prelaunch_record.json already exists'); return 2
    spec = importlib.util.spec_from_file_location('analyze_B5', HERE / 'analyze_B5.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    proto = sha256(CBM / 'protocol_v2.md')
    if proto != frz['sha256']:
        print('REFUSED: protocol does not match freeze record'); return 3
    paths = mod.input_paths()
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        print('REFUSED: missing inputs', missing[:10]); return 4
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_v2.md': proto, 'v2_freeze_record.json': sha256(CBM / 'v2_freeze_record.json'),
           'analyze_B5.py': sha256(HERE / 'analyze_B5.py'), 'write_prelaunch_B5.py': sha256(Path(__file__)),
           'design_choices_fixed_by_authors': {'round': 40, 'aggregation': 'per run; mean over alpha within seed; '
                                               'mean over 8 seeds with t-based 95% interval'},
           'inputs': {k: sha256(p) for k, p in sorted(paths.items())}}
    (HERE / 'B5_prelaunch_record.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v if k != 'inputs' else f'{len(v)} files') for k, v in rec.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
