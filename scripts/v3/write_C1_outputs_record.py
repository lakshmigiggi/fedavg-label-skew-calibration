"""Protocol v3: after analyze_C1.py has run once, writes results_v3/C1/C1_analysis_outputs_record.json with the SHA-256
of every file in analysis/, run_log.json and the analysis console log (if saved as analyze_C1_console.log). Refuses if
the record exists, if analyze_C1.py differs from the pre-launch record, if the decision file names another script, or
if the dry-run flags of the pre-launch record and decision file do not match the mode.
--dry-run ROOT (pre-freeze dry run only): results_v3/ is taken under ROOT."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
C1 = HERE.parent / 'results_v3' / 'C1'
IST = timezone(timedelta(hours=5, minutes=30))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    c1, dry = C1, a.dry_run is not None
    if dry:
        root = a.dry_run.resolve()
        if 'results_v3' in root.parts or root == HERE.parent or HERE.parent in root.parents:
            print('REFUSED: --dry-run root must be outside the project root'); return 2
        c1 = root / 'results_v3' / 'C1'
    out = c1 / 'C1_analysis_outputs_record.json'
    if out.exists():
        print('REFUSED: record exists'); return 2
    pre = json.loads((c1 / 'C1_prelaunch_record.json').read_text(encoding='utf-8'))
    d = json.loads((c1 / 'analysis' / 'C1_H5_H6_and_decision.json').read_text())
    if sha256(HERE / 'analyze_C1.py') != pre['scripts']['analyze_C1.py'] or d['script_sha256'] != pre['scripts']['analyze_C1.py']:
        print('REFUSED: analysis script hash mismatch'); return 3
    if bool(pre.get('dry_run', False)) != dry or bool(d.get('dry_run', False)) != dry:
        print('REFUSED: dry-run flags do not match this mode'); return 4
    files = sorted(p for p in (c1 / 'analysis').iterdir() if p.is_file()) + [c1 / 'run_log.json']
    con = c1 / 'analyze_C1_console.log'
    if con.exists():
        files.append(con)
    rec = {'written_IST': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'), 'dry_run': dry,
           'analysis_script_sha256': d['script_sha256'], 'analysis_run_at_IST': d['run_at'],
           'prelaunch_record_sha256': sha256(c1 / 'C1_prelaunch_record.json'),
           'outputs_sha256': {p.relative_to(c1).as_posix(): sha256(p) for p in files}}
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
