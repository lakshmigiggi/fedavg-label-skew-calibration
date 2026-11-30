"""Protocol v4: after a block's analysis script has run once, writes results_v4/<block>/<block>_outputs_record.json with
the SHA-256 of every file in the block's output folder (and, for D2, run_log.json and the console log if saved).
Refuses if the record exists, if the analysis script differs from the v4 freeze record (and, for D2, the pre-launch
record), if the decision file names another script, or if dry-run flags disagree with the mode.
  write_v4_outputs_record.py --block D1|D2|D3|D4|D5 [--dry-run ROOT]"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)

BLOCKS = {'D1': ('synthetic_D1.py', 'output', 'D1_summary.json'),
          'D2': ('analyze_D2.py', 'analysis', 'D2_H7_H8_and_decision.json'),
          'D3': ('analyze_D3_subgroups.py', 'output', 'D3_summary.json'),
          'D4': ('analyze_D4_outage.py', 'output', 'D4_summary.json'),
          'D5': ('redraw_fig3.py', 'output', 'D5_record.json')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', required=True, choices=sorted(BLOCKS))
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    script, sub, decision = BLOCKS[a.block]
    bdir = P[a.block]
    out = bdir / f'{a.block}_outputs_record.json'
    if out.exists():
        print('REFUSED: record exists'); return 2
    frz = json.loads(P['freeze'].read_text(encoding='utf-8'))
    d = json.loads((bdir / sub / decision).read_text(encoding='utf-8'))
    me = core.sha256(HERE / script)
    if me != frz['scripts_sha256'].get(script) or d.get('script_sha256') != me:
        print('REFUSED: analysis script hash mismatch'); return 3
    if bool(frz.get('dry_run', False)) != P['dry_run'] or bool(d.get('dry_run', False)) != P['dry_run']:
        print('REFUSED: dry-run flags do not match this mode'); return 4
    files = sorted(p for p in (bdir / sub).rglob('*') if p.is_file())
    extra = {}
    if a.block == 'D2':
        pre = json.loads((bdir / 'D2_prelaunch_record.json').read_text(encoding='utf-8'))
        if pre['scripts'].get(script) != me or bool(pre.get('dry_run', False)) != P['dry_run']:
            print('REFUSED: D2 pre-launch record disagrees'); return 3
        files.append(bdir / 'run_log.json')
        extra['prelaunch_record_sha256'] = core.sha256(bdir / 'D2_prelaunch_record.json')
    con = bdir / f'{Path(script).stem}_console.log'
    if con.exists():
        files.append(con)
    rec = {'written_IST': core.now_ist(), 'block': a.block, 'dry_run': P['dry_run'], 'analysis_script': script,
           'analysis_script_sha256': me, 'analysis_run_at_IST': d.get('run_at'),
           'freeze_record_sha256': core.sha256(P['freeze']), **extra,
           'outputs_sha256': {p.relative_to(bdir).as_posix(): core.sha256(p) for p in files}}
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
