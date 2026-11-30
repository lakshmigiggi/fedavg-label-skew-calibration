"""G-R2 launcher for the 24 random-four (R) runs (Amendment A2 v1.0, addendum A2-F2). DEFAULT: DRY RUN (no training).

Dry run (default): verifies every frozen hash, binds the 24 cells (alpha, seed, partition path+hash, schedule path+hash),
classifies every cell's run state, prints the exact commands and writes the report to --report (a NEW file).
--execute (requires the researcher's written G-R2 approval): runs the cells sequentially with the UNCHANGED training
script and frozen arguments. Each run log records the command, cell binding, all input hashes (re-verified immediately
before launch), environment and timestamps; the training-script hash is re-checked after every run. Stops at the first
non-zero exit code or any unexpected state. Launcher console output is also written to a new file in the log folder.

Interruption policy (A2 / G-R2 decision 3):
  planned      -> run.
  complete     -> refused unless --resume-batch (then skipped; never re-run).
  interrupted  -> (log has no EXIT CODE) refused unless --archive-interrupted "<note>": the partial output folder and its
                  log are MOVED (never deleted) to <archive_root>\\a<alpha>_seed<s>_attempt<k>_<UTC>\\ (created exclusively,
                  never overwritten), file hashes are recorded before and verified after the move, an archive_record.json
                  is written, and only then is the cell restarted from round 1.
  failed       -> (EXIT CODE != 0) always refused: a rerun needs the researcher's explicit decision outside this launcher.
  ambiguous    -> always refused.
Run from the project root:  venv\\Scripts\\python.exe -B <this file> --report <new file> [--execute ...]
"""
import argparse
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_common as C  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat()


class Out:
    def __init__(self):
        self.lines = []

    def __call__(self, msg=''):
        print(msg, flush=True)
        self.lines.append(msg)


def env_info(cfg):
    info = {'python': platform.python_version(), 'platform': platform.platform(), 'executable': sys.executable}
    for pkg in ('numpy', 'torch', 'scipy', 'scikit-learn'):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = 'not installed'
    return info


def preflight(cfg, args, out):
    """Returns (cells, commands, states). Raises C.Refuse on any problem."""
    C.verify_frozen_files(cfg)
    out('PASS frozen hashes: amendment, addendum, manifest, G-C1 listing, training script, frozen launcher')
    fixed = C.frozen_fixed_args(cfg)
    out('PASS frozen training arguments read from the hash-checked frozen launcher: ' + ' '.join(fixed))
    if os.path.normcase(os.path.abspath(cfg.python_exe)) != os.path.normcase(os.path.abspath(sys.executable)) and not args.allow_other_python:
        raise C.Refuse(f'launcher must run under {cfg.python_exe}, not {sys.executable}')
    cells = C.load_cells(cfg)
    out(f'PASS 24 cells bound by (alpha, seed, partition path+SHA-256, schedule path+SHA-256); comparators unchanged since A2-F2')
    states, commands = {}, {}
    for c in cells:
        st, why = C.classify(cfg, c)
        states[c.key] = (st, why)
        commands[c.key] = C.build_command(cfg, c, fixed)
    bad = {k: v for k, v in states.items() if v[0] in ('failed', 'ambiguous')}
    if bad:
        raise C.Refuse('cells in failed/ambiguous state (never auto-handled): ' + '; '.join(f'a{k[0]} s{k[1]}: {v[0]} ({v[1]})' for k, v in bad.items()))
    comp = [k for k, v in states.items() if v[0] == 'complete']
    if comp and not args.resume_batch:
        raise C.Refuse(f'existing complete outputs for {len(comp)} cells; refusing (use --resume-batch to skip completed cells)')
    intr = [k for k, v in states.items() if v[0] == 'interrupted']
    if intr and not args.archive_interrupted:
        raise C.Refuse(f'interrupted attempts for cells {intr}; refusing (use --archive-interrupted "<note>" to archive and restart)')
    for c in cells:
        if states[c.key][0] == 'planned' and C.seed_dir(cfg, c).exists():
            raise C.Refuse(f'{c.tag}: output folder exists')
    return cells, commands, states


def archive_attempt(cfg, cell, note, out):
    k = C.next_attempt(cfg, cell)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = cfg.archive_root / f'a{cell.alpha}_seed{cell.seed}_attempt{k}_{stamp}'
    cfg.archive_root.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    sd, lg = C.seed_dir(cfg, cell), C.log_path(cfg, cell)
    before = {}
    if sd.exists():
        for p in sorted(sd.rglob('*')):
            if p.is_file():
                before['seed_dir/' + p.relative_to(sd).as_posix()] = C.sha256(p)
    before['run.log'] = C.sha256(lg)
    if sd.exists():
        shutil.move(str(sd), str(target / 'seed_dir'))
    shutil.move(str(lg), str(target / 'run.log'))
    after = {}
    if (target / 'seed_dir').exists():
        for p in sorted((target / 'seed_dir').rglob('*')):
            if p.is_file():
                after['seed_dir/' + p.relative_to(target / 'seed_dir').as_posix()] = C.sha256(p)
    after['run.log'] = C.sha256(target / 'run.log')
    if before != after or sd.exists() or lg.exists():
        raise C.Refuse(f'{cell.tag}: archive verification failed; archival state ambiguous, stopping')
    rec = {'cell': {'alpha': cell.alpha, 'seed': cell.seed, 'partition_sha256': cell.partition_sha,
                    'schedule': cfg.rel(cell.schedule), 'schedule_sha256': cell.schedule_sha},
           'attempt': k, 'archived_utc': now(), 'reason': 'interrupted (run log without EXIT CODE)', 'operator_note': note,
           'moved_from': {'seed_dir': cfg.rel(sd), 'log': cfg.rel(lg)}, 'file_sha256': before}
    with open(target / 'archive_record.json', 'x', encoding='utf-8') as f:
        json.dump(rec, f, indent=2)
    out(f'ARCHIVED {cell.tag} attempt {k} -> {cfg.rel(target)} ({len(before)} files, hashes verified); cell restarts from round 1')


def run_cell(cfg, cell, cmd, launcher_sha, out):
    # re-verify immediately before launch (per-run provenance)
    C.verify_frozen_files(cfg)
    C.verify_cell_inputs(cfg, cell, C.load_gc1(cfg))
    if C.seed_dir(cfg, cell).exists() or C.log_path(cfg, cell).exists():
        raise C.Refuse(f'{cell.tag}: output or log appeared before launch')
    ts_sha = C.sha256(cfg.training_script)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    lg = C.log_path(cfg, cell)
    with open(lg, 'x', encoding='utf-8') as f:
        f.write('GR2 RANDOM4 RUN LOG\n')
        f.write(f'CELL alpha={cell.alpha} seed={cell.seed}\n')
        f.write(f'PARTITION {cfg.rel(cell.partition)} sha256={cell.partition_sha}\n')
        f.write(f'SCHEDULE {cfg.rel(cell.schedule)} sha256={cell.schedule_sha} absent={" ".join(map(str, cell.absent))}\n')
        f.write(f'TRAINING_SCRIPT {cfg.rel(cfg.training_script)} sha256={ts_sha} (verified immediately before launch)\n')
        f.write(f'LAUNCHER sha256={launcher_sha}; AMENDMENT sha256={cfg.amendment_sha}; ADDENDUM sha256={cfg.addendum_sha}; MANIFEST sha256={cfg.manifest_sha}\n')
        f.write('ENV ' + json.dumps(env_info(cfg), sort_keys=True) + '\n')
        f.write(f'START_UTC {now()}\n')
        f.write('COMMAND ' + ' '.join(cmd) + '\n')
        f.flush()
        rc = subprocess.call(cmd, cwd=str(cfg.project), stdout=f, stderr=subprocess.STDOUT)
        f.write(f'\nEND_UTC {now()}\n')
        ts_after = C.sha256(cfg.training_script)
        f.write(f'TRAINING_SCRIPT_SHA256_AFTER {ts_after}\n')
        f.write(f'EXIT CODE {rc}\n')
    out(f'    {cell.tag}: exit code {rc} (log {cfg.rel(lg)})')
    if ts_after != cfg.training_script_sha:
        raise C.Refuse('training script hash changed during the run; stopping')
    return rc


def main(argv=None, cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', required=True, help='NEW file for the preflight / dry-run report (never overwritten)')
    ap.add_argument('--execute', action='store_true', help='train (requires written G-R2 approval)')
    ap.add_argument('--resume-batch', action='store_true', help='skip cells whose runs are complete')
    ap.add_argument('--archive-interrupted', metavar='NOTE', help='archive interrupted attempts (with this note) and restart them')
    ap.add_argument('--allow-other-python', action='store_true', help=argparse.SUPPRESS)  # synthetic tests only
    args = ap.parse_args(argv)
    cfg = cfg or C.real_config()
    report = Path(args.report)
    if report.exists():
        print(f'refusing: report file exists: {report}')
        return 2
    out = Out()
    launcher_sha = C.sha256(Path(__file__))
    out(f'G-R2 random-four launcher | mode {"EXECUTE" if args.execute else "DRY RUN (no training)"} | {now()}')
    out(f'launcher sha256 {launcher_sha}')
    out('environment ' + json.dumps(env_info(cfg), sort_keys=True))
    rc_total = 0
    try:
        cells, commands, states = preflight(cfg, args, out)
        out('')
        out('cell states and exact commands:')
        for i, c in enumerate(cells, 1):
            st = states[c.key][0]
            out(f'[{i:02d}/24] a{c.alpha} seed {c.seed} | state {st} | partition {c.partition_sha[:16]}.. | '
                f'schedule {cfg.rel(c.schedule)} {c.schedule_sha[:16]}.. | absent {" ".join(map(str, c.absent))} | '
                f'output {cfg.rel(C.seed_dir(cfg, c))} | log {cfg.rel(C.log_path(cfg, c))}')
            out('        ' + ' '.join(commands[c.key]))
        n_plan = sum(1 for v in states.values() if v[0] in ('planned', 'interrupted'))
        out(f'\nPREFLIGHT PASSED: 0 problems; {n_plan} runs to launch, {sum(1 for v in states.values() if v[0] == "complete")} complete (skipped only with --resume-batch)')
        if not args.execute:
            out('DRY RUN: nothing was trained, moved, created or launched.')
        else:
            cfg.log_dir.mkdir(parents=True, exist_ok=True)
            for i, c in enumerate(cells, 1):
                st = C.classify(cfg, c)[0]
                if st == 'complete':
                    out(f'[{i:02d}/24] {c.tag}: complete, skipped')
                    continue
                if st == 'interrupted':
                    archive_attempt(cfg, c, args.archive_interrupted, out)
                elif st != 'planned':
                    raise C.Refuse(f'{c.tag}: state changed to {st} during the batch')
                out(f'[{i:02d}/24] launching {c.tag}')
                rc = run_cell(cfg, c, commands[c.key], launcher_sha, out)
                if rc != 0:
                    out('STOPPED at the first non-zero exit code; nothing retried, deleted or moved.')
                    rc_total = 1
                    break
            else:
                out('ALL LAUNCHED RUNS EXITED 0. Not validation: run verify_random4_pairs.py next.')
    except C.Refuse as e:
        out(f'\nREFUSED (fail closed): {e}')
        rc_total = 2
    with open(report, 'x', encoding='utf-8') as f:
        f.write('\n'.join(out.lines) + '\n')
    if args.execute:
        cfg.log_dir.mkdir(parents=True, exist_ok=True)
        with open(cfg.log_dir / f'launcher_console_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}.txt', 'x', encoding='utf-8') as f:
            f.write('\n'.join(out.lines) + '\n')
    return rc_total


if __name__ == '__main__':
    sys.exit(main())
