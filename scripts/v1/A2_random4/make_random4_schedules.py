"""G-R1 (Amendment A2 v1.0): generate the 24 random-four outage schedules and the A2-F2 records. Trains nothing.

The only code allowed to call r4_selection.select_subset with allow_real=True (A2.4).
Order of operations (enforces that no prevalence, outcome, size or H information can influence selection):
  1. verify SHA-256 of the frozen amendment and selection module, then import the module;
  2. PASS 1 - draw the 24 subsets from (DOMAIN, ALPHA_CODE, seed) only; no project data has been opened yet;
  3. write the 24 schedule files exclusively (frozen serialisation) and hash them;
  4. regenerate all 24 subsets in a fresh interpreter process and require identity;
  5. validate the files (V2, V3);
  6. PASS 2 - only now open partitions, H schedules and comparator files to compute DESCRIPTIVE diagnostics
     (R = H flag, overlap, prevalence gap, removed-row share, comparator hashes). Nothing is changed by them.
Writes: <brfss>\\results_alpha_random4\\a<alpha>\\schedule_seed<s>_random4_k4_r21-40.json (new folder, created
exclusively) and, in this folder, A2-F2_manifest.csv, addendum_A2-F2_2026-10-31.md, generation_log.txt. Every file is
created with mode 'x'; nothing existing is overwritten. Stops at the first failed check.
Run from the project root:
  venv\\Scripts\\python.exe -I -B phase2_baseline_validation\\brfss_2025\\gr1_random4_schedules_2026-10-31\\make_random4_schedules.py
"""
import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
PROJECT = BRFSS.parents[1]
A2DIR = BRFSS / 'amendment_A2_random4_2026-10-31'
AMEND = A2DIR / 'amendment_A2_random4_v1.0_2026-10-31.md'
SELMOD = A2DIR / 'r4_selection.py'
AMEND_SHA = '5e4b7d55ec3d895c571001bf360fd29c3e7aa85e1834cb4fe99c58cfec860d46'
SELMOD_SHA = 'a70ba41692b4182fadac46f3dafc9125dcc39286716e783d6945869463d59b4d'
OUT_ROOT = BRFSS / 'results_alpha_random4'
ALPHAS = ['0.2', '0.5', '1']
SEEDS = [92, 102, 112, 122, 132, 142, 152, 162]
LOG = []


def log(msg):
    line = f'{datetime.now(timezone.utc).isoformat()}  {msg}'
    LOG.append(line)
    print(line, flush=True)


def stop(msg):
    log('STOP: ' + msg)
    sys.exit(2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schedule_text(subset):
    avail = [c for c in range(10) if c not in subset]
    return json.dumps({str(r): avail for r in range(21, 41)})       # frozen serialisation (A2.4)


def main():
    for p in (OUT_ROOT, HERE / 'A2-F2_manifest.csv', HERE / 'addendum_A2-F2_2026-10-31.md', HERE / 'generation_log.txt'):
        if p.exists():
            stop(f'{p} already exists; nothing is overwritten')
    # ---------------------------------------------------------------- 1. frozen artifacts
    if sha(AMEND) != AMEND_SHA:
        stop('amendment hash mismatch')
    if sha(SELMOD) != SELMOD_SHA:
        stop('selection module hash mismatch')
    log(f'verified amendment {AMEND_SHA} and selection module {SELMOD_SHA}')
    spec = importlib.util.spec_from_file_location('r4_selection', SELMOD)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    if S.ALPHA_CODE != {'0.2': 200, '0.5': 500, '1': 1000} or S.DOMAIN != 4778959478285226548 or len(S.SUBSETS) != 210:
        stop('selection constants differ from A2.3')
    log(f'numpy {np.__version__}; python {platform.python_version()}; DOMAIN {S.DOMAIN}; generator PCG64(SeedSequence([DOMAIN, alpha_code, seed])); one integers(0, 210) draw per cell')

    # ---------------------------------------------------------------- 2. PASS 1: selection only (no project data opened)
    sel = {}
    for a in ALPHAS:
        for s in SEEDS:
            idx = S.select_index(S.DOMAIN, S.ALPHA_CODE[a], s, allow_real=True)
            sel[(a, s)] = (idx, S.SUBSETS[idx])
    log('PASS 1 complete: 24 subsets drawn before any partition, schedule, config or outcome file was opened')

    # ---------------------------------------------------------------- 3. write schedules exclusively
    OUT_ROOT.mkdir(exist_ok=False)
    files = {}
    for a in ALPHAS:
        (OUT_ROOT / f'a{a}').mkdir(exist_ok=False)
        for s in SEEDS:
            f = OUT_ROOT / f'a{a}' / f'schedule_seed{s}_random4_k4_r21-40.json'
            with open(f, 'x', encoding='ascii', newline='') as fh:
                fh.write(schedule_text(sel[(a, s)][1]))
            files[(a, s)] = (f, sha(f))
    log(f'wrote 24 schedule files under {OUT_ROOT.relative_to(PROJECT)}')

    # ---------------------------------------------------------------- 4. regeneration in a fresh process
    code = ('import importlib.util as u; s=u.spec_from_file_location("r", r"%s"); m=u.module_from_spec(s); s.loader.exec_module(m); '
            'print(";".join(str(m.select_index(m.DOMAIN, m.ALPHA_CODE[a], sd, allow_real=True)) for a in %r for sd in %r))'
            % (SELMOD, ALPHAS, SEEDS))
    r = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True)
    regen = [int(x) for x in r.stdout.strip().split(';')] if r.returncode == 0 else None
    if regen != [sel[(a, s)][0] for a in ALPHAS for s in SEEDS]:
        stop(f'fresh-process regeneration differs: {r.stderr[-300:]}')
    log('V2: fresh-process regeneration identical for all 24 cells')

    # ---------------------------------------------------------------- 5. file validation (V2, V3)
    found = sorted(OUT_ROOT.rglob('*.json'))
    if len(found) != 24:
        stop(f'expected 24 schedule files, found {len(found)}')
    for (a, s), (f, h) in files.items():
        txt = f.read_text(encoding='ascii')
        d = json.loads(txt)
        subset = sel[(a, s)][1]
        if list(d.keys()) != [str(r) for r in range(21, 41)]:
            stop(f'{f.name}: keys are not exactly "21".."40"')
        if any(v != d['21'] or len(v) != 6 or v != sorted(v) or len(set(v)) != 6 or not all(0 <= c <= 9 for c in v) for v in d.values()):
            stop(f'{f.name}: rounds do not all list the same six sorted valid clients')
        absent = sorted(set(range(10)) - set(d['21']))
        if tuple(absent) != subset or len(set(subset)) != 4 or not all(0 <= c <= 9 for c in subset):
            stop(f'{f.name}: absent set differs from the drawn subset')
        if json.dumps(d) != txt:
            stop(f'{f.name}: serialisation differs from json.dumps(content)')
    log('V2/V3: 24 files; keys 21..40 only; 6 sorted valid available clients per round; absent set = drawn 4-subset; serialisation = json.dumps')

    # ---------------------------------------------------------------- 6. PASS 2: descriptive diagnostics only
    rows = []
    gc1 = {}
    for line in (BRFSS / 'gc1_hashes_full.txt').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            h, p = line.strip().split('  ', 1)
            gc1[Path(p).name, Path(p).parent.name] = h.lower()
    pair_tab = {(r_['alpha'], int(r_['seed'])): r_ for r_ in csv.DictReader(open(
        BRFSS / 'results_alpha' / 'confirm_analysis' / 'primary_confirmatory' / 'primary_pair_table.csv', newline='', encoding='utf-8'))}
    for a in ALPHAS:
        for s in SEEDS:
            idx, subset = sel[(a, s)]
            f, h = files[(a, s)]
            hsched = BRFSS / 'results_alpha_confirm' / f'a{a}' / f'schedule_seed{s}_highest_prevalence_k4_r21-40.json'
            htxt = hsched.read_text(encoding='ascii')
            if json.dumps(json.loads(htxt)) != htxt:
                stop(f'H schedule {hsched.name} a{a} is not in the json.dumps format assumed by A2.4')
            hset = tuple(sorted(set(range(10)) - set(json.loads(htxt)['21'])))
            part = BRFSS / 'results_alpha_confirm' / f'a{a}' / f'brfss_client_partitions_seed{s}.npz'
            ctrl = BRFSS / 'results_alpha' / 'runs_v8_confirm_control' / f'a{a}' / f'seed_{s}'
            hrun = BRFSS / 'results_alpha' / 'runs_v8_confirm_outage' / f'a{a}' / f'seed_{s}'
            cfg = json.loads((ctrl / 'config.json').read_text(encoding='utf-8'))
            n = np.array(cfg['client_sizes'], float)
            pos = np.array(cfg['client_positive_rate'], float) * n       # same formula as confirmatory_primary_analysis.py
            pi_full = pos.sum() / n.sum()

            def gap(absent):
                pres = [c for c in range(10) if c not in absent]
                return float(pi_full - pos[pres].sum() / n[pres].sum())
            g_h = gap(hset)
            if abs(g_h - float(pair_tab[(a, s)]['G'])) > 1e-12:
                stop(f'a{a} s{s}: recomputed H gap differs from primary_pair_table.csv')
            part_sha = sha(part)
            if part_sha != gc1[(part.name, f'a{a}')]:
                stop(f'a{a} s{s}: partition hash differs from the G-C1 listing')
            hs_sha = sha(hsched)
            rows.append({
                'alpha': a, 'seed': s, 'subset_index': idx, 'absent_R': ' '.join(map(str, subset)),
                'available_R': ' '.join(str(c) for c in range(10) if c not in subset),
                'schedule_file': str(f.relative_to(PROJECT)), 'schedule_sha256': h,
                'absent_H': ' '.join(map(str, hset)), 'H_schedule_sha256': hs_sha,
                'R_equals_H': h == hs_sha, 'overlap_with_H': len(set(subset) & set(hset)),
                'G_R': gap(subset), 'G_H': g_h,
                'removed_row_share_R': float(n[list(subset)].sum() / n.sum()),
                'removed_row_share_H': float(n[list(hset)].sum() / n.sum()),
                'removed_positive_share_R': float(pos[list(subset)].sum() / pos.sum()),
                'partition_sha256': part_sha,
                'H_round_probs_sha256': sha(hrun / 'standard' / 'round_probs.npz'),
                'H_config_sha256': sha(hrun / 'config.json'),
                'control_round_probs_sha256': sha(ctrl / 'standard' / 'round_probs.npz'),
                'control_config_sha256': sha(ctrl / 'config.json'),
                'planned_output_root': f'phase2_baseline_validation\\brfss_2025\\results_alpha\\runs_v8_random4\\a{a}',
            })
    log('PASS 2 complete: descriptive diagnostics computed after the schedules were written; no subset was changed')

    with open(HERE / 'A2-F2_manifest.csv', 'x', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r_ in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r_.items()})
    man_sha = sha(HERE / 'A2-F2_manifest.csv')
    n_eq = sum(r_['R_equals_H'] for r_ in rows)
    ov = np.array([r_['overlap_with_H'] for r_ in rows])
    gr = np.array([r_['G_R'] for r_ in rows]); sr = np.array([r_['removed_row_share_R'] for r_ in rows])
    log(f'R = H cells: {n_eq}; overlap with H mean {ov.mean():.3f} (counts 0..4: {np.bincount(ov, minlength=5).tolist()}); '
        f'G_R mean {gr.mean():+.4f} range [{gr.min():+.4f}, {gr.max():+.4f}]; removed-row share R mean {sr.mean():.3f} range [{sr.min():.3f}, {sr.max():.3f}]')

    # ---------------------------------------------------------------- addendum A2-F2 (generated text, then frozen by hash)
    tbl = ['| alpha | seed | index | absent R | absent H | R = H | overlap | G_R | G_H | removed rows R | removed rows H | schedule sha256 |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r_ in rows:
        tbl.append(f"| {r_['alpha']} | {r_['seed']} | {r_['subset_index']} | {r_['absent_R']} | {r_['absent_H']} | "
                   f"{'yes' if r_['R_equals_H'] else 'no'} | {r_['overlap_with_H']} | {r_['G_R']:+.4f} | {r_['G_H']:+.4f} | "
                   f"{r_['removed_row_share_R']:.3f} | {r_['removed_row_share_H']:.3f} | `{r_['schedule_sha256']}` |")
    text = f"""# Addendum A2-F2: realised random-four selections (Amendment A2 v1.0, gate G-R1), 2026-10-31

**Parent:** Amendment A2 v1.0, `amendment_A2_random4_v1.0_2026-10-31.md`, sha256 `{AMEND_SHA}` (unchanged).

**Selection module:** `r4_selection.py`, sha256 `{SELMOD_SHA}`.

**Generator script:** `make_random4_schedules.py`. Its SHA-256 is in the A2-F2 freeze record.

**Status:** realised definition of the R arm. Per A2.3 this listing, not the code, is authoritative. It was frozen before any R training. It is a post-hoc, internally frozen extension, not an external preregistration.

## Generator details

- **Software:** numpy {np.__version__}, Python {platform.python_version()}.
- **Generator:** `numpy.random.Generator(PCG64(SeedSequence([DOMAIN, ALPHA_CODE[alpha], seed])))`, with DOMAIN = {S.DOMAIN} (`int.from_bytes(b"BRFSS-R4", "big")`) and ALPHA_CODE 0.2 → 200, 0.5 → 500, 1 → 1000.
- **Draw:** one `integers(0, 210)` draw per cell, used as the index into `itertools.combinations(range(10), 4)` in lexicographic order.
- **Order of operations:** all 24 subsets were drawn **before** any partition, schedule, configuration or outcome file was opened. Diagnostics were computed afterwards and changed nothing. There were no redraws, rejections or replacements.
- **Regeneration:** a fresh interpreter process reproduced all 24 indices.

## Schedule files

- **Location:** `phase2_baseline_validation\\brfss_2025\\results_alpha_random4\\a<alpha>\\schedule_seed<seed>_random4_k4_r21-40.json`.
- **Content:** rounds "21" to "40" only. Each round lists the six available clients, sorted.
- **Format:** `json.dumps({{str(r): available for r in range(21, 41)}})`, ASCII, no trailing newline. This is the same serialisation as the H schedules, checked for all 24 H files.

## Realised selections

The diagnostic columns (overlap, G, removed rows) are **descriptive only**.

- **G** = π_full − π_present, computed from the control `config.json` client sizes and positive rates with the formula of `confirmatory_primary_analysis.py`. The recomputed G_H equals `primary_pair_table.csv` for all 24 cells.
- **Removed rows** = the share of training rows held by the absent clients.

{chr(10).join(tbl)}

**Summary:**

- R = H cells: **{n_eq}** of 24.
- Overlap with H: mean {ov.mean():.3f}; counts for overlap 0, 1, 2, 3, 4: {np.bincount(ov, minlength=5).tolist()}.
- G_R: mean {gr.mean():+.4f}, range [{gr.min():+.4f}, {gr.max():+.4f}].
- Removed-row share under R: mean {sr.mean():.3f}, range [{sr.min():.3f}, {sr.max():.3f}].

## Comparators

Full SHA-256 values for every cell are in `A2-F2_manifest.csv` (sha256 `{man_sha}`):

- the partition file, matching the G-C1 listing;
- the H schedule;
- the H run's `round_probs.npz` and `config.json`;
- the control run's `round_probs.npz` and `config.json`.

The planned output root for each cell is `results_alpha\\runs_v8_random4\\a<alpha>\\seed_<seed>\\`.
"""
    with open(HERE / 'addendum_A2-F2_2026-10-31.md', 'x', encoding='utf-8', newline='\n') as fh:
        fh.write(text)
    log('wrote A2-F2_manifest.csv and addendum_A2-F2_2026-10-31.md')
    with open(HERE / 'generation_log.txt', 'x', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
