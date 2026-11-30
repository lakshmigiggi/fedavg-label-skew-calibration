"""G-R6: 210-subset typicality of the 24 realised random-four (R) subsets (A2.7(f)); descriptive enumeration only.

For each (alpha, seed) cell: enumerate itertools.combinations(range(10), 4) (lexicographic client-ID order = A2.3 index),
compute the frozen prevalence gap G and removed-row share for each subset (formulas of make_random4_schedules.py lines
151-158 / 173 = confirmatory_primary_analysis.py), and locate the frozen R subset in both finite distributions.
Inputs: A2-F2 manifest, control config.json (client_sizes, client_positive_rate), partition index lengths, R and H
schedules, G-R4 random4_per_cell.csv. Reads NO labels, predictions, checkpoints or test data. Trains nothing.
Conventions (fixed in GR6_pre_execution_gate.md): mid-rank PR = 100*(n_below + 0.5*n_equal)/210; bands on PR.
Writes only NEW files into this folder (exclusive mode); stops on the first failed validation.
"""
import csv
import hashlib
import itertools
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
PREP = BRFSS / 'gr2_random4_prep_2026-10-31'
COMMON_SHA = '8303f65dae1ed8f5eb4dcf4f6534961f208b72b4072d7885af7ee5c2ab0085d0'
PER_CELL = BRFSS / 'gr4_random4_analysis_2026-10-31' / 'random4_per_cell.csv'
PER_CELL_SHA = 'aea4b8ce9aa1782edaaa5ff12faeef9f00fea7b06ec16be67769ba3797a1da27'
SUBSETS = list(itertools.combinations(range(10), 4))
REPRO_TOL = 1e-12      # same formula, same inputs, same summation order -> exact equality expected; tolerance only guards float repr
NEAR_TIE_G = 1e-8      # order of the G error implied by the stored (rounded) positive rates (~2e-9)
OUT_ENUM, OUT_RANK, OUT_VAL = HERE / 'gr6_subset_enumeration.csv', HERE / 'gr6_realized_subset_ranks.csv', HERE / 'GR6_validation_report.md'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def band(pr):
    return ('bottom 5%' if pr < 5 else 'bottom 5-10%' if pr < 10 else 'middle 80%' if pr <= 90 else
            'top 5-10%' if pr <= 95 else 'top 5%')


def position(vals, x, exact_key=None, xkey=None):
    """n_below / n_equal / n_above; exact_key (int array) decides ties exactly when given."""
    if exact_key is not None:
        below, equal = int((exact_key < xkey).sum()), int((exact_key == xkey).sum())
    else:
        below, equal = int((vals < x).sum()), int((vals == x).sum())
    above = len(vals) - below - equal
    pr = 100.0 * (below + 0.5 * equal) / len(vals)
    return below, equal, above, pr


def summary(vals):
    s = np.sort(vals)
    return {'min': float(s[0]), 'max': float(s[-1]), 'mean': float(vals.mean()), 'median': float(np.median(vals)),
            'p05_pos11': float(s[10]), 'p95_pos200': float(s[199])}


def main():
    for p in (OUT_ENUM, OUT_RANK, OUT_VAL):
        if p.exists():
            sys.exit(f'refusing: {p} exists')
    lines, failed = [], []

    def chk(cond, msg, detail=''):
        lines.append(f"{'PASS' if cond else 'FAIL'}  {msg}" + (f'  [{detail}]' if detail and not cond else ''))
        if not cond:
            failed.append(msg)
        return bool(cond)

    def finish(enum_rows=None, rank_rows=None):
        nf = len(failed)
        hdr = [f'# G-R6 validation report, {datetime.now(timezone.utc).isoformat()}', '',
               f'Script `gr6_typicality.py` sha256 `{sha(Path(__file__))}`; Python {platform.python_version()}, numpy {np.__version__}.',
               'Reads no labels, predictions, checkpoints or test data; trains nothing.', '',
               f'**{sum(1 for l in lines if l[:4] in ("PASS", "FAIL"))} checks, {nf} failed. G-R6 VALIDATION PASSED: {nf == 0}**', '', '```']
        if nf == 0:
            for path, rows in ((OUT_ENUM, enum_rows), (OUT_RANK, rank_rows)):
                with open(path, 'x', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows)
            lines.append(f'INFO  wrote {OUT_ENUM.name} ({len(enum_rows)} rows) sha256 {sha(OUT_ENUM)}')
            lines.append(f'INFO  wrote {OUT_RANK.name} ({len(rank_rows)} rows) sha256 {sha(OUT_RANK)}')
        else:
            lines.append('STOPPED: validation failed; no enumeration or rank file written. Nothing repaired.')
        with open(OUT_VAL, 'x', encoding='utf-8') as f:
            f.write('\n'.join(hdr + lines + ['```']) + '\n')
        print('\n'.join(lines[-6:]))
        return 0 if nf == 0 else 1

    # ---------------- provenance / bindings
    if not chk(sha(PREP / 'r4_common.py') == COMMON_SHA, 'r4_common.py sha256 = validated value'):
        return finish()
    sys.path.insert(0, str(PREP))
    import r4_common as C
    cfg = C.real_config()
    try:
        C.verify_frozen_files(cfg)
        cells = C.load_cells(cfg)
    except C.Refuse as e:
        chk(False, f'frozen files / cell bindings: REFUSED {e}')
        return finish()
    chk(True, 'frozen files (A2, A2-F2 addendum + manifest, G-C1, training script, frozen launcher) and cell bindings verified')
    if not chk(len(cells) == 24 and len({c.key for c in cells}) == 24, 'V1 exactly 24 distinct (alpha, seed) cells'):
        return finish()
    if not chk(sha(PER_CELL) == PER_CELL_SHA, 'G-R4 random4_per_cell.csv unchanged'):
        return finish()
    g4 = {(r['alpha'], int(r['seed'])): r for r in csv.DictReader(open(PER_CELL, newline='', encoding='utf-8'))}

    def input_hashes():
        h = {cfg.rel(cfg.manifest): sha(cfg.manifest), cfg.rel(PER_CELL): sha(PER_CELL)}
        for c in cells:
            for p in (c.control_run / 'config.json', c.partition, c.schedule, hsched(c)):
                h[cfg.rel(p)] = sha(p)
        return h

    def hsched(c):
        return cfg.partition_root / f'a{c.alpha}' / f'schedule_seed{c.seed}_highest_prevalence_k4_r21-40.json'

    before = input_hashes()
    lines.append(f'INFO  {len(before)} input files hashed before the run')

    chk(len(SUBSETS) == 210 and len(set(SUBSETS)) == 210 and SUBSETS == sorted(SUBSETS)
        and all(len(set(s)) == 4 and list(s) == sorted(s) for s in SUBSETS),
        'V2 combinations(range(10), 4): 210 distinct sorted 4-subsets in lexicographic order')

    enum_rows, rank_rows = [], []
    for c in cells:
        t = c.tag
        cc = json.loads((c.control_run / 'config.json').read_text(encoding='utf-8'))
        n_int = np.array(cc['client_sizes'], dtype=np.int64)
        n = n_int.astype(float)
        rate = np.array(cc['client_positive_rate'], float)
        pos = rate * n
        with np.load(c.partition, allow_pickle=False) as z:
            lens = [len(z[f'client_{k}_indices']) for k in range(10)]
        chk(len(n_int) == 10 and lens == n_int.tolist() and cc.get('partition_sha256') == c.partition_sha,
            f'{t}: 10 clients; client_sizes = partition index lengths; config partition hash = manifest')
        avail = json.loads(c.schedule.read_text(encoding='ascii'))
        chk(all(sorted(set(range(10)) - set(v)) == list(c.absent) for v in avail.values()),
            f'{t}: R schedule complement in rounds 21-40 = manifest absent_R {list(c.absent)}')
        pi_full = pos.sum() / n.sum()
        G = np.empty(210)
        sh = np.empty(210)
        rows_int = np.empty(210, dtype=np.int64)
        for i, s in enumerate(SUBSETS):
            pres = [k for k in range(10) if k not in s]
            G[i] = float(pi_full - pos[pres].sum() / n[pres].sum())
            sh[i] = float(n[list(s)].sum() / n.sum())
            rows_int[i] = int(n_int[list(s)].sum())
        # R and H identity
        r_ids = [i for i, s in enumerate(SUBSETS) if s == tuple(c.absent)]
        chk(len(r_ids) == 1 and r_ids[0] == int(c.row['subset_index']),
            f'V4 {t}: realised R subset appears exactly once; subset_id {r_ids} = A2-F2 subset_index {c.row["subset_index"]}')
        ri = r_ids[0]
        h_stable = tuple(sorted(int(k) for k in np.argsort(-rate, kind='stable')[:4]))
        h_sched = tuple(sorted(set(range(10)) - set(json.loads(hsched(c).read_text(encoding='ascii'))['21'])))
        h_ids = [i for i, s in enumerate(SUBSETS) if s == h_stable]
        chk(h_stable == h_sched == tuple(int(x) for x in c.row['absent_H'].split()) and len(h_ids) == 1,
            f'V7 {t}: H subset {list(h_stable)} = top-4 prevalence (stable) = H schedule = A2-F2 absent_H; appears once')
        hi = h_ids[0]
        chk(bool(((sh > 0) & (sh < 1)).all()) and bool(np.isfinite(G).all()), f'V6 {t}: all 210 removed-row shares in (0, 1); all G finite')
        # V5 reproduction of frozen descriptors
        g4r = g4[c.key]
        diffs = {'G_R vs G-R4': abs(G[ri] - float(g4r['G_R'])), 'share_R vs G-R4': abs(sh[ri] - float(g4r['removed_row_share_R'])),
                 'G_H vs G-R4': abs(G[hi] - float(g4r['G_H'])), 'share_H vs G-R4': abs(sh[hi] - float(g4r['removed_row_share_H'])),
                 'G_R vs A2-F2': abs(G[ri] - float(c.row['G_R'])), 'share_R vs A2-F2': abs(sh[ri] - float(c.row['removed_row_share_R']))}
        worst = max(diffs.values())
        chk(worst <= REPRO_TOL, f'V5 {t}: R and H values reproduce G-R4 per-cell and A2-F2 (max |diff| {worst:.1e} <= {REPRO_TOL:g})', str(diffs))
        for i, s in enumerate(SUBSETS):
            enum_rows.append({'alpha': c.alpha, 'seed': c.seed, 'subset_id': i, 'absent_clients': ' '.join(map(str, s)),
                              'available_clients': ' '.join(str(k) for k in range(10) if k not in s), 'G': G[i],
                              'removed_rows': int(rows_int[i]), 'removed_row_share': sh[i],
                              'is_R': int(i == ri), 'is_H': int(i == hi)})
        gb, ge, ga, gpr = position(G, G[ri])
        near = int((np.abs(G - G[ri]) <= NEAR_TIE_G).sum())
        sb, se, sa, spr = position(sh, sh[ri], rows_int, rows_int[ri])
        _, _, _, hgpr = position(G, G[hi])
        _, _, _, hspr = position(sh, sh[hi], rows_int, rows_int[hi])
        gs, ss = summary(G), summary(sh)
        rank_rows.append({
            'alpha': c.alpha, 'seed': c.seed, 'R_subset_id': ri, 'absent_R': ' '.join(map(str, c.absent)),
            'G_R': G[ri], **{f'G_{k}': v for k, v in gs.items()},
            'G_n_below': gb, 'G_n_equal': ge, 'G_n_above': ga, 'G_n_near_equal_1e-8': near, 'G_rank_ascending': gb + 1,
            'G_cum_lt': gb / 210, 'G_cum_le': (gb + ge) / 210, 'G_midrank_PR': gpr, 'G_band': band(gpr),
            'share_R': sh[ri], **{f'share_{k}': v for k, v in ss.items()},
            'share_n_below': sb, 'share_n_equal': se, 'share_n_above': sa, 'share_rank_ascending': sb + 1,
            'share_cum_lt': sb / 210, 'share_cum_le': (sb + se) / 210, 'share_midrank_PR': spr, 'share_band': band(spr),
            'H_subset_id': hi, 'absent_H': ' '.join(map(str, h_stable)), 'G_H': G[hi], 'H_G_midrank_PR_crosscheck': hgpr,
            'share_H': sh[hi], 'H_share_midrank_PR_crosscheck': hspr})
        chk(gb + ge + ga == 210 and sb + se + sa == 210 and ge >= 1 and se >= 1, f'{t}: rank counts sum to 210 and include R')
    chk(len(enum_rows) == 5040, f'V3 exactly 5,040 cell-subset records ({len(enum_rows)})')
    chk(len(rank_rows) == 24 and len({(r['alpha'], r['seed'], r['subset_id']) for r in enum_rows}) == 5040,
        'V3 24 rank rows; (alpha, seed, subset_id) unique across 5,040 records')
    chk(sum(r['is_R'] for r in enum_rows) == 24 and sum(r['is_H'] for r in enum_rows) == 24, 'V4/V7 24 R flags and 24 H flags in total')
    after = input_hashes()
    chk(after == before, f'V8 all {len(before)} input hashes unchanged after the run', str([k for k in before if before[k] != after.get(k)]))
    if failed:
        return finish()
    return finish(enum_rows, rank_rows)


if __name__ == '__main__':
    sys.exit(main())
