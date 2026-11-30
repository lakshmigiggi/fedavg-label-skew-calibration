"""Protocol v4, Block D5 FIX (logged deviation, deviation_log_v4.md, 29 Nov 2026 06:09 IST): copy of the frozen
v4/redraw_fig3.py with ONLY the label and legend positions changed, because the frozen output's panel B tolerance label
is crossed by the H - control line at round 41 and the panel A legend by the H line:
  * panel B: the +/-0.003 tolerance label is placed inside rounds 1-19, just above the shaded band (two lines);
  * panel A: the legend is placed below the axes (bottom of the figure), where no line passes.
Series, values, colours, line styles, shading, band, axis limits and all other text are unchanged. After drawing, the
script checks in display coordinates that no plotted line passes through either moved element (recorded; the run
stops without output if one does). It writes to results_v4/D5_fix/output/ and checks that its plotted values equal
the source series and the frozen D5 output (Figure3_series.csv). Gates: the frozen redraw_fig3.py, core_v4.py,
protocol, clarification log and check_proposition.py equal v4_freeze_record.json; deviation_log_v4.md exists and its
SHA-256 is recorded. This script is not in the freeze record (it is the logged deviation).
--- original description (frozen redraw_fig3.py) ---
Protocol v4 Section 9, Block D5: redraw manuscript Figure 3 (presentation only; no value changed).

Source (protocol v4.1 Section 9, clarification 5; the published figure is the v10/v11 image, SHA-256 df7892b5...; the
original plotting script is not on disk): gr12_absolute_calibration_2026-11-01/out/per_cell_round_series.csv (alpha, seed, round,
citl_control, citl_H, citl_R; 24 cells x 60 rounds), the "per-round CITL of all 72 runs" listed in the v9.5 supplement.
  Panel A: per round, the mean over the 24 cells of the offset (mean prediction - EVAL prevalence) of each arm.
  Panel B: per round, the mean over the 24 cells of the paired difference arm - matched control (H, R).
Changes from the published figure (protocol Section 9): the "+/-0.003 practical tolerance" label is moved clear of the
data lines (below the band, right-aligned, in a region with no data), and "CITL" is replaced by "offset" in the axis
labels. Everything else (series, shading of rounds 21-40, band +/-0.003, colours, line styles) is kept.
Writes output/Figure3_redrawn.png (300 dpi), output/Figure3_series.csv (the plotted values, unrounded) and
output/D5_record.json (input and output SHA-256). Gate: own hash = v4 freeze record. Refuses if output/ exists.
--dry-run ROOT (pre-freeze dry run only)."""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)

TOL = 0.003
COLORS = {'control': '#555555', 'H': '#d55e00', 'R': '#0072b2'}
STYLES = {'control': '-', 'H': '--', 'R': ':'}


def series(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    cells = sorted({(r['alpha'], r['seed']) for r in rows})
    rounds = sorted({int(r['round']) for r in rows})
    v = {arm: np.full((len(cells), len(rounds)), np.nan) for arm in ('control', 'H', 'R')}
    for r in rows:
        i, j = cells.index((r['alpha'], r['seed'])), rounds.index(int(r['round']))
        for arm in v:
            v[arm][i, j] = float(r[f'citl_{arm}'])
    if any(np.isnan(x).any() for x in v.values()):
        raise ValueError('incomplete per-round series')
    A = {arm: x.mean(0) for arm, x in v.items()}
    B = {arm: (v[arm] - v['control']).mean(0) for arm in ('H', 'R')}
    return cells, rounds, A, B


def draw(rounds, A, B, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # FIX: 0.5 in taller than the frozen 5.4 in, so the legend moved below the axes gets its own band and both panels
    # keep their frozen size (rect bottom = 0.5 / 5.9 in tight_layout below)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 5.9), sharex=True, gridspec_kw={'height_ratios': [1, 0.9]})
    for ax in (ax1, ax2):
        ax.axvspan(20.5, 40.5, color='#ececec', zorder=0)
        ax.axhline(0, color='black', lw=0.8, zorder=1)
        ax.spines[['top', 'right']].set_visible(False)
    lab = {'control': 'Control (no outage)', 'H': 'Highest-prevalence outage (H)', 'R': 'Random-four outage (R, post hoc)'}
    for arm in ('control', 'H', 'R'):
        ax1.plot(rounds, A[arm], STYLES[arm], color=COLORS[arm], lw=2, label=lab[arm], zorder=3)
    ax1.set_ylim(-0.105, 0.02)
    ax1.set_ylabel('Mean-prediction offset\n(mean prediction − EVAL prevalence)')
    win_label = ax1.text(30.5, 0.017, 'outage window\n(rounds 21–40)', ha='center', va='top', fontsize=9, color='#333333')
    h1, l1 = ax1.get_legend_handles_labels()               # FIX: panel A legend below the axes (figure bottom)
    leg_a = fig.legend(h1, l1, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
    ax1.text(0.0, 1.0, 'A', transform=ax1.transAxes, fontweight='bold', fontsize=12, va='bottom')
    ax2.axhspan(-TOL, TOL, color='#cfe3f3', alpha=0.8, zorder=0.5)
    for arm in ('H', 'R'):
        ax2.plot(rounds, B[arm], STYLES[arm], color=COLORS[arm], lw=2, label=f'{arm} − control', zorder=3)
    ax2.set_ylim(-0.04, 0.03)
    ax2.set_ylabel('Outage − matched control\n(paired difference in offset)')
    ax2.set_xlabel('Communication round')
    tol_label = ax2.text(1.6, TOL + 0.0012, 'pre-set ±0.003 practical\ntolerance (descriptive)', ha='left',
                         va='bottom', fontsize=8.5, color='#1f4e79', zorder=4)   # FIX: rounds 1-19, above the band
    ax2.legend(loc='lower left', frameon=False, fontsize=9)
    ax2.text(0.0, 1.0, 'B', transform=ax2.transAxes, fontweight='bold', fontsize=12, va='bottom')
    ax2.set_xlim(1, 60)
    fig.tight_layout(rect=(0, 0.5 / 5.9, 1, 1))             # FIX: room for the panel A legend below the axes
    fig.canvas.draw()
    checks = overlap_checks(fig, (ax1, ax2), {'panel A legend': leg_a, 'panel B tolerance label': tol_label}, ax2)
    r = fig.canvas.get_renderer()
    texts = {'panel A legend': leg_a, 'panel B tolerance label': tol_label, 'panel B legend': ax2.get_legend(),
             'outage-window label': win_label, 'panel A y label': ax1.yaxis.label, 'panel B y label': ax2.yaxis.label,
             'x label': ax2.xaxis.label}
    boxes = {k: v.get_window_extent(renderer=r) for k, v in texts.items()}
    pairs = [(a, b) for i, a in enumerate(boxes) for b in list(boxes)[i + 1:] if boxes[a].overlaps(boxes[b])]
    checks.append({'element': 'no two text elements overlap (legends, labels, axis titles)', 'overlapping_pairs': pairs,
                   'clear': not pairs})
    zero_y = ax1.transData.transform([[30.5, 0.0]])[0][1]
    checks.append({'element': 'outage-window label box bottom vs zero line (unchanged element; informational, not '
                              'blocking: the frozen layout measures -1.0 pt, its descenders touching the line)',
                   'gap_pt': float((boxes['outage-window label'].y0 - zero_y) * 72 / fig.dpi), 'clear': True})
    if any(not c['clear'] for c in checks):
        plt.close(fig)
        return checks
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return checks


def overlap_checks(fig, axes, artists, ax_label):
    """For each moved element: does any plotted line (densely interpolated, in display coordinates) pass through its
    bounding box? For the tolerance label also: does it lie within rounds 1-19 and above the band?"""
    r = fig.canvas.get_renderer()
    pts = []
    for ax in axes:
        for ln in ax.get_lines():
            if ln.get_label().startswith('_'):              # reference lines (y = 0); only the plotted series count
                continue
            x, y = (np.asarray(v, float) for v in ln.get_data())
            t = np.linspace(0, 1, 50)
            xs = np.concatenate([x[i] + t * (x[i + 1] - x[i]) for i in range(len(x) - 1)])
            ys = np.concatenate([y[i] + t * (y[i + 1] - y[i]) for i in range(len(y) - 1)])
            pts.append(ax.transData.transform(np.column_stack([xs, ys])))
    pts = np.concatenate(pts)
    out = []
    for name, art in artists.items():
        bb = art.get_window_extent(renderer=r)
        hit = int(((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum())
        rec = {'element': name, 'line_points_inside_box': hit, 'clear': hit == 0}
        if art.axes is ax_label:
            (x0, y0), (x1, y1) = ax_label.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            rec.update({'data_x_range': [float(x0), float(x1)], 'data_y_range': [float(y0), float(y1)],
                        'within_rounds_1_19': bool(x0 >= 1 and x1 <= 19.5), 'above_band': bool(y0 > TOL)})
            rec['clear'] = rec['clear'] and rec['within_rounds_1_19'] and rec['above_band']
        else:
            axes_boxes = [ax.get_window_extent(renderer=r) for ax in axes]
            rec['outside_both_axes'] = not any(bb.overlaps(a) for a in axes_boxes)
            rec['clear'] = rec['clear'] and rec['outside_both_axes']
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    OUT = P['v4'] / 'D5_fix' / 'output'
    if OUT.exists():
        print('REFUSED: results_v4/D5_fix/output exists (the D5 fix is run once)'); return 2
    gate = core.Gate()
    frz = json.loads(P['freeze'].read_text(encoding='utf-8'))
    me = core.sha256(Path(__file__))
    for name in ('redraw_fig3.py', 'core_v4.py', 'recalibrators.py'):
        gate(frz['scripts_sha256'][name] == core.sha256(HERE / name), f'frozen {name} unchanged since the v4 freeze')
    gate(core.sha256(P['root'] / frz['protocol_file']) == frz['protocol_sha256']
         and core.sha256(P['clarif']) == frz['clarification_log_sha256']
         and core.sha256(P['check_prop']) == frz['check_proposition_sha256'],
         'protocol, clarification log and check_proposition.py equal the v4 freeze record')
    gate(bool(frz.get('dry_run', False)) == P['dry_run'], 'freeze record mode agrees')
    dev = P['root'] / 'deviation_log_v4.md'
    gate(dev.exists() and 'D5 redraw' in dev.read_text(encoding='utf-8'), 'deviation_log_v4.md records the D5 redraw deviation')
    src = P['gr12_series']
    cells, rounds, A, B = series(src)
    gate(len(cells) == 24 and rounds == list(range(1, 61)), f'per-round series: 24 cells x rounds 1-60 ({src.name})')
    frozen_series = P['D5'] / 'output' / 'Figure3_series.csv'
    if frozen_series.exists():
        fr = list(csv.DictReader(open(frozen_series, encoding='utf-8')))
        cols = (('A_control', A['control']), ('A_H', A['H']), ('A_R', A['R']), ('B_H_minus_control', B['H']),
                ('B_R_minus_control', B['R']))
        gate(len(fr) == 60 and all(float(fr[j][c]) == float(v[j]) for c, v in cols for j in range(60)),
             'plotted values equal the frozen D5 Figure3_series.csv exactly (all 300 values)')
    OUT.mkdir(parents=True)
    png = OUT / 'Figure3_redrawn_fix.png'
    checks = draw(rounds, A, B, png)
    for c in checks:
        print(('CLEAR ' if c['clear'] else 'BLOCKED ') + json.dumps(c), flush=True)
    if not all(c['clear'] for c in checks):
        (OUT / 'D5_fix_record.json').write_text(json.dumps({'stopped': 'a moved element is crossed by a line', 'overlap_checks': checks}, indent=2))
        print('STOPPED: a moved element is not clear of the data lines; no figure written'); return 5
    with open(OUT / 'Figure3_series.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['round', 'A_control', 'A_H', 'A_R', 'B_H_minus_control', 'B_R_minus_control'])
        for j, r in enumerate(rounds):
            w.writerow([r] + [repr(float(A[k][j])) for k in ('control', 'H', 'R')] + [repr(float(B[k][j])) for k in ('H', 'R')])
    res = {'script': 'redraw_fig3_fix.py', 'script_sha256': me, 'run_at': core.now_ist(), 'dry_run': P['dry_run'],
           'deviation': 'deviation_log_v4.md, 2026-11-29 06:09 IST (D5 redraw, presentation only)',
           'deviation_log_sha256': core.sha256(dev), 'copied_from': 'redraw_fig3.py',
           'copied_from_sha256_frozen': frz['scripts_sha256']['redraw_fig3.py'],
           'protocol_sha256': frz['protocol_sha256'], 'checks': gate.checks, 'overlap_checks': checks, 'input': str(src),
           'input_sha256': core.sha256(src), 'outputs_sha256': {p.name: core.sha256(p) for p in (png, OUT / 'Figure3_series.csv')},
           'changes': ['panel B tolerance label moved into rounds 1-19, just above the band (two lines)',
                       'panel A legend moved below the axes (figure bottom, two columns)'], 'values_changed': False}
    (OUT / 'D5_fix_record.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
