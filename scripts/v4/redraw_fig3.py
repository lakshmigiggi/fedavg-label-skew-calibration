"""Protocol v4 Section 9, Block D5: redraw manuscript Figure 3 (presentation only; no value changed).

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
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 5.4), sharex=True, gridspec_kw={'height_ratios': [1, 0.9]})
    for ax in (ax1, ax2):
        ax.axvspan(20.5, 40.5, color='#ececec', zorder=0)
        ax.axhline(0, color='black', lw=0.8, zorder=1)
        ax.spines[['top', 'right']].set_visible(False)
    lab = {'control': 'Control (no outage)', 'H': 'Highest-prevalence outage (H)', 'R': 'Random-four outage (R, post hoc)'}
    for arm in ('control', 'H', 'R'):
        ax1.plot(rounds, A[arm], STYLES[arm], color=COLORS[arm], lw=2, label=lab[arm], zorder=3)
    ax1.set_ylim(-0.105, 0.02)
    ax1.set_ylabel('Mean-prediction offset\n(mean prediction − EVAL prevalence)')
    ax1.text(30.5, 0.017, 'outage window\n(rounds 21–40)', ha='center', va='top', fontsize=9, color='#333333')
    ax1.legend(loc='lower left', frameon=False, fontsize=9)
    ax1.text(0.0, 1.0, 'A', transform=ax1.transAxes, fontweight='bold', fontsize=12, va='bottom')
    ax2.axhspan(-TOL, TOL, color='#cfe3f3', alpha=0.8, zorder=0.5)
    for arm in ('H', 'R'):
        ax2.plot(rounds, B[arm], STYLES[arm], color=COLORS[arm], lw=2, label=f'{arm} − control', zorder=3)
    ax2.set_ylim(-0.04, 0.03)
    ax2.set_ylabel('Outage − matched control\n(paired difference in offset)')
    ax2.set_xlabel('Communication round')
    ax2.text(59.5, -TOL - 0.0015, 'pre-set ±0.003 practical tolerance (descriptive)', ha='right', va='top',
             fontsize=8.5, color='#1f4e79', zorder=4)
    ax2.legend(loc='lower left', frameon=False, fontsize=9)
    ax2.text(0.0, 1.0, 'B', transform=ax2.transAxes, fontweight='bold', fontsize=12, va='bottom')
    ax2.set_xlim(1, 60)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    OUT = P['D5'] / 'output'
    if OUT.exists():
        print('REFUSED: results_v4/D5/output exists (D5 is run once)'); return 2
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'redraw_fig3.py', gate)
    src = P['gr12_series']
    cells, rounds, A, B = series(src)
    gate(len(cells) == 24 and rounds == list(range(1, 61)), f'per-round series: 24 cells x rounds 1-60 ({src.name})')
    OUT.mkdir(parents=True)
    png = OUT / 'Figure3_redrawn.png'
    draw(rounds, A, B, png)
    with open(OUT / 'Figure3_series.csv', 'x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['round', 'A_control', 'A_H', 'A_R', 'B_H_minus_control', 'B_R_minus_control'])
        for j, r in enumerate(rounds):
            w.writerow([r] + [repr(float(A[k][j])) for k in ('control', 'H', 'R')] + [repr(float(B[k][j])) for k in ('H', 'R')])
    res = {'script': 'redraw_fig3.py', 'script_sha256': me, 'run_at': core.now_ist(), 'dry_run': P['dry_run'],
           'protocol_sha256': frz['protocol_sha256'], 'checks': gate.checks, 'input': str(src),
           'input_sha256': core.sha256(src), 'outputs_sha256': {p.name: core.sha256(p) for p in (png, OUT / 'Figure3_series.csv')},
           'changes': ['tolerance label moved below the band, right-aligned, clear of the data lines',
                       "'CITL' replaced by 'offset' in the axis labels"], 'values_changed': False}
    (OUT / 'D5_record.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
