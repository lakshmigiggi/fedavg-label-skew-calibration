"""Redraw Figure 4 (B5 reliability) from the saved B5_reliability_summary.csv.
Plot code copied from analyze_B5.py (v2, frozen; not modified); only the note text
changes, to state that most intervals are smaller than the markers.
Usage: python3 -I redraw_fig4.py <B5_reliability_summary.csv> <out_png>"""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
ROUND = 40
MODELS = [('M1', 'Pooled (A3 C1)', 'EVAL'), ('M2', 'v1 federated control', 'EVAL'),
          ('M3', 'v1 highest-prevalence outage', 'EVAL'), ('M4', 'B2 control, raw', 'EVAL'),
          ('M5', 'B2 control + LA', 'EVAL'), ('M4', 'B2 control, raw', 'E'), ('M5', 'B2 control + LA', 'E')]
rows = list(csv.DictReader(open(src)))
rel_plot = {}
for mk, name, st in MODELS:
    r = sorted([x for x in rows if x['model'] == mk and x['eval_set'] == st and int(x['round']) == ROUND], key=lambda x: int(x['bin']))
    assert len(r) == 10, (mk, st, len(r))
    rel_plot[(mk, st)] = [(float(x['mean_pred']), float(x['obs_rate']), float(x['obs_rate_t_lo']), float(x['obs_rate_t_hi'])) for x in r]
widths = [x[3] - x[2] for v in rel_plot.values() for x in v]

ink, ink2, grid, surf = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
col = {'M1': '#2a78d6', 'M2': '#eb6834', 'M3': '#1baf7a', 'M4': '#eda100', 'M5': '#e87ba4'}
mkr = {'M1': 'o', 'M2': 's', 'M3': '^', 'M4': 'D', 'M5': 'v'}
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': ink2, 'axes.labelcolor': ink, 'xtick.color': ink2,
                     'ytick.color': ink2, 'axes.facecolor': surf, 'figure.facecolor': surf, 'savefig.facecolor': surf})
lim = max(max(max(r[0], r[3]) for r in v) for v in rel_plot.values())
lim = float(np.ceil(lim * 10 + 1e-9) / 10)
fig, axes = plt.subplots(2, 4, figsize=(11, 5.8), constrained_layout=True)
for ax, (mk, name, st) in zip(axes.flat, MODELS):
    rp = np.array(rel_plot[(mk, st)])
    ax.plot([0, lim], [0, lim], color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.errorbar(rp[:, 0], rp[:, 1], yerr=[rp[:, 1] - rp[:, 2], rp[:, 3] - rp[:, 1]], color=col[mk], lw=2,
                marker=mkr[mk], ms=5, mec=surf, mew=1, capsize=2, elinewidth=1, zorder=3)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal')
    ax.grid(color=grid, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f'{name}\n{st}, round {ROUND}', fontsize=8, color=ink)
    ax.set_xlabel('Mean predicted risk'); ax.set_ylabel('Observed rate')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
ax = axes.flat[-1]; ax.axis('off')
ax.text(0, 0.95, 'Reliability, 10 equal-mass bins per run.\nPoint: mean over 8 seeds (federated runs\n'
        'averaged over alpha 0.2, 0.5, 1 within seed).\nBars: t-based 95% interval of the observed\n'
        f'rate across seeds (median width {np.median(widths):.3f};\nmost are hidden by the markers).\n'
        'Dashed: perfect calibration. Nothing fitted;\nLA shift from training label counts.',
        va='top', fontsize=8, color=ink2, transform=ax.transAxes)
fig.savefig(out, dpi=300)
print('median width', np.median(widths), 'max', max(widths))
