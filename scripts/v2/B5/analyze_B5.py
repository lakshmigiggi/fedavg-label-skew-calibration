"""Protocol v2.1, Block B5: clinical utility (no new training, nothing fitted).

Implements protocol_v2.md Section 4, B5:
  - reliability diagrams with 10 equal-mass bins;
  - decision-curve net benefit at thresholds 0.05-0.40 in steps of 0.01, plus treat-all and treat-none.

Models / evaluation sets (all at ROUND 40; choice fixed by the authors before this script was hashed, 2026-11-26):
  M1  pooled model, A3 arm C1 (seeds 92..162)                      EVAL only
  M2  v1 federated control (runs_v8_confirm_control, alpha 0.2/0.5/1)  EVAL only
  M3  v1 highest-prevalence k=4 outage, rounds 21-40 (runs_v8_confirm_outage) EVAL only
  M4  B2 control, raw (seeds 202..272, alpha 0.2/0.5/1)            EVAL and E
  M5  B2 control + LA (delta = -g_a(All) from training label counts) EVAL and E

Aggregation (fixed by the authors before hashing): every quantity is computed per run on that run's own
predictions; federated runs are averaged over alpha within seed; the seed (n = 8) is the unit; reported as the
mean over seeds with a t-based 95% interval (t_0.975,7 = 2.364624252).
Equal-mass bins: the run's predictions sorted (stable), split into 10 consecutive groups (np.array_split).
Net benefit at threshold t: TP/n - FP/n * t/(1-t), predicted positive if p >= t (the v1 rule p >= threshold).
Treat-all: prev - (1-prev) * t/(1-t). Treat-none: 0.
Nothing is fitted on E or anywhere else; LA's delta uses training label counts only. The test split is never
loaded (2025 validation labels are read from the v1 labels_and_split.npz files; brfss_processed.npz is not opened).

Refuses to run if analysis/ exists, if its own SHA-256 differs from B5_prelaunch_record.json, if the protocol
differs from v2_freeze_record.json, or if any input differs from the hashes in B5_prelaunch_record.json.
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
BR = V2.parent
CBM = Path(r'F:\Research_work2\cbm_v10')
OUT = HERE / 'analysis'
IST = timezone(timedelta(hours=5, minutes=30))
ALPHAS = ('0.2', '0.5', '1')
SEEDS_V1 = (92, 102, 112, 122, 132, 142, 152, 162)
SEEDS_V2 = (202, 212, 222, 232, 242, 252, 262, 272)
ROUND = 40
NBINS = 10
THRESHOLDS = np.round(np.arange(0.05, 0.40 + 1e-9, 0.01), 2)
T975_7 = 2.364624252
MODELS = [('M1', 'Pooled (A3 C1)', 'EVAL'), ('M2', 'v1 federated control', 'EVAL'),
          ('M3', 'v1 highest-prevalence outage', 'EVAL'), ('M4', 'B2 control, raw', 'EVAL'),
          ('M5', 'B2 control + LA', 'EVAL'), ('M4', 'B2 control, raw', 'E'), ('M5', 'B2 control + LA', 'E')]

CHECKS = []


def chk(cond, msg):
    CHECKS.append(msg)
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        print('STOPPED: check failed; no outputs written.')
        sys.exit(1)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def input_paths():
    """Every input file, keyed by a path relative to brfss_2025 (or 'cbm_v10/...')."""
    p = {}
    for s in SEEDS_V1:
        d = BR / 'results_centralized_A3' / 'runs' / 'C1' / f'seed_{s}'
        p[f'A3/C1/seed_{s}/round_probs_eval.npz'] = d / 'round_probs_eval.npz'
        p[f'A3/C1/seed_{s}/config.json'] = d / 'config.json'
        for arm in ('control', 'outage'):
            for a in ALPHAS:
                d = BR / 'results_alpha' / f'runs_v8_confirm_{arm}' / f'a{a}' / f'seed_{s}'
                p[f'v1_{arm}/a{a}/seed_{s}/config.json'] = d / 'config.json'
                p[f'v1_{arm}/a{a}/seed_{s}/round_probs.npz'] = d / 'standard' / 'round_probs.npz'
                p[f'v1_{arm}/a{a}/seed_{s}/labels_and_split.npz'] = d / 'standard' / 'labels_and_split.npz'
    for a in ALPHAS:
        for s in SEEDS_V2:
            d = V2 / 'B2' / 'runs' / f'a{a}' / f'seed_{s}'
            p[f'B2/a{a}/seed_{s}/round_logits.npz'] = d / 'round_logits.npz'
            p[f'B2/a{a}/seed_{s}/config.json'] = d / 'config.json'
    p['B2/run_log.json'] = V2 / 'B2' / 'run_log.json'
    p['B2/analysis/B2_per_run.csv'] = V2 / 'B2' / 'analysis' / 'B2_per_run.csv'
    p['data/E_2023_processed.npz'] = V2 / 'data' / 'E_2023_processed.npz'
    p['A3/A3_freeze_record.json'] = BR / 'results_centralized_A3' / 'A3_freeze_record.json'
    return p


def describe(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    h = T975_7 * sd / np.sqrt(len(v))
    return {'n': len(v), 'mean': m, 'sd': sd, 't_lo': m - h, 't_hi': m + h}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def g_a_all(cfg):
    n = np.array(cfg['client_sizes'], float)
    pos = np.array(cfg['client_positives'], float)
    p = np.clip(pos / n, 1e-6, 1 - 1e-6)
    w = n / n.sum()
    pi = (w * p).sum()
    return float((w * np.log(p / (1 - p))).sum() - np.log(pi / (1 - pi)))


def reliability(y, p):
    order = np.argsort(p, kind='stable')
    rows = []
    for k, idx in enumerate(np.array_split(order, NBINS)):
        rows.append((k + 1, len(idx), float(p[idx].mean()), float(y[idx].mean())))
    return rows


def net_benefit(y, p):
    n = len(y)
    out = []
    for t in THRESHOLDS:
        pred = p >= t
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def main():
    if OUT.exists():
        print('REFUSED: analysis/ already exists (B5 analysis is run once).')
        return 2
    run_at = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')

    # ---- integrity gates ----
    pre = json.loads((HERE / 'B5_prelaunch_record.json').read_text())
    own = sha256(Path(__file__))
    chk(own == pre['analyze_B5.py'], f'analysis script unchanged since pre-launch record ({own[:12]})')
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    chk(sha256(CBM / 'protocol_v2.md') == frz['sha256'] == pre['protocol_v2.md'],
        'protocol_v2.md matches v2_freeze_record.json and pre-launch record')
    paths = input_paths()
    chk(set(paths) == set(pre['inputs']), f'input list equals pre-launch record ({len(paths)} files)')
    bad = [k for k, v in paths.items() if sha256(v) != pre['inputs'][k]]
    chk(not bad, f'all {len(paths)} input hashes equal pre-launch record' + (f' (differ: {bad[:5]})' if bad else ''))

    rl = json.loads(paths['B2/run_log.json'].read_text())
    chk(len(rl['runs']) == 24 and all(r['exit_code'] == 0 for r in rl['runs']) and rl['inputs_unchanged']
        and rl['all_script_unchanged'], 'B2 run_log: 24 runs, all exit 0, script and inputs unchanged')

    # ---- labels ----
    ref = None
    for arm in ('control', 'outage'):
        for a in ALPHAS:
            for s in SEEDS_V1:
                with np.load(paths[f'v1_{arm}/a{a}/seed_{s}/labels_and_split.npz']) as z:
                    cur = (z['y_val'].copy(), z['fit_idx'].copy(), z['ev_idx'].copy(), bool(z['heldout']))
                if ref is None:
                    ref = cur
                elif not (np.array_equal(cur[0], ref[0]) and np.array_equal(cur[1], ref[1])
                          and np.array_equal(cur[2], ref[2])):
                    chk(False, f'v1 {arm} a{a} s{s}: labels/split identical to the first v1 run')
    y_val, fit_idx, ev_idx, heldout = ref
    chk(heldout and len(y_val) == 34254 and len(ev_idx) == 17128 and len(np.intersect1d(fit_idx, ev_idx)) == 0,
        'v1 labels/split: 34,254 validation rows, EVAL 17,128, FIT and EVAL disjoint, identical in all 48 v1 runs')
    y_ev = y_val[ev_idx].astype(np.int64)
    with np.load(paths['data/E_2023_processed.npz']) as z:
        y_E = z['y_E'].astype(np.int64)
    chk(len(y_E) == 418492 and int(y_E.sum()) == 59786, 'E: n = 418,492, 59,786 positive (protocol Section 3)')
    prev = {'EVAL': float(y_ev.mean()), 'E': float(y_E.mean())}

    # ---- round-40 predictions, per run ----
    preds = {}  # (model, set) -> {seed: [prob arrays over alpha]}

    def add(key, s, p):
        preds.setdefault(key, {}).setdefault(s, []).append(p)

    for s in SEEDS_V1:
        cfg = json.loads(paths[f'A3/C1/seed_{s}/config.json'].read_text())
        chk(cfg['test_data_loaded'] is False, f'A3 C1 s{s}: test not loaded')
        with np.load(paths[f'A3/C1/seed_{s}/round_probs_eval.npz']) as z:
            r = list(z['rounds'])
            chk(r == list(range(1, 61)) and np.array_equal(z['ev_idx'], ev_idx)
                and np.array_equal(z['y_eval'].astype(np.int64), y_ev),
                f'A3 C1 s{s}: rounds 1-60, EVAL indices and labels equal v1')
            p = z['probs_eval'][r.index(ROUND)].astype(np.float64)
        chk(p.shape == (17128,) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
            f'A3 C1 s{s}: round-{ROUND} EVAL probabilities valid')
        add(('M1', 'EVAL'), s, p)
        for arm, mk in (('control', 'M2'), ('outage', 'M3')):
            for a in ALPHAS:
                cfg = json.loads(paths[f'v1_{arm}/a{a}/seed_{s}/config.json'].read_text())
                sched = cfg['args']['schedule_file']
                ok_sched = (sched is None) if arm == 'control' else ('highest_prevalence_k4_r21-40' in sched)
                chk(cfg['args']['seed'] == s and cfg['test_data_loaded'] is False and ok_sched
                    and cfg['args']['mode'] == 'standard',
                    f'v1 {arm} a{a} s{s}: seed, mode standard, test not loaded, schedule '
                    + ('none' if arm == 'control' else 'highest-prevalence k4 r21-40'))
                with np.load(paths[f'v1_{arm}/a{a}/seed_{s}/round_probs.npz']) as z:
                    r = list(z['rounds'])
                    p = z['probs_eval'][r.index(ROUND)].astype(np.float64)
                chk(r == list(range(1, 61)) and p.shape == (17128,) and np.isfinite(p).all(),
                    f'v1 {arm} a{a} s{s}: round-{ROUND} EVAL probabilities valid')
                add((mk, 'EVAL'), s, p)

    b2rows = {(r['alpha'], int(r['seed'])): r for r in csv.DictReader(open(paths['B2/analysis/B2_per_run.csv']))}
    deltas = {}
    for a in ALPHAS:
        for s in SEEDS_V2:
            cfg = json.loads(paths[f'B2/a{a}/seed_{s}/config.json'].read_text())
            chk(cfg['test_data_loaded'] is False and cfg['E_labels_loaded'] is False,
                f'B2 a{a} s{s}: test not loaded, E labels not loaded in training')
            ga = g_a_all(cfg)
            chk(abs(ga - float(b2rows[(a, s)]['g_a_all'])) < 1e-12, f'B2 a{a} s{s}: g_a(All) equals B2 analysis')
            delta = -ga
            deltas[(a, s)] = delta
            with np.load(paths[f'B2/a{a}/seed_{s}/round_logits.npz']) as z:
                r = list(z['rounds'])
                zv = z['logits_val'][r.index(ROUND)].astype(np.float64)
                ze = z['logits_E'][r.index(ROUND)].astype(np.float64)
            chk(r == list(range(1, 61)) and zv.shape == (34254,) and ze.shape == (418492,)
                and np.isfinite(zv).all() and np.isfinite(ze).all(), f'B2 a{a} s{s}: round-{ROUND} logits valid')
            add(('M4', 'EVAL'), s, sigmoid(zv[ev_idx]))
            add(('M5', 'EVAL'), s, sigmoid(zv[ev_idx] + delta))
            add(('M4', 'E'), s, sigmoid(ze))
            add(('M5', 'E'), s, sigmoid(ze + delta))

    for (mk, st), d in preds.items():
        n_exp = 1 if mk == 'M1' else 3
        chk(len(d) == 8 and all(len(v) == n_exp for v in d.values()),
            f'{mk} {st}: 8 seeds x {n_exp} run(s)')

    # ---- compute ----
    OUT.mkdir(parents=False, exist_ok=False)
    rel_run, rel_sum, nb_run, nb_sum = [], [], [], []
    rel_plot, nb_plot = {}, {}
    for mk, name, st in MODELS:
        y = y_ev if st == 'EVAL' else y_E
        seeds = SEEDS_V1 if mk in ('M1', 'M2', 'M3') else SEEDS_V2
        alphas = ('-',) if mk == 'M1' else ALPHAS
        seed_pred, seed_obs, seed_nb = [], [], []
        for s in seeds:
            pr, ob, nbs = [], [], []
            for a, p in zip(alphas, preds[(mk, st)][s]):
                rel = reliability(y, p)
                nb = net_benefit(y, p)
                for b, n, mp, mo in rel:
                    rel_run.append([mk, name, st, ROUND, a, s, b, n, mp, mo])
                for t, v in zip(THRESHOLDS, nb):
                    nb_run.append([mk, name, st, ROUND, a, s, f'{t:.2f}', v])
                pr.append([x[2] for x in rel]); ob.append([x[3] for x in rel]); nbs.append(nb)
            seed_pred.append(np.mean(pr, 0)); seed_obs.append(np.mean(ob, 0)); seed_nb.append(np.mean(nbs, 0))
        seed_pred, seed_obs, seed_nb = map(np.array, (seed_pred, seed_obs, seed_nb))
        rp = []
        for b in range(NBINS):
            dp, do = describe(seed_pred[:, b]), describe(seed_obs[:, b])
            dd = describe(seed_obs[:, b] - seed_pred[:, b])
            rel_sum.append([mk, name, st, ROUND, b + 1, dp['mean'], dp['t_lo'], dp['t_hi'], do['mean'], do['t_lo'],
                            do['t_hi'], dd['mean'], dd['t_lo'], dd['t_hi']])
            rp.append((dp['mean'], do['mean'], do['t_lo'], do['t_hi']))
        rel_plot[(mk, st)] = rp
        npl = []
        for i, t in enumerate(THRESHOLDS):
            d = describe(seed_nb[:, i])
            nb_sum.append([mk, name, st, ROUND, f'{t:.2f}', d['mean'], d['sd'], d['t_lo'], d['t_hi']])
            npl.append((d['mean'], d['t_lo'], d['t_hi']))
        nb_plot[(mk, st)] = npl
    ref_rows = []
    for st in ('EVAL', 'E'):
        for t in THRESHOLDS:
            ta = prev[st] - (1 - prev[st]) * t / (1 - t)
            ref_rows.append([st, f'{t:.2f}', prev[st], ta, 0.0])

    def wcsv(fn, header, rows):
        with open(OUT / fn, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header)
            for r in rows:
                w.writerow([f'{x:.10g}' if isinstance(x, float) else x for x in r])

    wcsv('B5_reliability_per_run.csv', ['model', 'model_name', 'eval_set', 'round', 'alpha', 'seed', 'bin', 'n',
                                        'mean_pred', 'obs_rate'], rel_run)
    wcsv('B5_reliability_summary.csv', ['model', 'model_name', 'eval_set', 'round', 'bin', 'mean_pred', 'mean_pred_t_lo',
                                        'mean_pred_t_hi', 'obs_rate', 'obs_rate_t_lo', 'obs_rate_t_hi',
                                        'obs_minus_pred', 'obs_minus_pred_t_lo', 'obs_minus_pred_t_hi'], rel_sum)
    wcsv('B5_net_benefit_per_run.csv', ['model', 'model_name', 'eval_set', 'round', 'alpha', 'seed', 'threshold',
                                        'net_benefit'], nb_run)
    wcsv('B5_net_benefit_summary.csv', ['model', 'model_name', 'eval_set', 'round', 'threshold', 'net_benefit_mean',
                                        'sd_over_seeds', 't_lo', 't_hi'], nb_sum)
    wcsv('B5_net_benefit_reference.csv', ['eval_set', 'threshold', 'prevalence', 'treat_all', 'treat_none'], ref_rows)

    # ---- figures ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, ink2, grid, surf = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    col = {'M1': '#2a78d6', 'M2': '#eb6834', 'M3': '#1baf7a', 'M4': '#eda100', 'M5': '#e87ba4'}
    ls = {'M1': '-', 'M2': '--', 'M3': '-.', 'M4': ':', 'M5': '-'}
    mkr = {'M1': 'o', 'M2': 's', 'M3': '^', 'M4': 'D', 'M5': 'v'}
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': ink2, 'axes.labelcolor': ink, 'xtick.color': ink2,
                         'ytick.color': ink2, 'axes.facecolor': surf, 'figure.facecolor': surf,
                         'savefig.facecolor': surf})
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
            'rate across seeds. Dashed: perfect calibration.\nNothing fitted; LA shift from training\nlabel counts.',
            va='top', fontsize=8, color=ink2, transform=ax.transAxes)
    fig.savefig(OUT / 'B5_reliability.png', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, st in zip(axes, ('EVAL', 'E')):
        ta = np.array([r[3] for r in ref_rows if r[0] == st])
        lo_all = []
        for mk, name, s2 in MODELS:
            if s2 != st:
                continue
            v = np.array(nb_plot[(mk, st)])
            lo_all.append(v.min())
            ax.fill_between(THRESHOLDS, v[:, 1], v[:, 2], color=col[mk], alpha=0.18, lw=0)
            ax.plot(THRESHOLDS, v[:, 0], color=col[mk], lw=2, ls=ls[mk], marker=mkr[mk], ms=4, markevery=5,
                    mec=surf, label=name)
        ax.plot(THRESHOLDS, ta, color=ink2, lw=1.5, ls=(0, (6, 2)), label='Treat all')
        ax.plot(THRESHOLDS, np.zeros_like(THRESHOLDS), color=ink, lw=1.2, ls=(0, (1, 2)), label='Treat none')
        top = max(max(np.array(nb_plot[(m, st)])[:, 2].max() for m, _, s2 in MODELS if s2 == st), ta.max())
        ax.set_ylim(min(-0.02, min(lo_all) - 0.005), top + 0.01)
        ax.set_xlim(THRESHOLDS[0], THRESHOLDS[-1])
        ax.grid(color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_title(f'Decision curve, {st} (prevalence {prev[st]:.4f}), round {ROUND}', fontsize=9, color=ink)
        ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
        ax.legend(frameon=False, fontsize=7, labelcolor=ink)
    fig.savefig(OUT / 'B5_decision_curves.png', dpi=300)
    plt.close(fig)

    # ---- record ----
    key_t = ('0.10', '0.15', '0.20', '0.30')
    table = {f'{r[0]} {r[2]}': {} for r in nb_sum}
    for r in nb_sum:
        if r[4] in key_t:
            table[f'{r[0]} {r[2]}'][r[4]] = {'mean': r[5], 't_lo': r[7], 't_hi': r[8]}
    for r in ref_rows:
        if r[1] in key_t:
            table.setdefault(f'treat_all {r[0]}', {})[r[1]] = r[3]
    files = sorted(p.name for p in OUT.iterdir())
    rec = {'script': 'analyze_B5.py', 'script_sha256': own, 'run_at': run_at,
           'protocol_sha256': frz['sha256'], 'round': ROUND, 'n_bins': NBINS,
           'thresholds': [f'{t:.2f}' for t in THRESHOLDS], 'prevalence': prev,
           'models': {mk: name for mk, name, _ in MODELS}, 'checks_passed': len(CHECKS),
           'net_benefit_key_thresholds': table,
           'outputs_sha256': {f: sha256(OUT / f) for f in files}}
    (OUT / 'B5_record.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != 'thresholds'}, indent=1))
    print('\nNet benefit (mean over 8 seeds [t 95% CI]) at key thresholds, round 40')
    print(f'{"model / set":42s}' + ''.join(f'{t:>26s}' for t in key_t))
    for mk, name, st in MODELS:
        d = table[f'{mk} {st}']
        print(f'{(name + " / " + st):42s}' + ''.join(
            f'{d[t]["mean"]:+9.5f} [{d[t]["t_lo"]:+.5f},{d[t]["t_hi"]:+.5f}]'.rjust(26) for t in key_t))
    for st in ('EVAL', 'E'):
        d = table[f'treat_all {st}']
        print(f'{("Treat all / " + st):42s}' + ''.join(f'{d[t]:+9.5f}'.rjust(26) for t in key_t))
    print(f'{"Treat none":42s}' + ''.join(f'{0:+9.5f}'.rjust(26) for t in key_t))
    return 0


if __name__ == '__main__':
    sys.exit(main())
