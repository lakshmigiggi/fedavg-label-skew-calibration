"""Protocol v4 Section 8, Block D4: outage re-analysis. POST HOC (the v1 outage results are known). Saved v1 outputs
only; no training, no re-estimation of any v1 quantity.

Predicted shift per cell (24 H cells, 24 R cells; alpha in {0.2, 0.5, 1} x seeds 92..162):
  dm = m(S_present) - m(All), m(S) = sum_{k in S} (n_k / N_S) logit(p_k), p_k clipped to [1e-6, 1 - 1e-6] (v2 definition),
  with n_k and p_k from the v1 control run's client_round_stats.csv (round 1; full clients, v1 had no hold-out) and
  S_present = the clients available in rounds 21-40 of the outage arm (client_round_stats.csv 'available'; checked
  against the absent lists in random4_per_cell.csv).
Observed difference: outage-minus-control calibration intercept a1 (logit scale; sigmoid(a1 + z), slope fixed at 1, on
  EVAL), averaged over rounds 21-40:
  H: results_alpha/confirm_analysis/slope_a<alpha>/slope_scores.csv (variant 'raw'; arms 'outage' and 'control');
     cross-checked against D_R_intercept_a1_OUT + H_minus_R_intercept_a1_OUT of random4_per_cell.csv.
  R: gr4_random4_analysis_2026-10-31/random4_per_cell.csv, column D_R_intercept_a1_OUT (R minus control, rounds 21-40).
  If the R values are not in the saved outputs, D4 reports that and stops (protocol Section 8).
Prediction (protocol v4.1 Section 8; clarification 8): a1 is the logit shift the model needs, so delta a1 ~ -dm; the
  observed outage-minus-control difference in a1 has the OPPOSITE sign to dm in at least 20 of the 24 R cells and at
  least 20 of the 24 H cells. Reported per arm (count of opposite-sign cells, and whether >= 20 of 24).
Also reported: Pearson r, OLS slope and intercept of observed on dm, the ratio observed / dm per cell (median) and
the OLS residuals, for H, R and pooled.
Gate: own hash = v4 freeze record. Refuses if output/ exists. --dry-run ROOT (pre-freeze dry run only)."""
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
rc = core.rc

ALPHAS = ['0.2', '0.5', '1']
SEEDS = list(range(92, 163, 10))
OUT_ROUNDS = range(21, 41)
ARM_DIRS = {'control': 'runs_v8_confirm_control', 'H': 'runs_v8_confirm_outage', 'R': 'runs_v8_random4'}


def m_of(n, p, members):
    n = np.asarray(n, float)[members]
    p = np.clip(np.asarray(p, float)[members], rc.CLIP, 1 - rc.CLIP)
    return float(((n / n.sum()) * np.log(p / (1 - p))).sum())


def client_stats(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    r1 = sorted((r for r in rows if r['round'] == '1'), key=lambda r: int(r['client']))
    n = [int(r['n']) for r in r1]
    p = [float(r['prevalence']) for r in r1]
    absent = sorted({int(r['client']) for r in rows if int(r['round']) in OUT_ROUNDS and r['available'] == '0'})
    absent_other = sorted({int(r['client']) for r in rows if int(r['round']) not in OUT_ROUNDS and r['available'] == '0'})
    return n, p, absent, absent_other


def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.column_stack([x, np.ones(len(x))])
    (b, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(b), float(c), (y - (b * x + c)).tolist()


def stats(dm, obs):
    dm, obs = np.asarray(dm, float), np.asarray(obs, float)
    b, c, res = fit_line(dm, obs)
    opposite = int(np.sum(np.sign(obs) == -np.sign(dm)))
    return {'n': len(dm), 'n_cells_opposite_sign': opposite, 'pearson_r': core.pearson(dm, obs),
            'ols_slope': b, 'ols_intercept': c, 'median_ratio_observed_over_dm': float(np.median(obs / dm)),
            'residuals': res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    OUT = P['D4'] / 'output'
    if OUT.exists():
        print('REFUSED: results_v4/D4/output exists (D4 is run once)'); return 2
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'analyze_D4_outage.py', gate)
    r4 = {(r['alpha'], int(r['seed'])): r for r in csv.DictReader(open(P['r4_per_cell'], encoding='utf-8'))}
    have_R = all('D_R_intercept_a1_OUT' in r and r['D_R_intercept_a1_OUT'] not in ('', 'nan') for r in r4.values())
    inputs = {'random4_per_cell.csv': core.sha256(P['r4_per_cell'])}
    if not have_R or len(r4) != 24:
        OUT.mkdir(parents=True)
        res = {'script': 'analyze_D4_outage.py', 'script_sha256': me, 'run_at': core.now_ist(), 'dry_run': P['dry_run'],
               'post_hoc': True, 'stopped': 'R-arm a1 differences are not in the saved outputs (protocol Section 8)',
               'inputs_sha256': inputs}
        (OUT / 'D4_summary.json').write_text(json.dumps(res, indent=2))
        print(res['stopped']); return 0
    slope = {}
    for al in ALPHAS:
        f = P['v1_slope'] / f'slope_a{al}' / 'slope_scores.csv'
        inputs[f'slope_a{al}/slope_scores.csv'] = core.sha256(f)
        for r in csv.DictReader(open(f, encoding='utf-8')):
            if r['variant'] == 'raw' and r['status_a1'] == 'ok':
                slope[(al, r['arm'], int(r['seed']), int(r['round']))] = float(r['a1'])
    cells = []
    for al in ALPHAS:
        for s in SEEDS:
            st = {}
            for arm, d in ARM_DIRS.items():
                f = P['v1_runs'] / d / f'a{al}' / f'seed_{s}' / 'standard' / 'client_round_stats.csv'
                inputs[f'{d}/a{al}/seed_{s}/client_round_stats.csv'] = core.sha256(f)
                st[arm] = client_stats(f)
            n, p = st['control'][0], st['control'][1]
            gate(all(st[x][0] == n and np.allclose(st[x][1], p, rtol=0, atol=1e-12) for x in ('H', 'R'))
                 and not st['control'][2] and not any(st[x][3] for x in ARM_DIRS),
                 f'a{al} s{s}: same clients in all arms; control has no absence; absences only in rounds 21-40')
            r = r4[(al, s)]
            gate(st['H'][2] == sorted(int(x) for x in r['absent_H'].split()) and st['R'][2] == sorted(int(x) for x in r['absent_R'].split()),
                 f'a{al} s{s}: absent clients match random4_per_cell.csv (H {st["H"][2]}, R {st["R"][2]})')
            allc = list(range(len(n)))
            m_all = m_of(n, p, allc)
            row = {'alpha': al, 'seed': s, 'absent_H': st['H'][2], 'absent_R': st['R'][2]}
            for arm in ('H', 'R'):
                present = [k for k in allc if k not in st[arm][2]]
                row[f'dm_{arm}'] = m_of(n, p, present) - m_all
            have = all((al, x, s, t) in slope for x in ('outage', 'control') for t in OUT_ROUNDS)
            gate(have, f'a{al} s{s}: slope_scores has a1 for outage and control in rounds 21-40')
            row['obs_H_slope_scores'] = float(np.mean([slope[(al, 'outage', s, t)] - slope[(al, 'control', s, t)] for t in OUT_ROUNDS]))
            row['obs_H_random4'] = float(r['D_R_intercept_a1_OUT']) + float(r['H_minus_R_intercept_a1_OUT'])
            row['obs_R'] = float(r['D_R_intercept_a1_OUT'])
            cells.append(row)
    diffH = max(abs(c['obs_H_slope_scores'] - c['obs_H_random4']) for c in cells)
    gate(diffH < 1e-6, f'H a1 difference: slope_scores and random4_per_cell agree (max |diff| {diffH:.1e})')
    sH = stats([c['dm_H'] for c in cells], [c['obs_H_slope_scores'] for c in cells])
    sR = stats([c['dm_R'] for c in cells], [c['obs_R'] for c in cells])
    sP = stats([c['dm_H'] for c in cells] + [c['dm_R'] for c in cells],
               [c['obs_H_slope_scores'] for c in cells] + [c['obs_R'] for c in cells])
    verdict = {arm: {'n_cells_opposite_sign': s['n_cells_opposite_sign'], 'n_cells': s['n'],
                     'prediction_met': bool(s['n_cells_opposite_sign'] >= 20)} for arm, s in (('R', sR), ('H', sH))}
    OUT.mkdir(parents=True)
    core.write_csv(OUT / 'D4_per_cell.csv', [{k: (' '.join(map(str, v)) if isinstance(v, list) else v) for k, v in c.items()}
                                             for c in cells])
    res = {'script': 'analyze_D4_outage.py', 'script_sha256': me, 'run_at': core.now_ist(), 'dry_run': P['dry_run'],
           'protocol_sha256': frz['protocol_sha256'], 'post_hoc': True, 'checks_passed': gate.n_pass, 'checks': gate.checks,
           'inputs_sha256': inputs, 'H': sH, 'R': sR, 'pooled': sP, 'prediction_by_arm': verdict,
           'prediction_rule': 'delta a1 opposite in sign to dm in >= 20 of 24 cells, separately for R and H (v4.1 Section 8)',
           'max_abs_diff_H_slope_scores_vs_random4': diffH}
    (OUT / 'D4_summary.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ('checks', 'inputs_sha256')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
