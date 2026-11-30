"""Protocol v3 Section 5: Holm adjustment across the two primary hypotheses H5 and H6 (family alpha 0.05). Run ONCE.

Inputs (results_v3/C1/analysis/C1_H5_H6_and_decision.json, hash-checked against C1_analysis_outputs_record.json):
  H5 p = exact two-sided sign-flip p of the seed values Q on E;
  H6 p = exact two-sided sign-flip p of the seed values N - 0.005 on E.
Holm step-down, m = 2: sort ascending (ties in protocol order H5, H6); adjusted p_(i) = max_{j<=i} min(1, (m-j+1) p_(j)).
Final status:
  H5 met  <=> mean Q < 0 and t-interval upper limit < 0 and Holm-adjusted p <= 0.05;
  H6 met  <=> t-interval upper limit of mean N < 0.005 and mean(N - 0.005) < 0 and Holm-adjusted p <= 0.05;
  Section 7 row chosen from the H5/H6 status and, for H6 met, whether the interval for N lies below 0 or includes 0.
The EVAL sensitivity is not part of the family and is not adjusted.
H6 not evaluable (v3.1 Section 5: FIR failed in some run): H6 is "not met (not evaluable)" with the failed-fit count.
  Clarification 15 (authors): H6 then enters the Holm step with p = 1, because the family of two was fixed in advance,
  so H5 is adjusted as one of two hypotheses; this is flagged in the output.
Gates: own hash equals C1_prelaunch_record.json; protocol matches v3_freeze_record.json; the decision file's SHA-256
equals the outputs record and its analysis-script hash equals the pre-launch record; dry-run flags agree with the mode.
Refuses if holm_v3_results.json exists.
--dry-run ROOT (pre-freeze dry run only): all project-root paths re-based to ROOT.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRFSS = HERE.parent
C1 = BRFSS / 'results_v3' / 'C1'
FREEZE = BRFSS / 'v3_freeze_record.json'
PRELAUNCH = C1 / 'C1_prelaunch_record.json'
DECISION = C1 / 'analysis' / 'C1_H5_H6_and_decision.json'
OUTREC = C1 / 'C1_analysis_outputs_record.json'
OUT = C1 / 'holm' / 'holm_v3_results.json'
ORDER = ('H5', 'H6')
FAMILY_ALPHA = 0.05
DRY_RUN = False


def rebase(root):
    global BRFSS, C1, FREEZE, PRELAUNCH, DECISION, OUTREC, OUT, DRY_RUN
    root = Path(root).resolve()
    real = HERE.parent
    if 'results_v3' in root.parts or root == real or real in root.parents:
        raise SystemExit('REFUSED: --dry-run root must be outside the project root')
    BRFSS = root
    C1 = BRFSS / 'results_v3' / 'C1'
    FREEZE, PRELAUNCH = BRFSS / 'v3_freeze_record.json', C1 / 'C1_prelaunch_record.json'
    DECISION, OUTREC = C1 / 'analysis' / 'C1_H5_H6_and_decision.json', C1 / 'C1_analysis_outputs_record.json'
    OUT = C1 / 'holm' / 'holm_v3_results.json'
    DRY_RUN = True
IST = timezone(timedelta(hours=5, minutes=30))
CHECKS = []


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def check(cond, msg):
    CHECKS.append(msg)
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond:
        raise SystemExit(f'GATE FAILED: {msg}')


def holm(pvals):
    """pvals: dict name -> p (insertion order = tie order). Returns name -> (rank, multiplier, adjusted p)."""
    names = list(pvals)
    order = sorted(range(len(names)), key=lambda i: (pvals[names[i]], i))
    m, running, out = len(names), 0.0, {}
    for rank, i in enumerate(order, start=1):
        mult = m - rank + 1
        running = max(running, min(1.0, mult * pvals[names[i]]))
        out[names[i]] = (rank, mult, running)
    return out


def decide(d):
    """Pure decision step from the decision-file dict; returns results and the Section 7 row."""
    h5, h6 = d['H5_primary_E'], d['H6_primary_E']
    evaluable = h6.get('evaluable', True)
    p6 = h6['signflip_p'] if evaluable else 1.0              # not evaluable: enters Holm with p = 1 (cannot be rejected)
    adj = holm({'H5': h5['signflip_p'], 'H6': p6})
    res = {}
    crit5 = {'mean_Q_lt_0': bool(h5['mean'] < 0), 'Q_t_hi_lt_0': bool(h5['t_hi'] < 0)}
    crit6 = ({'N_t_hi_lt_margin': bool(h6['N']['t_hi'] < h6['margin']),
              'mean_N_minus_margin_lt_0': bool(h6['N_minus_margin']['mean'] < 0)} if evaluable
             else {'evaluable': False})
    for k, crit, p in (('H5', crit5, h5['signflip_p']), ('H6', crit6, h6['signflip_p'])):
        rank, mult, padj = adj[k]
        met = bool(all(crit.values()) and padj <= FAMILY_ALPHA)
        res[k] = {'p_unadjusted': p, 'holm_rank': rank, 'holm_multiplier': mult, 'p_holm': padj,
                  'unadjusted_criteria': crit, 'final_status': 'met' if met else 'not met'}
    res['H6']['interval_for_N'] = h6['interval_for_N']
    if not evaluable:
        res['H6'].update({'final_status': 'not met (not evaluable)', 'p_used_in_holm': 1.0,
                          'n_failed_FIR_fits': h6['n_failed_FIR_fits'], 'n_runs_with_failed_FIR': h6['n_runs_with_failed_FIR'],
                          'note': 'H6 not evaluable (FIR failed); entered the Holm step with p = 1 as implemented '
                                  '(clarification 15: the family of two was fixed in advance)'})
    rows = {'H5': 'H5 met' if res['H5']['final_status'] == 'met' else 'H5 not met'}
    if not evaluable:
        rows['H6'] = (f'H6 not met (not evaluable: {h6["n_failed_FIR_fits"]} failed FIR fit(s) in '
                      f'{h6["n_runs_with_failed_FIR"]} run(s))')
    elif res['H6']['final_status'] != 'met':
        rows['H6'] = 'H6 not met'
    elif h6['interval_for_N'] == 'below 0':
        rows['H6'] = 'H6 met, interval for N below 0'
    elif h6['interval_for_N'] == 'includes 0':
        rows['H6'] = 'H6 met, interval for N includes 0'
    else:
        rows['H6'] = 'H6 met, interval for N above 0 (no Section 7 row matches exactly; reported as such)'
    return res, rows


def self_test():
    r = holm({'a': 0.01, 'b': 0.04})
    assert abs(r['a'][2] - 0.02) < 1e-15 and abs(r['b'][2] - 0.04) < 1e-15
    r = holm({'a': 0.03, 'b': 0.03})                          # tie: protocol order, running max
    assert r['a'][0] == 1 and abs(r['a'][2] - 0.06) < 1e-15 and abs(r['b'][2] - 0.06) < 1e-15
    r = holm({'a': 0.6, 'b': 0.001})
    assert r['b'][0] == 1 and abs(r['b'][2] - 0.002) < 1e-15 and abs(r['a'][2] - 0.6) < 1e-15
    print('self-test PASS', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    if a.dry_run is not None:
        rebase(a.dry_run)
    if OUT.exists():
        print('REFUSED: holm_v3_results.json exists (Holm step is run once).'); return 2
    self_test()
    own = sha256(Path(__file__))
    pre = json.loads(PRELAUNCH.read_text(encoding='utf-8'))
    check(own == pre['scripts']['holm_v3.py'], f'holm_v3.py unchanged since pre-launch record ({own[:12]})')
    frz = json.loads(FREEZE.read_text(encoding='utf-8'))
    check(sha256(BRFSS / frz['protocol_file']) == frz['sha256'], 'protocol matches v3_freeze_record.json')
    rec = json.loads(OUTREC.read_text(encoding='utf-8'))
    h = sha256(DECISION)
    check(h == rec['outputs_sha256']['analysis/C1_H5_H6_and_decision.json'], f'decision file SHA-256 equals outputs record ({h[:12]})')
    d = json.loads(DECISION.read_text())
    check(d['script_sha256'] == pre['scripts']['analyze_C1.py'] == rec['analysis_script_sha256'],
          'analysis script hash agrees with pre-launch and outputs records')
    check(d['protocol_sha256'] == frz['sha256'], 'analysis ran under the frozen protocol')
    check(bool(d.get('dry_run', False)) == DRY_RUN and bool(pre.get('dry_run', False)) == DRY_RUN,
          f'decision file and pre-launch record are {"dry-run" if DRY_RUN else "real"} records, as this mode requires')
    h6ok = d['H6_primary_E'].get('evaluable', True)
    ps = [d['H5_primary_E']['signflip_p']] + ([d['H6_primary_E']['signflip_p']] if h6ok else [])
    check(all(isinstance(x, float) and 0 < x <= 1 for x in ps),
          'unadjusted sign-flip p values present' + ('' if h6ok else ' (H5 only; H6 not evaluable)'))
    res, rows = decide(d)
    out = {'script': 'holm_v3.py', 'script_sha256': own, 'run_at': datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST'),
           'protocol_sha256': frz['sha256'], 'dry_run': DRY_RUN, 'family_alpha': FAMILY_ALPHA, 'm': 2,
           'checks_passed': len(CHECKS),
           'input_file_sha256': {'analysis/C1_H5_H6_and_decision.json': h}, 'results': res, 'section7_rows': rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
