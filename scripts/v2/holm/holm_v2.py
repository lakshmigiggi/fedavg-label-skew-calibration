"""Protocol v2.1 Section 5: Holm adjustment across the secondary hypotheses H1a, H1b, H3 and H4. Run ONCE.

Rule (clarification C7 in results_v2/B4/deviation_log.md, logged before any B4 output existed):
  inputs  H1a = exact sign-flip p of E3 - FedSGD (B1_H1_and_decision.json -> H1a_contrast_primary)
          H1b = B1_H1_and_decision.json -> H1b;  H3 = B3_H3_and_decision.json -> H3;  H4 = B4_H4_and_decision.json -> H4
  Holm step-down, family alpha 0.05, m = 4: sort ascending (ties in protocol order H1a, H1b, H3, H4);
  adjusted p_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j)).
  Final status 'met' only if every unadjusted criterion holds (mean < 0; for H1a also the manipulation check and the
  calibration part |mean| <= 0.01 with t-interval within +-0.015) AND the Holm-adjusted p <= 0.05.
Gates: own hash equals B4_prelaunch_record.json; protocol matches freeze record; each decision file's SHA-256 equals its
block's *_analysis_outputs_record.json, and its script hash and protocol hash agree. Refuses if holm_results.json exists.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
CBM = Path(r'F:\Research_work2\cbm_v10')
OUT = HERE / 'holm_results.json'
IST = timezone(timedelta(hours=5, minutes=30))
ORDER = ('H1a', 'H1b', 'H3', 'H4')
FAMILY_ALPHA = 0.05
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
    """pvals: dict name -> p (insertion order = tie order). Returns dict name -> (rank, multiplier, adjusted p)."""
    names = list(pvals)
    order = sorted(range(len(names)), key=lambda i: (pvals[names[i]], i))
    m, running, out = len(names), 0.0, {}
    for rank, i in enumerate(order, start=1):
        mult = m - rank + 1
        running = max(running, min(1.0, mult * pvals[names[i]]))
        out[names[i]] = (rank, mult, running)
    return out


def self_test():
    r = holm({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': 0.005})
    exp = {'a': 0.03, 'b': 0.06, 'c': 0.06, 'd': 0.02}
    assert all(abs(r[k][2] - v) < 1e-15 for k, v in exp.items()), r
    r = holm({'a': 0.0078125, 'b': 0.5, 'c': 0.0078125, 'd': 0.9})          # ties keep insertion order
    assert r['a'][0] == 1 and r['c'][0] == 2 and abs(r['c'][2] - 0.03125) < 1e-15 and r['d'][2] == 1.0
    print('self-test PASS', flush=True)


def load_decision(block, fname):
    rec = json.loads((V2 / block / f'{block}_analysis_outputs_record.json').read_text())
    path = V2 / block / 'analysis' / fname
    h = sha256(path)
    check(h == rec['outputs_sha256'][f'analysis/{fname}'],
          f'{block}: {fname} SHA-256 equals {block}_analysis_outputs_record.json ({h[:12]})')
    d = json.loads(path.read_text())
    check(d['script_sha256'] == rec['analysis_script_sha256'], f'{block}: analysis script hash agrees with output record')
    return d, h


def main():
    if OUT.exists():
        print('REFUSED: holm_results.json exists (Holm step is run once).')
        return 2
    self_test()
    run_at = datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')
    own = sha256(Path(__file__))
    pre = json.loads((V2 / 'B4' / 'B4_prelaunch_record.json').read_text())
    check(own == pre['holm_v2.py'], f'holm_v2.py unchanged since B4 pre-launch record ({own[:12]})')
    frz = json.loads((CBM / 'v2_freeze_record.json').read_text())
    check(sha256(CBM / 'protocol_v2.md') == frz['sha256'], 'protocol_v2.md matches v2_freeze_record.json')
    b1, h1 = load_decision('B1', 'B1_H1_and_decision.json')
    b3, h3 = load_decision('B3', 'B3_H3_and_decision.json')
    b4, h4 = load_decision('B4', 'B4_H4_and_decision.json')
    check(all(d['protocol_sha256'] == frz['sha256'] for d in (b1, b3, b4)), 'B1, B3, B4 analyses ran under the frozen protocol')

    cal, mc = b1['H1a_calibration'], b1['manipulation_check']
    calib_ok = bool(abs(cal['mean']) <= 0.01 and cal['t_lo'] >= -0.015 and cal['t_hi'] <= 0.015)
    mc_ok = bool(mc['mean'] >= 0.80)
    check(calib_ok == b1['decision']['H1a_calibration_part_met'] and mc_ok == b1['decision']['H1a_manipulation_check_passed'],
          'H1a calibration part and manipulation check recomputed from B1 numbers agree with B1 decision')
    src = {'H1a': (b1['H1a_contrast_primary'], 'B1_H1_and_decision.json: H1a_contrast_primary (E3 - FedSGD, E)'),
           'H1b': (b1['H1b'], 'B1_H1_and_decision.json: H1b (E5 - E1, E, rounds 1-60)'),
           'H3': (b3['H3'], 'B3_H3_and_decision.json: H3 (D outage - control, E, rounds 21-40)'),
           'H4': (b4['H4'], 'B4_H4_and_decision.json: H4 (fed LR - pooled LR, E, rounds 1-20, mean over alpha)')}
    check(all(isinstance(src[k][0]['signflip_p'], float) and 0 < src[k][0]['signflip_p'] <= 1 for k in ORDER),
          'four unadjusted sign-flip p values present')
    adj = holm({k: src[k][0]['signflip_p'] for k in ORDER})
    res = {}
    for k in ORDER:
        d = src[k][0]
        other = {'mean_lt_0': bool(d['mean'] < 0)}
        if k == 'H1a':
            other.update({'manipulation_check_AUROC_ge_0.80': mc_ok, 'calibration_part': calib_ok})
        rank, mult, padj = adj[k]
        met = bool(all(other.values()) and padj <= FAMILY_ALPHA)
        res[k] = {'source': src[k][1], 'mean': d['mean'], 't_lo': d['t_lo'], 't_hi': d['t_hi'],
                  'n_neg': d['n_neg'], 'n_pos': d['n_pos'], 'p_unadjusted': d['signflip_p'], 'holm_rank': rank,
                  'holm_multiplier': mult, 'p_holm': padj, 'unadjusted_criteria': other,
                  'final_status': 'met' if met else 'not met'}
    st = {k: res[k]['final_status'] == 'met' for k in ORDER}
    if st['H1a'] and st['H1b']:
        row1 = 'H1a and H1b met'
    elif st['H1a']:
        row1 = 'H1a met, H1b not monotone'
    else:
        row1 = 'H1a not met (FedSGD also under-predicts)' if b1['H1a_calibration']['mean'] < 0 else \
            'H1a not met (no Section 7 row matches exactly; reported as such)'
    sec7 = {'H1': row1, 'H3': 'H3 met' if st['H3'] else 'H3 not met',
            'H4': 'H4 met' if st['H4'] else 'H4 not met (no Section 7 row; reported as such)'}
    out = {'script': 'holm_v2.py', 'script_sha256': own, 'run_at': run_at, 'protocol_sha256': frz['sha256'],
           'family_alpha': FAMILY_ALPHA, 'm': 4, 'checks_passed': len(CHECKS),
           'input_files_sha256': {'B1/analysis/B1_H1_and_decision.json': h1, 'B3/analysis/B3_H3_and_decision.json': h3,
                                  'B4/analysis/B4_H4_and_decision.json': h4},
           'results': res, 'section7_rows': sec7}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"{'hyp':4s} {'mean':>10s} {'p_unadj':>10s} rank mult {'p_holm':>10s}  status")
    for k in ORDER:
        r = res[k]
        print(f"{k:4s} {r['mean']:+10.5f} {r['p_unadjusted']:10.7f} {r['holm_rank']:4d} {r['holm_multiplier']:4d} "
              f"{r['p_holm']:10.7f}  {r['final_status']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
