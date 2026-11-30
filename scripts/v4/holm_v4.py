"""Protocol v4 Section 5: Holm adjustment across the two primary hypotheses H7 and H8 (family alpha 0.05). Run ONCE.

Inputs: results_v4/D2/analysis/D2_H7_H8_and_decision.json, hash-checked against D2_outputs_record.json.
  H7 p = exact two-sided sign-flip p of Q_c on EVAL; H8 p = exact two-sided sign-flip p of M_c on EVAL.
Holm step-down, m = 2 (holm() copied from v3/holm_v3.py): sort ascending (ties in protocol order H7, H8);
  adjusted p_(i) = max_{j<=i} min(1, (m-j+1) p_(j)).
Final status: met <=> mean > 0 and t-interval lower limit > 0 and Holm-adjusted p <= 0.05 (each hypothesis).
H8 not evaluable (MMT failed in some run): "not met (not evaluable)" with the failed-fit count; H8 enters the Holm step
  with p = 1 (the v3.1 rule carries over; protocol v4.1 Sections 5 and 15, clarification 9); flagged.
Section 11 rows: "H7 and H8 met" / "H7 met, H8 not met" / "H7 not met".
The E sensitivity is not part of the family and is not adjusted.
Gates: own hash equals the v4 freeze and D2 pre-launch records; the decision file's SHA-256 equals the outputs record;
dry-run flags agree with the mode. Refuses if holm_v4_results.json exists.
--dry-run ROOT (pre-freeze dry run only)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('core_v4', HERE / 'core_v4.py')
core = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(core)
FAMILY_ALPHA = 0.05


def holm(pvals):
    """Verbatim from v3/holm_v3.py. pvals: dict name -> p (insertion order = tie order)."""
    names = list(pvals)
    order = sorted(range(len(names)), key=lambda i: (pvals[names[i]], i))
    m, running, out = len(names), 0.0, {}
    for rank, i in enumerate(order, start=1):
        mult = m - rank + 1
        running = max(running, min(1.0, mult * pvals[names[i]]))
        out[names[i]] = (rank, mult, running)
    return out


def decide(d):
    h7, h8 = d['H7_primary_EVAL'], d['H8_primary_EVAL']
    ev8 = h8.get('evaluable', True)
    p8 = h8['signflip_p'] if ev8 else 1.0
    adj = holm({'H7': h7['signflip_p'], 'H8': p8})
    res = {}
    for k, h, ev in (('H7', h7, True), ('H8', h8, ev8)):
        crit = h['unadjusted_criteria'] if ev else {'evaluable': False}
        rank, mult, padj = adj[k]
        met = bool(ev and all(crit.values()) and padj <= FAMILY_ALPHA)
        res[k] = {'p_unadjusted': h['signflip_p'], 'holm_rank': rank, 'holm_multiplier': mult, 'p_holm': padj,
                  'unadjusted_criteria': crit, 'final_status': 'met' if met else 'not met'}
    if not ev8:
        res['H8'].update({'final_status': 'not met (not evaluable)', 'p_used_in_holm': 1.0,
                          'n_failed_MMT_fits': h8['n_failed_MMT_fits'], 'n_runs_with_failed_MMT': h8['n_runs_with_failed_MMT'],
                          'note': 'H8 not evaluable (MMT failed); entered the Holm step with p = 1 as implemented'})
    m7, m8 = res['H7']['final_status'] == 'met', res['H8']['final_status'] == 'met'
    row = 'H7 and H8 met' if m7 and m8 else 'H7 met, H8 not met' if m7 else 'H7 not met'
    if not ev8:
        row += (f' (H8 not evaluable: {h8["n_failed_MMT_fits"]} failed MMT fit(s) in {h8["n_runs_with_failed_MMT"]} run(s))')
    return res, row


def self_test():
    r = holm({'a': 0.01, 'b': 0.04})
    assert abs(r['a'][2] - 0.02) < 1e-15 and abs(r['b'][2] - 0.04) < 1e-15
    r = holm({'a': 0.03, 'b': 0.03})
    assert r['a'][0] == 1 and abs(r['a'][2] - 0.06) < 1e-15 and abs(r['b'][2] - 0.06) < 1e-15
    r = holm({'a': 0.6, 'b': 0.001})
    assert r['b'][0] == 1 and abs(r['b'][2] - 0.002) < 1e-15 and abs(r['a'][2] - 0.6) < 1e-15
    print('self-test PASS', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, default=None, metavar='ROOT')
    a = ap.parse_args()
    P = core.project_paths(a.dry_run)
    D2 = P['D2']
    OUT = D2 / 'holm' / 'holm_v4_results.json'
    if OUT.exists():
        print('REFUSED: holm_v4_results.json exists (Holm step is run once).'); return 2
    self_test()
    gate = core.Gate()
    frz, me = core.freeze_gate(P, 'holm_v4.py', gate)
    pre = json.loads((D2 / 'D2_prelaunch_record.json').read_text(encoding='utf-8'))
    gate(pre['scripts']['holm_v4.py'] == me, 'holm_v4.py unchanged since the D2 pre-launch record')
    rec = json.loads((D2 / 'D2_outputs_record.json').read_text(encoding='utf-8'))
    dfile = D2 / 'analysis' / 'D2_H7_H8_and_decision.json'
    h = core.sha256(dfile)
    gate(h == rec['outputs_sha256']['analysis/D2_H7_H8_and_decision.json'], f'decision file SHA-256 equals outputs record ({h[:12]})')
    d = json.loads(dfile.read_text())
    gate(d['script_sha256'] == pre['scripts']['analyze_D2.py'] == rec['analysis_script_sha256'],
         'analysis script hash agrees with pre-launch and outputs records')
    gate(d['protocol_sha256'] == frz['protocol_sha256'], 'analysis ran under the frozen protocol')
    gate(bool(d.get('dry_run')) == P['dry_run'] and bool(pre.get('dry_run')) == P['dry_run'] and bool(rec.get('dry_run')) == P['dry_run'],
         f'decision, pre-launch and outputs records are {"dry-run" if P["dry_run"] else "real"} records, as this mode requires')
    ps = [d['H7_primary_EVAL']['signflip_p']] + ([d['H8_primary_EVAL']['signflip_p']] if d['H8_primary_EVAL'].get('evaluable', True) else [])
    gate(all(isinstance(x, float) and 0 < x <= 1 for x in ps), 'unadjusted sign-flip p values present')
    res, row = decide(d)
    out = {'script': 'holm_v4.py', 'script_sha256': me, 'run_at': core.now_ist(), 'protocol_sha256': frz['protocol_sha256'],
           'dry_run': P['dry_run'], 'family_alpha': FAMILY_ALPHA, 'm': 2, 'checks_passed': gate.n_pass,
           'input_file_sha256': {'analysis/D2_H7_H8_and_decision.json': h}, 'results': res, 'section11_row': row}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
