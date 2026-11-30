"""Build manuscript/supplement tables for protocol v3 from C1_results.csv and
C1_H5_H6_and_decision.json / holm_v3_results.json. Reads outputs only.

Usage: python3 -I make_v3_tables.py <analysis_dir> <holm_json> <out_md>
"""
import csv
import json
import sys

ana, holm_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = list(csv.DictReader(open(f"{ana}/C1_results.csv")))
dec = json.load(open(f"{ana}/C1_H5_H6_and_decision.json"))
holm = json.load(open(holm_path))["results"]
M = "−"
METHODS = ["RAW", "LA", "FIR", "MMT", "FPS", "FTS", "FIR-5", "FIR-1"]


def f(x, d=4, sign=True):
    x = float(x)
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", M)


def get(eset, method, q, group="mean over alpha"):
    hit = [r for r in rows if r["set"] == eset and r["group"] == group and r["method"] == method and r["quantity"] == q]
    assert len(hit) == 1, (eset, method, q, group, len(hit))
    return hit[0]


def mci(r, d=4, sign=True):
    return f"{f(r['mean'], d, sign)} [{f(r['t_lo'], d, sign)}, {f(r['t_hi'], d, sign)}]"


def pfmt(p):
    p = float(p)
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"{m} × 10{''.join('⁰¹²³⁴⁵⁶⁷⁸⁹'[int(c)] if c.isdigit() else '⁻' for c in str(int(e)))}"
    return f"{p:.3f}"


lines = []
# ---- Table A: hypotheses
h5, h6 = dec["H5_primary_E"], dec["H6_primary_E"]
s5, s6 = dec["sensitivity_EVAL"]["H5"], dec["sensitivity_EVAL"]["H6"]
lines.append("TABLE_HYP")
lines.append("| Hypothesis | Quantity (seed mean over α; n = 20) | Mean [95% CI] | Seeds favouring LA | p (Holm) | Result |")
lines.append("|---|---|---|---|---|---|")
lines.append(f"| H5 (primary) | Q = \\|C_LA\\| − \\|C_RAW\\| on E | {f(h5['mean'])} [{f(h5['t_lo'])}, {f(h5['t_hi'])}] | {h5['n_neg']}/20 | {pfmt(holm['H5']['p_holm'])} | {holm['H5']['final_status'].capitalize()} |")
N, Nm = h6["N"], h6["N_minus_margin"]
lines.append(f"| H6 (primary) | N = \\|C_LA\\| − \\|C_FIR\\| on E; margin 0.005 | {f(N['mean'])} [{f(N['t_lo'])}, {f(N['t_hi'])}] | {N['n_neg']}/20 | {pfmt(holm['H6']['p_holm'])} | {holm['H6']['final_status'].capitalize()} |")
lines.append(f"| H5, EVAL (sensitivity) | Q on EVAL | {f(s5['mean'])} [{f(s5['t_lo'])}, {f(s5['t_hi'])}] | {s5['n_neg']}/20 | {pfmt(s5['signflip_p'])}ᵃ | Criteria met |")
lines.append(f"| H6, EVAL (sensitivity) | N on EVAL | {f(s6['N']['mean'])} [{f(s6['N']['t_lo'])}, {f(s6['N']['t_hi'])}] | {s6['N']['n_neg']}/20 | — | Criteria not met |")
lines.append("")
lines.append(f"FOOT: For H6, the p value tests N − 0.005 (mean {f(Nm['mean'])} [{f(Nm['t_lo'])}, {f(Nm['t_hi'])}]); success required its upper limit below 0.005 for N and mean N − 0.005 < 0. ᵃ Unadjusted; the sensitivity analyses were not part of the Holm family.")
lines.append("")

# ---- Table B: methods on E (and EVAL)
for eset in ("E", "EVAL"):
    lines.append(f"TABLE_METHODS_{eset}")
    lines.append("| Method | Offset [95% CI] | \\|Offset\\| | ECE | Brier | NB 0.10 | NB 0.20 | NB 0.30 | Top decile |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    info = {"RAW": "—", "LA": "Label counts", "FIR": "Client-held labels (10%)", "MMT": "Label counts; predictions on training rows",
            "FPS": "Client-held labels (10%)", "FTS": "Client-held labels (10%)", "FIR-5": "Client-held labels (5%)", "FIR-1": "Client-held labels (1%)"}
    for m in METHODS:
        o = get(eset, m, "offset"); a = get(eset, m, "abs_offset"); e = get(eset, m, "ece"); b = get(eset, m, "brier")
        nb = " | ".join(f(get(eset, m, f"nb_{t}")["mean"], 4, False) for t in ("0.10", "0.20", "0.30"))
        td = get(eset, m, "top_decile_offset")
        name = m + (" (n = 16)" if m == "FPS" else "")
        lines.append(f"| {name} | {mci(o)} | {f(a['mean'], 4, False)} | {f(e['mean'], 4, False)} | {f(b['mean'], 4, False)} | {nb} | {f(td['mean'], 3)} |")
    lines.append("")

# ---- Table C: per-alpha offsets on E for supplement
lines.append("TABLE_ALPHA")
lines.append("| Method | Set | α = 0.2 | α = 0.5 | α = 1 |")
lines.append("|---|---|---|---|---|")
for eset in ("E", "EVAL"):
    for m in METHODS:
        cells = []
        for a in ("0.2", "0.5", "1"):
            g = [r for r in rows if r["set"] == eset and r["method"] == m and r["quantity"] == "offset" and r["group"] in (f"alpha={a}", f"alpha {a}", a, f"alpha={float(a)}")]
            if len(g) != 1:
                cands = sorted({r['group'] for r in rows})
                raise SystemExit(f"group labels: {cands[:10]}")
            r = g[0]
            cells.append(f"{f(r['mean'])} (n = {r['n']})")
        lines.append(f"| {m} | {eset} | " + " | ".join(cells) + " |")
lines.append("")
open(out, "w").write("\n".join(lines))
print("\n".join(lines))
