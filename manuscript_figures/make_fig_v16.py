"""v16 figures from frozen v4 outputs (read-only):
 Figure 3: label vs covariate shift. (A) D1 synthetic: offset vs lambda for RAW, LA, MMT, FIR.
           (B) D2 BRFSS covariate clients: per-client offset on EVAL for RAW, LA, MMT.
 Figure 6: D4 outage theory test: counts-only shift dm vs observed change in a1, R and H arms.
Usage: python3 -I make_fig_v16.py <results_v4_dir> <partition_record.json> <out_dir>"""
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, PREC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"RAW": "#666666", "LA": "#f47230", "MMT": "#257de0", "FIR": "#00b894"}
MK = {"RAW": "o", "LA": "s", "MMT": "D", "FIR": "^"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

# ---------- Figure 3 ----------
d1 = list(csv.DictReader(open(f"{R}/D1/output/D1_per_setting.csv")))
lams = sorted({float(x["lambda"]) for x in d1})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=300, gridspec_kw={"width_ratios": [1, 1.45]})
summ = {}
for m in ("RAW", "LA", "MMT", "FIR"):
    mu, lo, hi = [], [], []
    for l in lams:
        v = np.array([float(x[f"offset_{m}"]) for x in d1 if float(x["lambda"]) == l])
        se = v.std(ddof=1) / np.sqrt(len(v)); mu.append(v.mean()); lo.append(v.mean() - 1.96 * se); hi.append(v.mean() + 1.96 * se)
    summ[m] = mu
    a.errorbar(lams, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], color=COL[m], marker=MK[m], ms=4.5, lw=1.6,
               mec="white", mew=0.8, capsize=0, label=m, zorder=3)
a.axhline(0, color=INK2, lw=0.8, zorder=1)
a.set_xticks(lams); a.set_xticklabels(["0\n(label)", "0.25", "0.5", "0.75", "1\n(covariate)"])
a.set_xlabel("Share of prevalence differences from covariates, λ")
a.set_ylabel("Offset (mean prediction − prevalence)")
a.set_title("A  Synthetic clients (exact local fits)", loc="left", fontsize=9, color=INK)
a.grid(axis="y", color=GRID, lw=0.6); a.legend(frameon=False, fontsize=7.5, loc="upper left")

pc = list(csv.DictReader(open(f"{R}/D2/analysis/D2_per_client_offsets.csv")))
clients = json.load(open(PREC))["clients"]
labels = [f"{(str(c['age5_range'][0]) + '+') if c['age5_range'][1] == 80 else (str(c['age5_range'][0]) + '–' + str(c['age5_range'][1]))}\n{'L' if c['bmi2'] == 0 else 'H'}" for c in clients]
x = np.arange(len(clients)); w = 0.26
for i, m in enumerate(("RAW", "LA", "MMT")):
    v = [next(float(r["mean"]) for r in pc if r["set"] == "EVAL" and r["method"] == m and int(r["client"]) == c["client"]) for c in clients]
    b.bar(x + (i - 1) * w, v, width=w - 0.03, color=COL[m], label=m, zorder=3)
b.axhline(0, color=INK2, lw=0.8)
b.set_xticks(x); b.set_xticklabels(labels, fontsize=6.3, rotation=0)
b.tick_params(axis="x", length=0)
b.set_xlabel("Client: age group × BMI (L below, H at or above median)")
b.set_title("B  BRFSS clients defined by age × BMI (EVAL)", loc="left", fontsize=9, color=INK)
b.grid(axis="y", color=GRID, lw=0.6); b.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_label_vs_covariate.png", dpi=300)

# ---------- Figure 6 ----------
d4 = list(csv.DictReader(open(f"{R}/D4/output/D4_per_cell.csv")))
fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=300)
stats = {}
for arm, dm, ob, c, mk in (("R", "dm_R", "obs_R", "#257de0", "o"), ("H", "dm_H", "obs_H_slope_scores", "#f47230", "s")):
    X = np.array([float(z[dm]) for z in d4]); Y = np.array([float(z[ob]) for z in d4])
    stats[arm] = (np.corrcoef(X, Y)[0, 1], np.polyfit(X, Y, 1)[0])
    ax.scatter(X, Y, s=26, c=c, marker=mk, edgecolors="white", linewidths=0.8, zorder=3,
               label=("Random four" if arm == "R" else "Highest-prevalence four") + " (r = " + f"{stats[arm][0]:.3f}".replace("-", "\u2212") + ")")
lim = np.array([-1.7, 1.9])
ax.plot(lim, -lim, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=2, label="Prediction: Δa₁ = −Δm")
ax.axhline(0, color=GRID, lw=0.8, zorder=1); ax.axvline(0, color=GRID, lw=0.8, zorder=1)
ax.set_xlabel("Counts-only shift Δm = m(present) − m(all) (logit)")
ax.set_ylabel("Observed change in intercept a₁,\noutage − control, rounds 21–40 (logit)")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_outage_theory.png", dpi=300)
print("D1 means", {m: [round(v, 4) for v in summ[m]] for m in summ}); print("D4", stats)
