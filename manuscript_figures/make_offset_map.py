"""Expected-offset map (Tier A2): counts-only logit-averaging gap g_a versus
client heterogeneity. Reads only recorded client counts (partition_info and
the census-division partition record); reads no model outputs.

Usage: python3 -I make_offset_map.py <v2in_dir> <out_png> <out_json>
"""
import ast
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

v2, out_png, out_json = sys.argv[1], sys.argv[2], sys.argv[3]


def summarise(n, p):
    n = np.asarray(n, float); p = np.asarray(p, float)
    w = n / n.sum()
    pi = float((w * p).sum())
    lo = logit(p)
    m = float((w * lo).sum())
    tau = float(math.sqrt((w * (lo - m) ** 2).sum()))
    return {"pi": pi, "g_a": m - float(logit(pi)), "tau": tau,
            "bound_pp": 100 * abs(m - float(logit(pi))) * pi * (1 - pi)}


points = []
for a in ("a0.2", "a0.5", "a1"):
    for f in sorted(glob.glob(os.path.join(v2, "partitions", a, "partition_info_seed*.json"))):
        d = json.load(open(f))
        s = summarise(d["client_sizes"], d["client_positive_rate"])
        s.update(group=f"Dirichlet α = {d['alpha']:g}", seed=d["seed"])
        points.append(s)

rec = json.load(open(os.path.join(v2, "partitions", "natural", "partition_record.json")))
clients = rec["clients"]
if isinstance(clients, str):
    clients = ast.literal_eval(clients)
nat = summarise([c["n"] for c in clients], [c["prevalence"] for c in clients])
nat.update(group="Census divisions", seed=None)
assert abs(nat["g_a"] - rec["counts_only"]["All"]["g_a"]) < 1e-9, "g_a mismatch with record"
points.append(nat)

# Reference curve: many equal-size clients with logit-normal prevalences, pooled prevalence fixed.
PI = 0.151
z, wq = np.polynomial.hermite_e.hermegauss(80)
wq = wq / wq.sum()
taus = np.linspace(0, 2.5, 126)
curve = []
for t in taus:
    mu = brentq(lambda m: float((wq * expit(m + t * z)).sum()) - PI, -20, 20)
    curve.append(mu - float(logit(PI)))
curve = np.array(curve)

json.dump({"points": points, "curve": {"pi": PI, "tau": taus.tolist(), "g_a": curve.tolist()}},
          open(out_json, "w"), indent=1)

# ---- figure (static, print) ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
style = {
    "Dirichlet α = 0.2": dict(c="#257de0", m="o"),
    "Dirichlet α = 0.5": dict(c="#f47230", m="s"),
    "Dirichlet α = 1":   dict(c="#00b894", m="^"),
    "Census divisions":  dict(c=INK, m="D"),
}
fig, ax = plt.subplots(figsize=(6.3, 3.6), dpi=300)
ax.plot(taus, curve, color=INK2, lw=2, zorder=1,
        label="Reference: many equal-size clients,\nlogit-normal prevalences, pooled 0.151")
for g, st in style.items():
    pts = [p for p in points if p["group"] == g]
    ax.scatter([p["tau"] for p in pts], [p["g_a"] for p in pts], s=34, c=st["c"], marker=st["m"],
               edgecolors="white", linewidths=1.2, zorder=3, label=g)
ax.plot(taus, -(0.5 - PI) * taus ** 2, color=INK2, lw=1.4, ls=(0, (4, 3)), zorder=1,
        label="Closed form (Corollary A.3): $-(1/2-\\pi)\\,\\tau^2$")
ax.axhline(0, color=INK2, lw=0.8, zorder=0)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_xlabel("Spread of client log-odds prevalence (size-weighted SD, τ)", color=INK)
ax.set_ylabel("Logit-averaging gap $g_a$ (logit scale)", color=INK)
ax.tick_params(colors=INK2)
ax.annotate(f"Census divisions\nτ = {nat['tau']:.2f}, $g_a$ = {nat['g_a']:.3f}".replace("-", "\u2212"),
            xy=(nat["tau"], nat["g_a"]), xytext=(nat["tau"] + 0.12, -0.55),
            fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
ax.set_xlim(-0.02, 2.6)
ax.set_ylim(-2.15, 0.12)
fig.tight_layout()
fig.savefig(out_png, dpi=300)

for p in points:
    if p["group"] == "Census divisions":
        print("natural", {k: round(v, 4) for k, v in p.items() if isinstance(v, float)})
for g in list(style)[:3]:
    pts = [p for p in points if p["group"] == g]
    print(g, "tau %.2f-%.2f" % (min(p["tau"] for p in pts), max(p["tau"] for p in pts)),
          "g_a %.2f..%.2f" % (min(p["g_a"] for p in pts), max(p["g_a"] for p in pts)),
          "bound_pp %.1f-%.1f" % (min(p["bound_pp"] for p in pts), max(p["bound_pp"] for p in pts)))
for t in (0.25, 0.5, 1.0):
    i = int(round(t / 0.02))
    print("curve tau", t, "g_a %.3f" % curve[i], "bound_pp %.2f" % (100 * abs(curve[i]) * PI * (1 - PI)))
