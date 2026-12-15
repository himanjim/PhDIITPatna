#!/usr/bin/env python3
"""Draw Figures 1 and 2 of the paper (run pmm_cost_model.py first).

Figure 1: paired heatmaps of net fiscal change over (m, s) at q = 0.30.
Figure 2: ranked one-at-a-time sensitivity (tornado) around the central case.
Writes PNG (300 dpi), PDF and SVG to ./figures plus the plot data CSVs.
"""
import csv
import re
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

import pmm_cost_model as M

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
P = M.load_inputs(os.path.join(ROOT, "model_inputs.csv"))
c_mid = (P["c_low"] + P["c_high"]) / 2

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})
# diverging blue (saving) <-> red (added cost) with grey midpoint (reference palette)
cmap = LinearSegmentedColormap.from_list(
    "div", ["#b8302f", "#ec4647", "#f4a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1
s_cells = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
m_cells = [round(0.1 * i, 1) for i in range(11)]
panels = [("(a) Excluding EVM capital avoidance", False), ("(b) Including allocated EVM capital avoidance", True)]
data = {}
rows = []
for _, inc in panels:
    Z = np.zeros((len(s_cells), len(m_cells)))
    for i, s in enumerate(s_cells):
        C = M.digital_cost(s, 0.3, P)["total"]
        for j, m in enumerate(m_cells):
            Z[i, j] = M.net_change(s, 0.3, m, c_mid, P, include_e=inc, C=C)[0]
            rows.append({"panel": "incl_evm" if inc else "excl_evm", "s": s, "m": m, "C_cr": round(C, 3),
                         "net_mid_c_cr": round(Z[i, j], 3)})
    data[inc] = Z
with open(os.path.join(FIG, "fig1_heatmap_data.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

vmax = max(abs(data[False]).max(), abs(data[True]).max())
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
s_fine = np.linspace(0.04, 0.42, 200)
for ax, (title, inc) in zip(axes, panels):
    Z = data[inc]
    x_edges = np.concatenate([[-0.05], np.array(m_cells) + 0.05])
    y_edges = np.concatenate([[0.025], np.array(s_cells) + 0.025])
    ax.pcolormesh(x_edges, y_edges, Z, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.0)
    for i, s in enumerate(s_cells):
        for j, m in enumerate(m_cells):
            v = Z[i, j]
            ax.text(m, s, f"{v:.0f}", ha="center", va="center", fontsize=6.2,
                    color="white" if abs(v) > 0.55 * vmax else TEXT)
    styles = {"low": ("--", P["c_low"]), "mid": ("-", c_mid), "high": (":", P["c_high"])}
    for tag, (ls, c) in styles.items():
        mstar = [M.breakeven_m(s, 0.3, c, P, include_e=inc) for s in s_fine]
        mstar = np.array(mstar)
        ok = mstar <= 1.05
        ax.plot(mstar[ok], s_fine[ok], ls, color="black", lw=1.4 if tag == "mid" else 1.0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.025, 0.425)
    ax.set_xticks(m_cells)
    ax.set_xticklabels([f"{int(m*100)}" for m in m_cells])
    ax.set_xlabel("m: freed station equivalents rationalised (%)")
    ax.set_title(title, fontsize=8.5, loc="left", color=TEXT)
axes[0].set_yticks(s_cells)
axes[0].set_yticklabels([f"{int(round(s*100))}" for s in s_cells])
for lab in axes[0].get_yticklabels():
    if lab.get_text() in ("5", "15", "30"):
        lab.set_fontweight("bold")
        lab.set_color(TEXT)
axes[0].set_ylabel("s: internet share of final votes (%)")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color="black", ls="--", lw=1.0, label="Break-even, c = ₹12,160"),
           Line2D([], [], color="black", ls="-", lw=1.4, label="Break-even, c = ₹16,682 (midpoint)"),
           Line2D([], [], color="black", ls=":", lw=1.0, label="Break-even, c = ₹21,204")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "Figure1_net_change_heatmap")

# ---------------------------------------------------------------- Figure 2
trows = list(csv.DictReader(open(os.path.join(OUTPUTS, "PMM_Tornado.csv"), encoding="utf-8")))
trows = [r for r in trows if float(r["swing_cr"]) >= 4.0][:16]
trows = trows[::-1]
def _lab(x):
    x = re.sub(r" cr\b", " crore", x.replace("Rs ", "₹").replace("doubled-plus", "higher rates"))
    x = x.replace("₹5,000/booth-day + ₹25 crore", "₹5,000 per booth-day + ₹25 crore")
    return x
for _r in trows:
    if _r["input"].startswith("Share of freed"):
        _r["low_label"], _r["high_label"], _r["input"] = "0%", "100%", "Share of freed capacity closed, m (base 50%)"
    _r["low_label"], _r["high_label"], _r["input"] = _lab(_r["low_label"]), _lab(_r["high_label"]), _lab(_r["input"])
base = float(trows[0]["base_cr"])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for i, r in enumerate(trows):
    lo, hi = float(r["net_low_cr"]), float(r["net_high_cr"])
    left, right = min(lo, hi), max(lo, hi)
    ax.barh(i, right - left, left=left, height=0.62, color="#84b9f3", edgecolor="#1757ac", lw=0.6)
    # end labels: input value tested at each end
    lab_lo, lab_hi = r["low_label"], r["high_label"]
    l_left, l_right = (lab_lo, lab_hi) if lo <= hi else (lab_hi, lab_lo)
    bb = dict(fc="white", ec="none", pad=0.6)
    ax.text(left - 6, i, l_left, ha="right", va="center", fontsize=6.6, color=TEXT2, bbox=bb, zorder=5)
    ax.text(right + 6, i, l_right, ha="left", va="center", fontsize=6.6, color=TEXT2, bbox=bb, zorder=5)
ax.axvline(base, color=TEXT, lw=1.0)
ax.axvline(0, color=TEXT2, lw=0.8, ls="--")
ax.set_yticks(range(len(trows)))
ax.set_yticklabels([r["input"] for r in trows], fontsize=7)
ax.set_xlabel("Net fiscal change for one general election (₹ crore, positive = saving)")
ax.text(base, len(trows) - 0.2, f"base {base:.0f} ".replace("-", "−"), fontsize=7, color=TEXT, va="bottom", ha="right")
ax.text(0, len(trows) - 0.2, " break-even", fontsize=7, color=TEXT2, va="bottom")
ax.xaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
lo_x = min(min(float(r["net_low_cr"]), float(r["net_high_cr"])) for r in trows)
hi_x = max(max(float(r["net_low_cr"]), float(r["net_high_cr"])) for r in trows)
ax.set_xlim(lo_x - 70, hi_x + 70)
fig.tight_layout()
save(fig, "Figure2_tornado")
with open(os.path.join(FIG, "fig2_tornado_data.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(trows[0].keys()))
    w.writeheader()
    w.writerows(trows[::-1])
print("figures written to", FIG)
