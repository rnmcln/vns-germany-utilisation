"""Figures for the manuscript (vector PDF). Plain matplotlib; no titles inside figures;
direct labels instead of legends; greyscale with one muted accent."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DER, RES = ROOT / "data" / "derived", ROOT / "results"
FIG = RES / "figures"; FIG.mkdir(parents=True, exist_ok=True)
TAB = RES / "tables"
NUM = json.loads((RES / "numbers.json").read_text())

ACCENT = "#4C6A92"     # muted blue (Nord frost, darkened for contrast on white)
DARK, MID, LIGHT = "#2E3440", "#6B6B6B", "#9A9A9A"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 0.8, "lines.markersize": 3.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 600,
    "axes.titlesize": 8, "legend.frameon": False})


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def end_label(ax, x, y, s, color, dy=0.0):
    ax.annotate(s, (x, y), xytext=(4, dy), textcoords="offset points", va="center", ha="left", fontsize=7, color=color)


cnt = pd.read_csv(TAB / "table1_episode_counts.csv").set_index("year")
yrs = cnt.index.values

# ---------------------------------------------------------------- Figure 1
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.55})
ax = axs[0]
series = [("epilepsy_G40", "Epilepsy (G40)", DARK, "o", True), ("depression_total", "Depression (F32, F33, F31.3–F31.5)", ACCENT, "s", True),
          ("other", "Other principal diagnosis", LIGHT, "^", True)]
for col, lab, c, mk, filled in series:
    ax.plot(yrs, cnt[col], color=c, marker=mk, mfc=c, mec=c, lw=0.8, clip_on=False)
ax.plot(yrs, cnt["system_c8"], color=MID, lw=0.6, ls=(0, (3, 2)), marker="o", mfc="white", mec=MID, ms=3, clip_on=False)
ymax = cnt["system_c8"].max() * 1.08
ax.set_ylim(0, ymax); ax.set_xlim(yrs.min() - 0.3, yrs.max() + 0.3)
ax.set_xticks(yrs); ax.set_ylabel("System implantation episodes per year")
last = yrs.max()
end_label(ax, last + 0.15, cnt.loc[last, "system_c8"], "All", MID)
end_label(ax, last + 0.15, cnt.loc[last, "epilepsy_G40"], "Epilepsy", DARK)
end_label(ax, last + 0.15, cnt.loc[last, "depression_total"], "Depression", ACCENT)
end_label(ax, last + 0.15, cnt.loc[last, "other"], "Other", "#6B6B6B")
letter(ax, "a")

ax = axs[1]
k = cnt["depression_total"].values; n = cnt["system_c8"].values
p = k / n
lo = stats.beta.ppf(0.025, k, n - k + 1); hi = stats.beta.ppf(0.975, k + 1, n - k)
ax.vlines(yrs, 100 * lo, 100 * hi, color=ACCENT, lw=0.8)
ax.plot(yrs, 100 * p, ls="none", marker="s", color=ACCENT, clip_on=False)
ax.set_ylim(0, max(45, 100 * hi.max() * 1.1)); ax.set_xlim(yrs.min() - 0.3, yrs.max() + 0.3); ax.set_xticks(yrs)
ax.set_ylabel("Depression-coded share of episodes (%)")
letter(ax, "b")
fig.savefig(FIG / "Figure1.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None}); fig.savefig(RES / "figures" / "_preview_Figure1.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
R = pd.read_csv(TAB / "table2_rates.csv").set_index("year")
ry = R.index.values
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.55})
ax = axs[0]
off = 0.08
ax.vlines(ry - off, R.epi_lo, R.epi_hi, color=DARK, lw=0.8)
ax.plot(ry - off, R.epi_rate, ls="none", marker="o", color=DARK)
ax.vlines(ry + off, R.dep_lo, R.dep_hi, color=ACCENT, lw=0.8)
ax.plot(ry + off, R.dep_rate, ls="none", marker="s", color=ACCENT)
ax.set_ylim(0, R.epi_hi.max() * 1.08); ax.set_xlim(ry.min() - 0.4, ry.max() + 0.4); ax.set_xticks(ry)
ax.set_ylabel("Implantation episodes per 100,000 inpatient\nepisodes with the same principal diagnosis")
end_label(ax, ry.max() + 0.12, R.epi_rate.iloc[-1], "Epilepsy", DARK)
end_label(ax, ry.max() + 0.12, R.dep_rate.iloc[-1], "Depression", ACCENT)
letter(ax, "a")
ax = axs[1]
ax.vlines(ry, R.rr_lo, R.rr_hi, color=DARK, lw=0.8)
ax.plot(ry, R.rate_ratio, ls="none", marker="o", mfc="white", mec=DARK, color=DARK)
prr = NUM["rates"]["pooled_rr"]
ax.axhspan(prr["lo"], prr["hi"], color="#E5E5E5", lw=0, zorder=0)
ax.axhline(prr["rr"], color=MID, lw=0.6, zorder=1)
ax.annotate(f"Pooled {prr['rr']:.1f}", (1.0, prr["rr"]), xycoords=("axes fraction", "data"), xytext=(4, 0),
            textcoords="offset points", va="center", fontsize=7, color=MID, annotation_clip=False)
ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
ax.set_ylim(1, max(20, R.rr_hi.max() * 1.15)); ax.set_xlim(ry.min() - 0.4, ry.max() + 0.4); ax.set_xticks(ry)
ax.set_ylabel("Rate ratio, epilepsy to depression")
letter(ax, "b")
fig.savefig(FIG / "Figure2.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None}); fig.savefig(RES / "figures" / "_preview_Figure2.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 3 (sensitivity)
S = pd.read_csv(TAB / "table3_sensitivity.csv")
labels = {"Primary": "Primary definition", "Bipolar": "Bipolar depressive episodes added",
          "Severe": "Severe-episode codes only", "Secondary": "Secondary-diagnosis reassignment",
          "InEK": "InEK DRG + PSY denominators", "Excluding": "Excluding 2020–2021"}
fig, ax = plt.subplots(figsize=(3.5, 2.2))
yy = np.arange(len(S))[::-1]
for i, (_, r) in zip(yy, S.iterrows()):
    lab = next(v for k_, v in labels.items() if r["analysis"].startswith(k_))
    c = ACCENT if r["analysis"].startswith("Primary") else DARK
    ax.hlines(i, r["lo"], r["hi"], color=c, lw=0.8)
    ax.plot(r["rr"], i, marker="s" if c == ACCENT else "o", color=c, ls="none")
    txt = lab + (" (2020–2025)" if str(r["years"]).startswith("2020") else "")
    ax.text(-0.04, i, txt, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
ax.set_xlim(1, max(10, S.hi.max() * 1.15)); ax.set_ylim(-0.6, len(S) - 0.4)
ax.set_xlabel("Pooled rate ratio, epilepsy to depression (95% CI)")
fig.savefig(FIG / "Figure3.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None}); fig.savefig(RES / "figures" / "_preview_Figure3.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 4 (all VNS procedure codes)
fig, ax = plt.subplots(figsize=(4.6, 2.7))
ser = [("any_vns_episode", "Any VNS code", DARK, "o", "white"), ("system_c8", "System (5-059.c8)", ACCENT, "s", ACCENT),
       ("generator_d8", "Generator only (5-059.d8)", MID, "D", MID),
       ("electrode_removal_a2", "Electrode removal (5-059.a2)", LIGHT, "v", "white"),
       ("electrode_84_without_c8", "Electrode without system code (5-059.84)", LIGHT, "^", LIGHT)]
for col, lab, c, mk, mf in ser:
    ax.plot(yrs, cnt[col], color=c, marker=mk, mfc=mf, mec=c, lw=0.8, clip_on=False)
ax.set_ylim(0, cnt["any_vns_episode"].max() * 1.08); ax.set_xlim(yrs.min() - 0.3, yrs.max() + 0.3); ax.set_xticks(yrs)
ax.set_ylabel("Episodes per year")
ylast = {col: cnt.loc[yrs.max(), col] for col, *_ in ser}
order = sorted(ser, key=lambda s_: ylast[s_[0]])
gap = cnt["any_vns_episode"].max() * 0.07
prev = -1e9
for col, lab, c, *_ in order:
    yv = max(ylast[col], prev + gap); prev = yv
    tc = c if c != LIGHT else "#6B6B6B"
    ax.annotate(lab, xy=(yrs.max(), ylast[col]), xytext=(yrs.max() + 0.55, yv), textcoords="data", va="center",
                fontsize=7, color=tc, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="#9A9A9A", shrinkA=0, shrinkB=3))
fig.savefig(FIG / "Figure4.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None}); fig.savefig(RES / "figures" / "_preview_Figure4.png", dpi=200); plt.close(fig)
print("figures written")
