"""Figure 1 of the final report. Reads fig_data.npz (written on the Mac from the saved embeddings)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

d = np.load("fig_data.npz")
BLUE, ORANGE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 6.8, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(5.6, 1.8), gridspec_kw=dict(width_ratios=[1.25, 0.9, 1.1], wspace=0.62))
for a in ax[:2]:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)

# (a) accuracy against time since the training period
a = ax[0]; x = d["days"]
for key, col, ls in [("fin_rec", BLUE, "-"), ("fin_eq", BLUE, (0, (3, 2))), ("hist_rec", ORANGE, "-"), ("hist_eq", ORANGE, (0, (3, 2)))]:
    y = 100 * d[key]
    a.plot(x, y, color=col, lw=1.5, ls=ls, zorder=3)
    a.scatter(x[3:], y[3:], s=13, color=col, zorder=4, edgecolor="white", linewidth=0.6)
    a.scatter(x[:3], y[:3], s=13, facecolor="white", edgecolor=col, linewidth=1.0, zorder=4)
a.text(9.0, 58.3, "Learned encoder", color=INK, fontsize=6.8)
a.text(1.5, 18.5, "Best hand-built baseline", color=INK, fontsize=6.8)
a.legend(handles=[Line2D([], [], color=INK2, lw=1.3, ls="-", label="recent-weighted"),
                  Line2D([], [], color=INK2, lw=1.3, ls=(0, (3, 2)), label="equal weights")],
         loc="upper right", frameon=False, fontsize=6.2, handlelength=2.0, borderaxespad=0.0, title="Reference vector", title_fontsize=6.2, alignment="left")
a.set_xlim(-1, 27); a.set_ylim(13, 82); a.set_yticks(range(20, 81, 20)); a.set_yticklabels(["%d%%" % v for v in range(20, 81, 20)])
a.set_xlabel("Days after end of training period"); a.set_ylabel("Top-1 accuracy")
a.set_title("(a) Accuracy decays with time", fontsize=7.2, loc="left", color=INK)

# (b) learning curve on unseen wallets
a = ax[1]; n, y = d["lc_n"], 100 * d["lc_eq"]
a.axhline(42.3, color=ORANGE, lw=1.5, ls=(0, (3, 2)), zorder=2)
a.text(690, 41.8, "Best hand-built baseline", fontsize=6.2, color=INK, va="top")
ya = 100 * d["lc_att"]
a.plot(n, y, color=BLUE, lw=1.5, zorder=3); a.scatter(n, y, s=16, color=BLUE, zorder=4, edgecolor="white", linewidth=0.6)
a.plot(n, ya, color=BLUE, lw=1.5, ls=(0, (3, 2)), zorder=3); a.scatter(n, ya, s=14, facecolor="white", edgecolor=BLUE, linewidth=1.0, zorder=4)
a.text(3000, y[-1] + 1.0, "%.1f%%" % y[-1], ha="center", fontsize=6.5, color=INK)
a.text(3000, ya[-1] - 1.7, "%.1f%%" % ya[-1], ha="center", va="top", fontsize=6.5, color=INK)
a.text(1000, 51.6, "Pooled", fontsize=6.5, color=INK, ha="right"); a.text(1250, 45.3, "Attention", fontsize=6.5, color=INK, ha="left")
a.set_xscale("log"); a.set_xticks(n); a.set_xticklabels(["750", "1,500", "3,000"]); a.minorticks_off()
a.set_xlim(620, 3700); a.set_ylim(38, 58); a.set_yticks([40, 45, 50, 55]); a.set_yticklabels(["40%", "45%", "50%", "55%"])
a.set_xlabel("Wallets used for training"); a.set_ylabel("Top-1, 936 unseen wallets")
a.set_title("(b) More wallets still help", fontsize=7.2, loc="left", color=INK)

# (c) map of wallet embeddings
a = ax[2]; xy, h = d["xy"], d["st_horizon"]
cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ticks = {"1 hour": np.log(3600), "1 day": np.log(86400), "1 week": np.log(7 * 86400), "1 month": np.log(30 * 86400)}
h = np.where(np.isnan(h), np.nanmedian(h), h); o = np.argsort(h)
sc = a.scatter(xy[o, 0], xy[o, 1], c=np.clip(h[o], ticks["1 hour"], ticks["1 month"]), cmap=cmap, s=2.2, linewidths=0, rasterized=True)
a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
cb = fig.colorbar(sc, ax=a, fraction=0.045, pad=0.02); cb.set_ticks(list(ticks.values())); cb.set_ticklabels(list(ticks.keys()))
cb.ax.tick_params(labelsize=6.2, length=2, width=0.6); cb.outline.set_visible(False)
cb.set_label("Median time to resolution of the\nmarkets a wallet trades", fontsize=6.2)
a.set_title("(c) Map of wallet embeddings", fontsize=7.2, loc="left", color=INK)
fig.savefig("results.pdf", bbox_inches="tight", pad_inches=0.02, dpi=400)
fig.savefig("results_preview.png", bbox_inches="tight", pad_inches=0.05, dpi=220)
