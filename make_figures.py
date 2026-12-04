# Makes Figures 2-5 for the report.
# Run steady_state.py first so that results/pi_vs_plays.csv exists, then: python3 make_figures.py

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from scipy.stats import spearmanr, pearsonr

OUT = "figures/"
os.makedirs(OUT, exist_ok=True)

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
LIGHT = "#cce3fd"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999",
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

d = pd.read_csv("results/pi_vs_plays.csv")
# shorten song names for the labels (remove "Remastered", "Live at ...")
d["short"] = d.song.str.replace(r" - Remaster.*?(?= - )| - Live at.*?(?= - )| - \d{4} (Mix|Remaster)(?= - )", "", regex=True)
d["title"] = d.short.str.rsplit(" - ", n=1).str[0]
d["ratio"] = d["pi_over_share_0.85"]
d["pi"] = d["pi_0.85"]


def add_title(ax, txt):
    ax.set_title(txt, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)


def toy_pi(sessions, alpha=0.85):
    # same steps as steady_state.py, on the small example
    n = max(max(s) for s in sessions)
    A = np.zeros((n, n))
    for s in sessions:
        for a, b in zip(s, s[1:]):
            A[a-1, b-1] += 1
    P = np.zeros((n, n))
    for i in range(n):
        if A[i].sum() == 0:
            P[i] = 1/n
        else:
            P[i] = A[i] / A[i].sum()
    G = alpha*P + (1-alpha)/n
    pi = np.ones(n) / n
    for _ in range(1000):
        pi = G.T @ pi
    plays = np.bincount([x for s in sessions for x in s], minlength=n+1)[1:]
    return plays / plays.sum(), np.round(pi, 2)


# Figure 2: toy example
sess = [[1, 2, 3, 1, 2, 4], [3, 1, 2, 3]]
share, pi = toy_pi(sess)

f = plt.figure(figsize=(10, 3.4))
gs = f.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
ax = f.add_subplot(gs[0])
ax.axis("off")
ax.set_xlim(0, 7)
ax.set_ylim(0, 3.2)
ax.set_aspect("equal")
for r, s in enumerate(sess):
    y = 2.2 - r*1.25
    ax.text(0, y, f"Session {r+1}", va="center", fontsize=9, color=INK2)
    for k, song in enumerate(s):
        x = 1.35 + k*0.92
        first = k == 0
        ax.add_patch(plt.Circle((x, y), 0.3, fc=ORANGE if first else "#f2f7fe", ec=ORANGE if first else BLUE, lw=1.4))
        ax.text(x, y, str(song), ha="center", va="center", fontsize=10, fontweight="bold", color="white" if first else INK)
        if k < len(s) - 1:
            ax.add_patch(FancyArrowPatch((x+0.32, y), (x+0.6, y), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1))
ax.text(0, 0.35, "Orange = first play of a session: it is played, but no edge leads into it.", fontsize=8, color=INK2)
f.suptitle("Figure 2. Why π can differ from play share (toy example from our progress update, α = 0.85)",
           x=0.125, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.04)

ax2 = f.add_subplot(gs[1])
songs = np.arange(4)
bw = 0.36
ax2.bar(songs - bw/2 - 0.01, share, bw, color=LIGHT, label="Play share", edgecolor="white", linewidth=1)
ax2.bar(songs + bw/2 + 0.01, pi, bw, color=BLUE, label="π (sessions kept separate)", edgecolor="white", linewidth=1)
for i, p in enumerate(pi):
    ax2.text(i + bw/2, p + 0.008, f"{p:.2f}", ha="center", fontsize=8, color=INK)
ax2.set_xticks(songs, [f"Song {i+1}" for i in songs])
ax2.set_ylim(0, 0.37)
ax2.grid(axis="x", visible=False)
ax2.annotate("starts session 2\n→ drops", xy=(2.2, 0.25), xytext=(2.2, 0.33), fontsize=8, color=INK2, ha="center")
ax2.annotate("dead end\n→ rises", xy=(3.2, 0.16), xytext=(3.2, 0.215), fontsize=8, color=INK2, ha="center")
ax2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
f.savefig(OUT + "fig2_toy_example.png")
plt.close(f)


# Figure 3: pi vs play share, colored by how often the song starts a session
f, ax = plt.subplots(figsize=(6.6, 5.2))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#257de0", "#0e3d7e"])
sc = ax.scatter(d.share*100, d.pi*100, c=d.opens*100, cmap=cmap, s=34, edgecolor="white", linewidth=0.6, zorder=3, vmin=0, vmax=35)
ax.plot([0.48, 1.5], [0.48, 1.5], "--", color=INK2, lw=1)
ax.text(1.33, 1.4, "π = play share", color=INK2, fontsize=8, rotation=38)
ax.set_xlim(0.5, 1.5)
ax.set_ylim(0.33, 1.5)
labels = {"In the Blood": (-70, -22), "I Feel Fine": (-20, 14), "Like a Rolling Stone": (10, -4), "Dominoes": (10, -4), "Day Tripper": (10, -6)}
for t, offset in labels.items():
    r = d[d.title == t].iloc[0]
    ax.annotate(t, (r.share*100, r.pi*100), xytext=offset, textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.6))
cb = f.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("% of the song's plays that start a session", fontsize=8.5, color=INK2)
cb.outline.set_visible(False)
ax.set_xlabel("Play share (%)")
ax.set_ylabel("Long-run share π (%), α = 0.85")
rho = spearmanr(d.share, d.pi)[0]
add_title(ax, "Figure 3. Random-walk share vs play share (150 songs)")
ax.text(0.52, 1.44, f"Spearman ρ = {rho:.2f}\n87 of 150 songs within ±10%", fontsize=8.5, color=INK, va="top")
f.savefig(OUT + "fig3_pi_vs_share.png")
plt.close(f)


# Figure 4: the 5 biggest risers and 5 biggest fallers
m = pd.concat([d.nlargest(5, "ratio"), d.nsmallest(5, "ratio").iloc[::-1]])
f, ax = plt.subplots(figsize=(7.2, 4.6))
ax.grid(axis="y", visible=False)
for i, (_, r) in enumerate(m.iterrows()):
    y = len(m) - 1 - i
    col = BLUE if r["rank_pi_0.85"] < r.rank_plays else ORANGE
    ax.plot([r.rank_plays, r["rank_pi_0.85"]], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(r.rank_plays, y, s=46, fc="white", ec=INK2, lw=1.2, zorder=3)
    ax.scatter(r["rank_pi_0.85"], y, s=52, c=col, ec="white", lw=1, zorder=4)
    t = r.title.split(" - ")[0]
    ax.text(-0.02, y, f"{t}  ({r.opens*100:.0f}%)", ha="right", va="center", fontsize=8.5, color=INK, transform=ax.get_yaxis_transform())
ax.set_yticks([])
ax.set_xlim(0, 152)
ax.set_ylim(-0.7, 10.2)
ax.axhline(4.5, color="#bbb", lw=0.8)
ax.text(3, 9.6, "Rise in π", color=BLUE, fontsize=9, fontweight="bold", va="center")
ax.text(3, 4.0, "Fall in π", color=ORANGE, fontsize=9, fontweight="bold", va="center")
ax.set_xlabel("Rank (1 = top)     ○ rank by plays    ● rank by π (α = 0.85)")
ax.text(-0.02, 10.0, "Song (% of plays that start a session)", ha="right", fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
add_title(ax, "Figure 4. The ten songs whose π differs most from play share")
f.savefig(OUT + "fig4_biggest_movers.png")
plt.close(f)


# Figure 5: session starts vs pi / play share
f, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.28))

# (a) scatter with a fitted line
a.scatter(d.opens*100, d.ratio, s=26, c=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
fit = np.polyfit(d.opens, np.log(d.ratio), 1)
xs = np.linspace(0, d.opens.max(), 50)
a.plot(xs*100, np.exp(np.polyval(fit, xs)), color=INK, lw=1.6)
a.axhline(1, ls="--", color=INK2, lw=1)
a.set_yscale("log")
a.set_yticks([0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3], ["0.7", "0.8", "0.9", "1.0", "1.1", "1.2", "1.3"])
a.minorticks_off()
r = pearsonr(d.opens, np.log(d.ratio))[0]
a.text(24, 1.27, f"r = {r:.2f}", fontsize=9, color=INK)
a.set_xlabel("% of the song's plays that start a session")
a.set_ylabel("π ÷ play share (log scale)")
a.set_title("(a) Each dot is one song", loc="left", fontsize=9.5, color=INK2)

# (b) average ratio for each group
bins = [-0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 1]
bin_names = ["0–5", "5–10", "10–15", "15–20", "20–25", "25+"]
d["bin"] = pd.cut(d.opens, bins, labels=bin_names)
g = d.groupby("bin", observed=True).ratio.agg(["mean", "count", "sem"])
cols = [BLUE if v >= 1 else ORANGE for v in g["mean"]]
b.bar(range(len(g)), g["mean"] - 1, bottom=1, color=cols, width=0.62, edgecolor="white")
b.errorbar(range(len(g)), g["mean"], yerr=g["sem"], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
for i, (mu, n) in enumerate(zip(g["mean"], g["count"])):
    b.text(i, mu + (0.025 if mu >= 1 else -0.04), f"{mu:.2f}", ha="center", fontsize=8, color=INK)
    b.text(i, 0.715, f"n={n}", ha="center", fontsize=7.5, color=INK2)
b.axhline(1, color=INK2, lw=1)
b.set_xticks(range(len(g)), bin_names)
b.set_ylim(0.70, 1.22)
b.grid(axis="x", visible=False)
b.set_xlabel("% of plays that start a session")
b.set_ylabel("Average π ÷ play share")
b.set_title("(b) Songs grouped by how often they open a session (±1 SE)", loc="left", fontsize=9.5, color=INK2)
f.suptitle("Figure 5. Songs that often start a session rank lower in π", x=0.125, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.02)
f.savefig(OUT + "fig5_session_starts.png")
plt.close(f)
