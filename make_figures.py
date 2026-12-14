# Makes Figures 2-5 and Tables 1-3 for the report.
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
lo, hi = 0, max(d.share.max(), d.pi.max()) * 100 * 1.08
ax.plot([lo, hi], [lo, hi], "--", color=INK2, lw=1)
ax.text(hi * 0.93, hi * 0.97, "π = play share", color=INK2, fontsize=8, rotation=38, ha="right", va="top")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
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
near = ((d.ratio - 1).abs() <= 0.1).sum()
add_title(ax, f"Figure 3. Random-walk share vs play share ({len(d)} songs)")
ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}\n{near} of {len(d)} songs within ±10%", fontsize=8.5, color=INK, va="top",
        transform=ax.transAxes)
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
ax.set_xlim(0, len(d) * 1.02)
ax.set_ylim(-0.7, 10.2)
ax.axhline(4.5, color="#bbb", lw=0.8)
ax.text(0.01, 9.6, "Rise in π", color=BLUE, fontsize=9, fontweight="bold", va="center", transform=ax.get_yaxis_transform())
ax.text(0.01, 4.0, "Fall in π", color=ORANGE, fontsize=9, fontweight="bold", va="center", transform=ax.get_yaxis_transform())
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
ticks = [t for t in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.4, 1.6, 1.8, 2] if d.ratio.min() * 0.95 <= t <= d.ratio.max() * 1.05]
a.set_yticks(ticks, [f"{t:.1f}" for t in ticks])
a.minorticks_off()
r = pearsonr(d.opens, np.log(d.ratio))[0]
a.text(0.97, 0.95, f"r = {r:.2f}", fontsize=9, color=INK, ha="right", transform=a.transAxes)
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
ylo = min(0.9, (g["mean"] - g["sem"]).min() - 0.08)
yhi = max(1.1, (g["mean"] + g["sem"]).max() + 0.06)
for i, (mu, se) in enumerate(zip(g["mean"], g["sem"])):
    b.text(i, mu + se + 0.01 if mu >= 1 else mu - se - 0.01, f"{mu:.2f}", ha="center", va="bottom" if mu >= 1 else "top",
           fontsize=8, color=INK)
b.axhline(1, color=INK2, lw=1)
b.set_xticks(range(len(g)), [f"{name}\nn={n}" for name, n in zip(bin_names, g["count"])])
b.tick_params(axis="x", labelsize=8)
b.set_ylim(ylo, yhi)
b.grid(axis="x", visible=False)
b.set_xlabel("% of plays that start a session")
b.set_ylabel("Average π ÷ play share")
b.set_title("(b) Songs grouped by how often they open a session (±1 SE)", loc="left", fontsize=9.5, color=INK2)
f.suptitle("Figure 5. Songs that often start a session rank lower in π", x=0.125, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.02)
f.savefig(OUT + "fig5_session_starts.png")
plt.close(f)


# Tables 1 and 2: year-by-year stats of the cleaned data (same statistics as the table in exploration.ipynb)
from cleaning import RAW, clean_data


def dead_end_songs(df, key="song_id"):
    # songs never followed by another song in a session (every play is the last of its session)
    last_in_session = df.groupby("session").tail(1).index
    followed = set(df.drop(last_in_session)[key])
    return set(df[key].unique()) - followed


def year_stats(df, key="song_id"):
    # one row per year, plus "All" for every year in df together
    def row(x):
        plays_per_song = x[key].value_counts()
        dead = dead_end_songs(x, key)
        return {
            "Plays": len(x),
            "Sessions": x["session"].nunique(),
            "Songs (Spotify IDs)": x["spotify_track_uri"].nunique(),
            "Nodes (merged songs)": x[key].nunique(),
            "Dead ends": len(dead),
            "Dead ends (% of nodes)": 100 * len(dead) / x[key].nunique(),
            "Median plays per song": plays_per_song.median(),
            "Median song share (%)": 100 * (plays_per_song / len(x)).median(),
        }
    rows = {str(y): row(x) for y, x in df.groupby(df["ts"].dt.year)}
    if len(rows) > 1:
        rows["All"] = row(df)
    return pd.DataFrame(rows).T


def fmt_stats(t):
    out = pd.DataFrame(index=t.index)
    for c in ["Plays", "Sessions", "Songs (Spotify IDs)", "Nodes (merged songs)", "Dead ends"]:
        out[c] = t[c].map(lambda v: f"{v:,.0f}")
    out["Dead ends (% of nodes)"] = t["Dead ends (% of nodes)"].map(lambda v: f"{v:.1f}%")
    out["Median plays per song"] = t["Median plays per song"].map(lambda v: f"{v:g}")
    out["Median song share (%)"] = t["Median song share (%)"].map(lambda v: f"{v:.4f}%")
    return out


def draw_table(t, title, path):
    # one column per year (and "All"), one row per statistic, like the table in exploration.ipynb
    shown = fmt_stats(t).T
    headers = [""] + list(shown.columns)
    cells = [[stat] + list(r) for stat, r in shown.iterrows()]
    label_in, col_in = 2.4, 0.9                            # column widths in inches
    width = label_in + col_in * (len(headers) - 1)
    first, other = label_in / width, col_in / width
    f, ax = plt.subplots(figsize=(width, 0.3 * (len(cells) + 2)))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=headers, loc="upper center", cellLoc="right", colLoc="right")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.5)
    for (i, j), c in tb.get_celld().items():
        c.set_width(first if j == 0 else other)
        c.set_edgecolor("white")
        c.set_text_props(color=INK)
        if j == 0:
            c.set_text_props(ha="left")
            c._loc = "left"
        if i == 0:
            c.set_text_props(fontweight="bold")
            c.set_facecolor("white")
            c.visible_edges = "B"
            c.set_edgecolor(INK2)
        elif headers[j] == "All":
            c.set_facecolor(LIGHT)
            c.set_text_props(fontweight="bold")
        else:
            c.set_facecolor("#f7f7f7" if i % 2 == 0 else "white")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    f.savefig(path)
    plt.close(f)


os.makedirs("results", exist_ok=True)
raw = pd.read_csv(RAW, encoding="utf-8-sig")
for name, years, title in [
    ("table1_all_years", None, "Table 1. Cleaned data by year, all years"),
    ("table2_2017_2018", (2017, 2018), "Table 2. Cleaned data by year, 2017–2018"),
]:
    t = year_stats(clean_data(raw, years))
    t.T.to_csv(f"results/{name}.csv")
    draw_table(t, title, OUT + name + ".png")
    print(title)
    print(fmt_stats(t).T.to_string(), "\n")


# Table 3: the 25 most-played songs, their rank by plays vs by pi (alpha = 0.85)
top = d.copy()
top["rank_p"] = top.share.rank(ascending=False, method="min").astype(int)   # ties share the best rank
top = top[top.rank_p <= 25].sort_values(["rank_p", "rank_pi_0.85"])
top["rank_pi"] = top["rank_pi_0.85"].astype(int)
top["rank_pi95"] = top["rank_pi_0.95"].astype(int)
top["ratio95"] = top["pi_over_share_0.95"]
top["move"] = top.rank_p - top.rank_pi                                       # > 0: higher in pi
top["artist"] = top.short.str.rsplit(" - ", n=1).str[1]
top["name"] = top.title.str.split(" - ").str[0]
top[["rank_p", "name", "artist", "plays", "share", "pi", "ratio", "rank_pi", "move",
     "pi_0.95", "ratio95", "rank_pi95", "opens", "ends"]].to_csv("results/table3_top25.csv", index=False)

arrow = lambda m: "–" if m == 0 else (f"▲ {m:g}" if m > 0 else f"▼ {-m:g}")
# (header, width in inches, text for one row)
cols = [("Rank\n(plays)", 0.55, lambda r: str(r.rank_p)),
        ("Song", 2.85, lambda r: r["name"]),
        ("Artist", 2.95, lambda r: r.artist),
        ("Plays", 0.5, lambda r: str(r.plays)),
        ("Play\nshare", 0.65, lambda r: f"{r.share*100:.2f}%"),
        ("π", 0.75, lambda r: f"{r.pi*100:.2f}%"),
        ("π ÷\nshare", 0.75, lambda r: f"{r.ratio:.2f}"),
        ("Rank\n(π)", 0.7, lambda r: str(r.rank_pi)),
        ("Change", 0.75, lambda r: arrow(r.move)),
        ("π ", 0.75, lambda r: f"{r['pi_0.95']*100:.2f}%"),
        ("π ÷\nshare ", 0.75, lambda r: f"{r.ratio95:.2f}"),
        ("Rank\n(π) ", 0.7, lambda r: str(r.rank_pi95)),
        ("Starts a\nsession", 0.75, lambda r: f"{r.opens*100:.0f}%"),
        ("Ends a\nsession", 0.75, lambda r: f"{r.ends*100:.0f}%")]
headers = [c[0] for c in cols]
widths = [c[1] for c in cols]
cells = [[c[2](r) for c in cols] for _, r in top.iterrows()]
W = sum(widths)
ratio_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("r", [ORANGE, "white", BLUE])
ratio_norm = matplotlib.colors.TwoSlopeNorm(vmin=0.75, vcenter=1, vmax=1.25)
opens_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["white", "#7a7a7a"])

f, ax = plt.subplots(figsize=(W, 0.24 * (len(cells) + 3)))
ax.axis("off")
tb = ax.table(cellText=cells, colLabels=headers, loc="upper center", cellLoc="right", colLoc="right")
tb.auto_set_font_size(False)
tb.set_fontsize(8)
tb.scale(1, 1.25)
for (i, j), c in tb.get_celld().items():
    c.set_width(widths[j] / W)
    c.set_edgecolor("white")
    c.set_text_props(color=INK)
    if j in (1, 2):
        c.set_text_props(ha="left")
        c._loc = "left"
    if i == 0:
        c.set_height(c.get_height() * 1.9)
        c.set_text_props(fontweight="bold")
        c.visible_edges = "B"
        c.set_edgecolor(INK2)
        continue
    r = top.iloc[i - 1]
    c.set_facecolor("#f7f7f7" if i % 2 == 0 else "white")
    h = headers[j]
    if "÷" in h:     # blue = higher in pi than in plays, orange = lower
        v = r.ratio if j == 6 else r.ratio95
        c.set_facecolor(ratio_cmap(ratio_norm(v)))
        if abs(v - 1) > 0.1:
            c.set_text_props(fontweight="bold")
    if h.startswith("Change") and r.move != 0:
        c.set_text_props(color=BLUE if r.move > 0 else ORANGE, fontweight="bold" if abs(r.move) >= 10 else "normal")
    if h.startswith(("Starts", "Ends")):   # darker = happens more often
        v = r.opens if h.startswith("Starts") else r.ends
        c.set_facecolor(opens_cmap(min(v / 0.35, 1) * 0.6))
        if v >= 0.2:
            c.set_text_props(color="white", fontweight="bold")
ax.set_title("Table 3. The 25 most-played songs: rank by plays vs rank by π",
             loc="left", fontsize=11, fontweight="bold", color=INK, pad=26)
f.canvas.draw()
# a layer above the pi columns naming the alpha they use (headers ending in a space are the alpha = 0.95 ones)
cell_box = lambda j: tb[0, j].get_window_extent(f.canvas.get_renderer()).transformed(f.transFigure.inverted())
for first_col, last_col, label in [(5, 8, "α = 0.85"), (9, 11, "α = 0.95")]:
    x0, x1, top_y = cell_box(first_col).x0, cell_box(last_col).x1, cell_box(first_col).y1
    f.add_artist(plt.Line2D([x0 + 0.004, x1 - 0.004], [top_y + 0.004] * 2, color=INK2, lw=0.8, transform=f.transFigure))
    f.text((x0 + x1) / 2, top_y + 0.009, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
bb = tb.get_window_extent(f.canvas.get_renderer()).transformed(f.transFigure.inverted())
from matplotlib.patches import Patch
key = [Patch(fc=BLUE, label="Blue: π above play share (▲ = rises in rank by π)"),
       Patch(fc=ORANGE, label="Orange: π below play share (▼ = falls in rank by π)"),
       Patch(fc="#9a9a9a", label="Gray: often starts / ends a session (darker = more often)")]
f.legend(handles=key, loc="upper left", bbox_to_anchor=(bb.x0, bb.y0 - 0.005), ncol=3, frameon=False,
         fontsize=7.5, handlelength=1.2, handleheight=1.0, columnspacing=1.8, borderaxespad=0)
f.text(bb.x0, bb.y0 - 0.045,
       f"Change: places moved from rank by plays to rank by π at α = 0.85 (out of {len(d)}).   "
       "Starts / ends a session: % of the song's plays that are the first / last song of a session.",
       fontsize=7, color=INK2, va="top")
f.savefig(OUT + "table3_top25.png")
plt.close(f)

up, down = top[top.ratio >= 1], top[top.ratio < 1]
print(f"Table 3: {len(top)} songs; pi >= share: {len(up)} songs, mean opens {up.opens.mean():.1%}; "
      f"pi < share: {len(down)} songs, mean opens {down.opens.mean():.1%}")
print("biggest falls:", top.nsmallest(4, "move")[["name", "move", "opens"]].values.tolist())
print("biggest rises:", top.nlargest(4, "move")[["name", "move", "opens"]].values.tolist())
print("spearman(opens, log ratio) top25:", spearmanr(top.opens, np.log(top.ratio))[0])
print("spearman(ends, log ratio) top25:", spearmanr(top.ends, np.log(top.ratio))[0])
