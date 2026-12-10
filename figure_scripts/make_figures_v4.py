"""Figures for the paper-style proposal (revision 4). Run: python3 make_figures_v4.py"""
import os; HERE = os.path.dirname(os.path.abspath(__file__))
import glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
from scipy.stats import norm

for f in glob.glob(os.path.join(HERE, "fonts/*.ttf")): fm.fontManager.addfont(f)
OUT = os.path.join(HERE, "out/")
BOLD = fm.FontProperties(family="Carlito", weight="bold")
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
NAVY = "#12308F"
INK, INK2, MUTED, GRID, LIGHT = "#0b0b0b", "#0b0b0b", "#333333", "#e4e3df", "#c9c8c2"
plt.rcParams.update({"font.family": "Carlito", "mathtext.fontset": "dejavusans", "font.size": 8.5,"font.weight":"bold","axes.labelweight":"bold",
    "axes.edgecolor": MUTED, "axes.titlecolor": NAVY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.unicode_minus": False})
def save(fig, name):
    fig.savefig(OUT + name + ".png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
def box(ax, x, y, w, h, title, body, col, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", fc="white", ec=col, lw=1.2))
    ax.text(x + w / 2, y + h - .1, title, ha="center", va="top", fontproperties=BOLD, fontsize=fs + .6, color=NAVY)
    ax.text(x + w / 2, y + h - .36, body, ha="center", va="top", fontsize=fs, color=INK2, linespacing=1.35)
def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=.9))

# ---- Fig 1: how an ML-based NIDS works (single column) ----------------------
fig = plt.figure(figsize=(3.45, 2.35))
ax = fig.add_axes([0, .58, 1, .42]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2.05)
ax.text(0, 2.05, "a  From traffic to alerts", fontweight="bold", fontsize=9, va="top")
steps = [("Traffic", "packets\nbetween\nmachines", MUTED), ("Flow", "1 row per\nconnection:\nbytes, pkts,\nduration", MUTED),
         ("Model", "RF or IF\ngives each\nflow a score", BLUE), ("Threshold", "score above\nline = alert", ORANGE),
         ("Analyst", "checks alerts;\nbudget e.g.\n100/day", AQUA)]
w, gap = 1.7, .3
for i, (t, b, c) in enumerate(steps):
    x = .02 + i * (w + gap); box(ax, x, .05, w, 1.65, t, b, c, fs=7.2)
    if i < 4: arrow(ax, x + w + .02, .9, x + w + gap - .02, .9)
rng = np.random.default_rng(3)
for k, (title, sup) in enumerate([("b  Supervised (e.g. RF)", True), ("c  Unsupervised (e.g. IF)", False)]):
    a = fig.add_axes([.02 + k * .5, .02, .46, .44]); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color(GRID)
    ben = rng.normal([0, 0], [1, .8], (70, 2)); att = rng.normal([2.6, 2.2], [.6, .6], (14, 2))
    if sup:
        a.scatter(*ben.T, s=7, color=BLUE, lw=0); a.scatter(*att.T, s=9, color=ORANGE, lw=0, marker="^")
        xx = np.linspace(-3, 5, 10); a.plot(xx, 3.0 - xx * .9, color=INK, lw=1, ls="--")
    else:
        a.scatter(*ben.T, s=7, color=BLUE, lw=0); a.scatter(*att.T, s=9, color=VIOLET, lw=0, marker="^")
        a.add_patch(Ellipse((0, 0), 5.2, 4.2, fill=False, ec=INK, lw=1, ls="--"))
        a.text(3.2, 3.4, "flagged", fontsize=7, color=INK2)
    a.set_xlim(-3.2, 5); a.set_ylim(-3, 3.6); a.set_title(title, fontsize=8.5, pad=2)
fig.text(.99, -.02, "Panels b and c are illustrative (synthetic points).", ha="right", fontsize=6.8, color=MUTED, style="italic")
save(fig, "fig1_nids")

# ---- Fig 2: base-rate fallacy (single column) --------------------------------
fpr = np.array([1e-2, 1e-3, 1e-4, 1e-5]); benign, caught = 1_000_000, 90
fa = benign * fpr; prec = caught / (caught + fa)
labs = ["1%", "0.1%", "0.01%", "0.001%"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 2.6), gridspec_kw={"hspace": .8})
x = np.arange(4)
a1.bar(x, fa, color=BLUE, width=.55); a1.set_yscale("log"); a1.set_ylim(1, 3e4)
a1.axhline(10, color=ORANGE, lw=1.2, ls="--", label="budget of 10/day, as in [1]"); a1.legend(fontsize=7.2, frameon=False, loc="upper right")
for xi, v in zip(x, fa): a1.text(xi, v * 1.3, f"{v:,.0f}", ha="center", fontsize=7.5, color=INK)
a1.set_xticks(x, labs); a1.set_ylabel("false alarms per day"); a1.set_title("a  False alarms from 1,000,000 benign flows/day")
a1.yaxis.grid(True, color=GRID); a1.set_axisbelow(True)
a2.bar(x, prec * 100, color=AQUA, width=.55); a2.set_ylim(0, 105)
for xi, v in zip(x, prec): a2.text(xi, v * 100 + 3, f"{v*100:.1f}%", ha="center", fontsize=7.5, color=INK)
a2.set_xticks(x, labs); a2.set_xlabel("false positive rate (FPR)"); a2.set_ylabel("alerts that are real (%)")
a2.set_title("b  Share of alerts that are real attacks"); a2.yaxis.grid(True, color=GRID); a2.set_axisbelow(True)
fig.text(.99, -.05, "Illustrative arithmetic: 100 attack flows/day, of which 90 are caught.", ha="right", fontsize=6.8, color=MUTED, style="italic")
save(fig, "fig2_base_rate")

# ---- Fig 3: shortcuts and duplicates from EDA (single column) ---------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 2.75), gridspec_kw={"height_ratios": [1, 2.1], "hspace": .75})
ds = ["NF-ToN-IoT-v2", "NF-UNSW-NB15-v2"]; dup = [85.4, 90.1]
a1.barh([1, 0], dup, color=[BLUE, VIOLET], height=.55); a1.set_xlim(0, 100)
for yi, v in zip([1, 0], dup): a1.text(v + 1.5, yi, f"{v:.1f}%", va="center", fontsize=7.6)
a1.set_yticks([1, 0], ds); a1.set_xlabel("rows that repeat an earlier feature vector (%)")
a1.set_title("a  Most rows are repeats"); a1.xaxis.grid(True, color=GRID); a1.set_axisbelow(True)
groups = ["source IP only", "TTL only", "TCP window only", "destination port only", "all 39 flow features"]
ton = [67.5, 73.4, 87.4, 86.4, 90.0]; uns = [99.6, 99.5, 87.4, 75.6, 99.7]
y = np.arange(len(groups))[::-1]
a2.barh(y + .18, ton, height=.34, color=BLUE, label="NF-ToN-IoT-v2")
a2.barh(y - .18, uns, height=.34, color=VIOLET, label="NF-UNSW-NB15-v2")
for yi, v1, v2 in zip(y, ton, uns):
    a2.text(v1 + 1, yi + .18, f"{v1:.1f}", va="center", fontsize=6.8); a2.text(v2 + 1, yi - .18, f"{v2:.1f}", va="center", fontsize=6.8)
a2.axvline(50, color=MUTED, lw=.8, ls=":"); a2.text(51, y[0] + .45, "chance", fontsize=6.8, color=MUTED)
a2.set_yticks(y, groups); a2.set_xlim(0, 112); a2.set_xlabel("balanced accuracy of an 8-rule tree (%)")
a2.set_title("b  A few rules on one 'shortcut' field nearly match all features")
a2.legend(fontsize=7.3, frameon=False, loc="upper center", bbox_to_anchor=(.42, -.3), ncol=2)
fig.text(.99, -.1, "Source: project EDA (full data for a; 30% held-out stratified sample for b).", ha="right", fontsize=6.8, color=MUTED, style="italic")
save(fig, "fig3_shortcuts")

# ---- Fig 4: threshold transfer (single column, stacked) ----------------------
xg = np.linspace(-4, 8, 600)
fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.25), sharex=True, gridspec_kw={"hspace": .45})
t = norm.ppf(0.99, 0, 1)
for ax, (b, a), title in [(axes[0], ((0, 1), (4, 1.1)), "a  Source network: threshold set at 1% FPR"),
                          (axes[1], ((1.1, 1.3), (2.9, 1.3)), "b  Target network: same threshold")]:
    pb, pa = norm.pdf(xg, *b), norm.pdf(xg, *a)
    ax.plot(xg, pb, color=BLUE, lw=1.5); ax.plot(xg, pa, color=ORANGE, lw=1.5)
    ax.fill_between(xg, pb, where=xg >= t, color=BLUE, alpha=.35, lw=0)
    ax.fill_between(xg, pa, where=xg < t, color=ORANGE, alpha=.35, lw=0)
    ax.axvline(t, color=INK, lw=1, ls="--")
    f, m = 1 - norm.cdf(t, *b), norm.cdf(t, *a)
    ax.text(t + .15, .65, f"FPR = {f*100:.0f}%\nmiss rate = {m*100:.0f}%", fontsize=7.6, va="top")
    ax.set_title(title); ax.set_yticks([]); ax.set_ylim(0, .66); ax.set_xlim(-4, 8)
axes[0].text(-3.7, .3, "benign", color=BLUE, fontproperties=BOLD); axes[0].text(5.6, .34, "attack", color=ORANGE, fontproperties=BOLD)
axes[1].text(-3.8, .64, "blue area = false alarms\norange area = missed attacks", fontsize=7.2, color=INK2, va="top")
axes[1].set_xlabel("model score")
fig.text(.99, -.16, "Illustrative only: synthetic score distributions.", ha="right", fontsize=6.8, color=MUTED, style="italic")
save(fig, "fig4_threshold_transfer")

# ---- Fig 5: datasets + prior decay (single column, stacked) ------------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 2.95), gridspec_kw={"height_ratios": [1, 1.9], "hspace": .75})
names = ["NF-ToN-IoT-v2", "NF-CSE-CIC-IDS2018-v2", "NF-UNSW-NB15-v2"]; att = [63.99, 11.95, 3.98]; fl = [16.94, 18.89, 2.39]
y = np.arange(3)[::-1]
a1.barh(y, att, color=[BLUE, AQUA, VIOLET], height=.55)
for yi, v, f in zip(y, att, fl): a1.text(v + 1.5, yi, f"{float(__import__('decimal').Decimal(str(v)).quantize(__import__('decimal').Decimal('0.1'), rounding='ROUND_HALF_UP')):.1f}% attacks, {f:.1f} M flows", va="center", fontsize=7.3)
a1.set_yticks(y, names); a1.set_xlim(0, 115); a1.set_xlabel("attack share of flows (%)")
a1.set_title("a  The three datasets [9]"); a1.xaxis.grid(True, color=GRID); a1.set_axisbelow(True)
mods = ["Random Forest", "Extra Trees", "LSTM", "Isolation Forest (U)", "Feed-forward NN", "One-class SVM (U)", "SGD one-class SVM (U)"]
dec = [72.56, 52.57, 54.13, 49.73, 45.84, 17.90, 17.36]
o = np.argsort(dec); y2 = np.arange(len(mods))
cols = [BLUE if "Random" in mods[i] else ORANGE if "Isolation" in mods[i] else VIOLET for i in o]
a2.barh(y2, [dec[i] for i in o], color=cols, height=.6)
for yi, i in zip(y2, o): a2.text(dec[i] + 1.2, yi, f"{dec[i]:.0f}", va="center", fontsize=7.3)
a2.set_yticks(y2, [mods[i] for i in o]); a2.set_xlim(0, 85)
a2.set_xlabel("average F1 drop off the training dataset (%)"); a2.set_title("b  Prior work: RF drops most, IF less [2]")
a2.xaxis.grid(True, color=GRID); a2.set_axisbelow(True)
fig.text(.99, -.07, "U = unsupervised. Panel b from Layeghy & Portmann (2023), not this study.", ha="right", fontsize=6.8, color=MUTED, style="italic")
save(fig, "fig5_datasets_prior")

# ---- Fig 6: method (single column) -------------------------------------------
fig = plt.figure(figsize=(3.45, 3.55))
ax = fig.add_axes([0, .5, 1, .5]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.3)
st = [("1  Clean", "drop IPs, ports, TTL; repair impossible values;\nremove known mislabels", MUTED),
      ("2  De-duplicate", "one copy of each feature vector, before splitting;\ndrop vectors with both labels", MUTED),
      ("3  Split + train", "60/20/20 per network; RF on all labelled flows,\nIF on benign flows only", BLUE),
      ("4  Set thresholds", "on SOURCE validation data, with\nFPR budget b = 1%, 0.1%; cost ratio c = 10, 100, 1000", ORANGE),
      ("5  Evaluate", "on SOURCE and TARGET test data: miss rate, FPR,\nregret; bootstrap intervals", AQUA)]
for i, (h, b, c) in enumerate(st):
    y0 = 4.25 - i * 1.05
    ax.add_patch(FancyBboxPatch((.05, y0), 2.55, .8, boxstyle="round,pad=0.01,rounding_size=0.06", fc="white", ec=c, lw=1.2))
    ax.text(1.32, y0 + .4, h, ha="center", va="center", fontproperties=BOLD, fontsize=7.9)
    ax.text(2.85, y0 + .4, b, va="center", fontsize=7.3, color=INK2, linespacing=1.3)
    if i < 4: arrow(ax, 1.32, y0 - .02, 1.32, y0 - .23)
g = fig.add_axes([.1, .05, .32, .36])
g.imshow(np.eye(3), cmap=matplotlib.colors.ListedColormap(["#fde3d6", "#d6e6f8"]), vmin=0, vmax=1)
for i in range(3):
    for j in range(3): g.text(j, i, "within" if i == j else "cross", ha="center", va="center", fontsize=6.6)
nets = ["ToN", "CIC", "UNSW"]
g.set_xticks(range(3), nets, fontsize=7); g.set_yticks(range(3), nets, fontsize=7); g.tick_params(length=0)
g.set_xlabel("test (target)", fontsize=7.2); g.set_ylabel("train (source)", fontsize=7.2)
for s in g.spines.values(): s.set_visible(False)
g.set_xticks(np.arange(-.5, 3), minor=True); g.set_yticks(np.arange(-.5, 3), minor=True)
g.grid(which="minor", color="white", lw=2); g.tick_params(which="minor", length=0)
g.set_title("3 within + 6 cross", fontsize=7.6, loc="center")
r = fig.add_axes([.47, .03, .53, .42]); r.axis("off")
rules = [("Alert Budget rule", "$t_b$ = $(1-b)$ quantile of SOURCE\nbenign validation scores"),
         ("Cost rule", "$t_c$ minimises $c\\,\\pi\\,\\mathrm{FNR}+(1-\\pi)\\,\\mathrm{FPR}$\non SOURCE validation data"),
         ("Regret", "cost on TARGET at $t_c$ minus cost\nat TARGET's own best threshold")]
for k, (h, b) in enumerate(rules):
    yk = .97 - k * .33; r.text(0, yk, h, fontproperties=BOLD, fontsize=7.6, va="top"); r.text(0, yk - .1, b, fontsize=7.2, color=INK2, va="top", linespacing=1.3)
save(fig, "fig6_method")
print("ok")
