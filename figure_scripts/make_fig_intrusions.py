"""Schematic: what six intrusion types look like in flow records (paper v2, Fig. 5)."""
import os; HERE = os.path.dirname(os.path.abspath(__file__))
import glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
for f in glob.glob(os.path.join(HERE, "fonts/*.ttf")): fm.fontManager.addfont(f)
BOLD = fm.FontProperties(family="Carlito", weight="bold")
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
NAVY = "#12308F"
INK, INK2, MUTED = "#0b0b0b", "#0b0b0b", "#333333"
plt.rcParams.update({"font.family": "Carlito", "font.size": 8,"font.weight":"bold"})
VIS = {"high": AQUA, "medium": "#d9a520", "low": ORANGE}

def node(ax, x, y, c=MUTED, r=.05, fill=True):
    ax.scatter([x], [y], s=(r*330)**2*0.5, c=c, zorder=3, linewidths=0)
def arr(ax, a, b, lw=.8, c=INK2, rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, color=c, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3, zorder=2))

fig, axs = plt.subplots(2, 3, figsize=(7.1, 3.35))
panels = [
 ("Port scan", "high", "One source, many targets or ports; tiny one-packet flows, mostly no reply."),
 ("Flood (DoS / DDoS)", "high", "Huge packet and byte counts in one direction, often from many sources."),
 ("Password guessing", "medium", "Hundreds of near-identical short flows to one login port."),
 ("Injection / XSS", "low", "One ordinary-looking web flow; the harmful part is inside the message."),
 ("Backdoor beacon", "medium", "Small flows to one outside host at regular intervals."),
 ("Man-in-the-middle", "low", "Traffic still flows, only through another machine; counts look normal."),
]
for ax, (title, vis, cap) in zip(axs.ravel(), panels):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0, 1.0, title, fontproperties=BOLD, fontsize=8.6, va="top", color=NAVY)
    ax.scatter([0.975], [.985], s=22, c=VIS[vis], linewidths=0, clip_on=False)
    ax.text(0.945, .985, f"seen in flows: {vis}", ha="right", va="center", fontsize=7.2, color=INK2)
    ax.text(0, -.02, cap, fontsize=7.3, color=INK2, va="bottom")
    # captions are manually wrapped
import textwrap
for ax, (_, _, cap) in zip(axs.ravel(), panels):
    for t in list(ax.texts):
        if t.get_text() == cap: t.set_text("\n".join(textwrap.wrap(cap, 46)))

a = axs[0, 0]; node(a, .12, .55, ORANGE, .06)
for i, y in enumerate(np.linspace(.3, .85, 7)):
    node(a, .8, y, BLUE, .035); arr(a, (.18, .55), (.76, y), lw=.5)
a.text(.12, .42, "attacker", ha="center", fontsize=7, color=INK2); a.text(.8, .2, "many targets", ha="center", fontsize=7, color=INK2)
a = axs[0, 1]; node(a, .85, .55, BLUE, .07)
for y in np.linspace(.3, .85, 6):
    node(a, .12, y, ORANGE, .035); arr(a, (.17, y), (.77, .55), lw=1.8, c=ORANGE)
a.text(.12, .2, "many bots", ha="center", fontsize=7, color=INK2); a.text(.85, .38, "victim", ha="center", fontsize=7, color=INK2)
a = axs[0, 2]; node(a, .12, .55, ORANGE, .06); node(a, .85, .55, BLUE, .07)
for y in np.linspace(.47, .63, 8): arr(a, (.18, .55), (.78, y), lw=.5, c=INK2)
a.text(.85, .40, "login port 22", ha="center", fontsize=7, color=INK2); a.text(.12, .42, "attacker", ha="center", fontsize=7, color=INK2)
a = axs[1, 0]; node(a, .12, .55, ORANGE, .06); node(a, .85, .55, BLUE, .07)
arr(a, (.18, .55), (.79, .55), lw=1.2)
a.add_patch(Rectangle((.4, .58), .2, .14, fc="#fde3d8", ec=ORANGE, lw=.8)); a.text(.5, .65, "payload", ha="center", va="center", fontsize=6.8, color=ORANGE)
a.text(.5, .43, "a flow record keeps counts,\nnot the message", ha="center", va="top", fontsize=7, color=INK2)
a = axs[1, 1]; node(a, .12, .68, ORANGE, .06); node(a, .85, .68, BLUE, .07)
for x in np.linspace(.22, .78, 6):
    a.plot([x, x], [.30, .42], color=INK2, lw=1.4)
a.plot([.2, .8], [.30, .30], color=MUTED, lw=.6); a.text(.5, .22, "time →  (e.g. every 60 s)", ha="center", fontsize=7, color=INK2)
arr(a, (.18, .68), (.79, .68), lw=.5); a.text(.5, .78, "infected host → outside server", ha="center", fontsize=7, color=INK2)
a = axs[1, 2]; node(a, .1, .6, BLUE, .06); node(a, .5, .6, ORANGE, .06); node(a, .9, .6, BLUE, .06)
arr(a, (.15, .6), (.45, .6), lw=1.0); arr(a, (.55, .6), (.85, .6), lw=1.0)
a.text(.1, .46, "client", ha="center", fontsize=7, color=INK2); a.text(.5, .46, "attacker", ha="center", fontsize=7, color=INK2); a.text(.9, .46, "server", ha="center", fontsize=7, color=INK2)
a.text(.5, .75, "reads or changes the traffic", ha="center", fontsize=7, color=INK2)
fig.subplots_adjust(hspace=.22, wspace=.08, left=.01, right=.99, top=.99, bottom=.01)
fig.savefig(os.path.join(HERE, "out/fig_intrusion_flows.png"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
