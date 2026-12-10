"""Fig. 2 (revision 6): roles of ML in a layered NIDS. Run: python3 make_fig_layers.py"""
import os; HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.argv = ["x"]
exec(open(os.path.join(HERE, "make_figures_v4.py")).read().split("# ---- Fig 1")[0])
from matplotlib.patches import FancyBboxPatch
RED = "#c8312b"
fig = plt.figure(figsize=(3.45, 2.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 10); ax.set_ylim(0, 6.6)
def b(x, y, w, h, t, s, c, fill="white", fs=6.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.08", fc=fill, ec=c, lw=1.2))
    ax.text(x + w/2, y + h - .14, t, ha="center", va="top", fontproperties=BOLD, fontsize=fs + .7, color=NAVY)
    ax.text(x + w/2, y + h - .52, s, ha="center", va="top", fontsize=fs, color=INK2, linespacing=1.3)
# layer labels
for x, lab in [(.05, "Input"), (2.05, "1  Detection"), (5.45, "2  Alert handling"), (8.2, "3  People")]:
    ax.text(x, 6.5, lab, fontsize=7.6, color=MUTED, va="top", style="italic")
b(.05, 2.3, 1.55, 2.0, "Traffic", "flows from\nthe network", MUTED)
b(2.05, 3.65, 2.95, 2.3, "Signature rules", "match attacks someone\nhas already described;\nprecise, but blind to\nnew variants", MUTED)
b(2.05, .55, 2.95, 2.75, "ML detector", "learns normal and attack\nbehaviour; can flag new\nvariants and slow, quiet\nactivity [5]", BLUE, fill="#eef4fc")
b(5.45, 1.75, 2.45, 3.2, "Alert triage", "groups related\nalerts, drops\nknown-benign\nones; may itself\nuse ML, e.g.\nDeepCASE [6]", VIOLET)
b(8.2, 2.0, 1.75, 2.7, "Analyst", "checks what\nis left;\na few\nhundred\nalerts a day\nin [1]", AQUA)
arrow(ax, 1.62, 3.6, 2.03, 4.6); arrow(ax, 1.62, 3.0, 2.03, 2.0)
arrow(ax, 5.02, 4.7, 5.43, 4.1); arrow(ax, 5.02, 1.9, 5.43, 2.6)
arrow(ax, 7.92, 3.35, 8.18, 3.35)
ax.text(.05, .2, "Rules and ML run side by side [4].", fontsize=6.9, color=INK2, va="center")
ax.annotate("an attack missed here never\nreaches the later layers", xy=(4.2, .55), xytext=(5.45, .55),
            fontsize=6.9, color=RED, va="center", arrowprops=dict(arrowstyle="-|>", color=RED, lw=.8, mutation_scale=7))
ax.text(3.525, 0.85, "this study: RF and IF", ha="center", fontproperties=BOLD, fontsize=7.2, color=BLUE)
save(fig, "fig2_layers")
