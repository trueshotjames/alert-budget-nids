"""Fig. 3 (revision 13): cost-optimal thresholds vs. analyst capacity, and recall on paper vs. attacks investigated.
Same illustrative model as the 'IDS Metrics in Production' page (research/production-metrics/build_page.py)."""
import os; HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "make_figures_v4.py")).read().split("# ---- Fig 1")[0])
from scipy.stats import norm
NB, NA, CAP = 1_000_000, 20, 100
fpr = lambda t: norm.sf(t); rec = lambda t: norm.sf((t - 3.5) / 1.3)
TS = np.arange(0, 7.001, .01)
def cost_opt(R):
    t = min(TS, key=lambda t: NB * fpr(t) + R * NA * (1 - rec(t))); return t, NB * fpr(t), rec(t)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.9), gridspec_kw={"hspace": .62})
x = np.array([fpr(t) for t in TS]); y = np.array([rec(t) for t in TS]); m = x > 1e-6
a1.plot(x[m], y[m] * 100, color=ORANGE, lw=1.4); a1.set_xscale("log"); a1.set_xlim(1e-6, 1); a1.set_ylim(0, 105)
a1.axvline(CAP / NB, color=INK, lw=.9, ls="--")
a1.text(CAP / NB * .8, 99, "alert budget:\n100 alerts/day", ha="right", va="top", fontsize=7, color=INK2)
for R, dx, dy, ha in [(10, .75, 2, "right"), (100, 1.4, -13, "left"), (1000, 1.4, -13, "left"), (10000, 1.4, -15, "left"), (100000, .7, -3, "right")]:
    t, fp, r = cost_opt(R)
    a1.plot(fp / NB, r * 100, "o", color=INK, ms=3.6)
    a1.text(fp / NB * dx, r * 100 + dy, f"{R:,}×\n{fp:,.0f} FP/day", fontsize=6.6, color=INK2, va="bottom", ha=ha, linespacing=1.1)
a1.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]); a1.set_xticklabels(["0.0001%", "0.001%", "0.01%", "0.1%", "1%", "10%", "100%"], fontsize=7)
a1.set_xlabel("false positive rate (log scale)", fontsize=7.8); a1.set_ylabel("attacks caught (%)", fontsize=7.8)
a1.set_title("a  Cost-optimal thresholds as misses get pricier"); a1.yaxis.grid(True, color=GRID); a1.set_axisbelow(True)
al = NB * x + NA * y; k = al >= 1
eff = y * np.minimum(1, CAP / al)
a2.plot(al[k], y[k] * 100, color=MUTED, lw=1.2); a2.plot(al[k], eff[k] * 100, color=ORANGE, lw=1.4); a2.set_xscale("log")
a2.set_xlim(1, 1e6); a2.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6]); a2.set_xticklabels(["1", "10", "100", "1,000", "10,000", "100,000", "1,000,000"], fontsize=7); a2.set_ylim(0, 105); a2.axvline(CAP, color=INK, lw=.9, ls="--")
i = np.argmax(np.where(k, eff, 0)); a2.plot(al[i], eff[i] * 100, "o", color=ORANGE, ms=3.6)
a2.text(al[i] * .75, eff[i] * 100 + 3, f"best: {eff[i]*100:.0f}% of attacks\ninvestigated", ha="right", fontsize=7, color=ORANGE)
a2.text(2e4, 74, "recall on paper", fontsize=7, color=MUTED); a2.text(1.5e3, 20, "attacks actually\ninvestigated", fontsize=7, color=ORANGE)
a2.text(CAP * .8, 99, "alert budget:\n100 alerts/day", ha="right", fontsize=7, color=INK2, va="top")
a2.set_xlabel("alerts raised per day (log scale; lower threshold → more alerts)", fontsize=7.8); a2.set_ylabel("share of attacks (%)", fontsize=7.8)
a2.set_title("b  Past the budget, more alerts means fewer attacks seen"); a2.yaxis.grid(True, color=GRID); a2.set_axisbelow(True)
fig.text(.99, -.015, "Illustrative: synthetic scores, 1,000,000 benign and 20 attack flows/day; alerts checked in arrival order.", ha="right", fontsize=6.4, color=MUTED, style="italic")
save(fig, "fig3_budget_cost")
for R in (10, 100, 1000, 10000, 100000): print(R, [round(v, 4) for v in cost_opt(R)])
print("best", eff[i], al[i])
