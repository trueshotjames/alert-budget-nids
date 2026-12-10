# %% [markdown]
# ---
# # PART 2: Why did the main results come out this way?
# Part 1 says *what* happened: a threshold set on one network does not carry over. Part 2 asks *why*. Each section isolates **one candidate explanation**, runs a test that could have refuted it, and says what it shows and what it does **not** show. Tags: `[measured]` = read off a result below; `[inference]` = a plausible reading that this notebook did not prove.
#
# | Section | Question |
# |---|---|
# | 2.1 | How much of the cross-network picture is test-set noise, and how much is training-run (seed) noise? |
# | 2.2 | Which kind of flow raises the false alarms when the budget is overspent? |
# | 2.3 | Is that just the *traffic mix* (e.g. more TCP)? Does re-weighting the source's validation data to the target's mix fix the threshold? |
# | 2.4 | How do the normal-traffic scores shift between networks? Why is ToN->UNSW silent? |
# | 2.5 | Why does a Random Forest trained on UNSW rank CSE and ToN *backwards* (AUC below 0.5)? |
# | 2.6 | Is the failure about the *source network* or about the *size of its training set*? |
# | 2.7 | Do the three networks contain the same kinds of attacks, and which kinds are missed? |
#
# ## 2.0 A shared, reproducible sample of flows
# **Simple.** Some of the tests below need the flow *features* (protocol, packet sizes, ...) and some need to *retrain* models. The full data are too large to retrain on dozens of times, so every test in Parts 2-4 uses the same fixed random sample of each network's seed-221 split: up to 150,000 training flows, 60,000 validation flows, 100,000 test flows (UNSW is smaller, so it contributes almost everything it has). The sample keeps the share of attacks (stratified). It is drawn once with a fixed seed and stored, so a re-run gives exactly the same flows.
#
# **Technical.** `default_rng([221, network_code])`, label-stratified draw without replacement inside the stored train/val/test indices. Sampled rates differ from full-split rates by sampling error only (for example a budget of 1% on 56,000 benign validation flows is set by 560 flows, relative error about 4%). Retrained models in Parts 2-4 are *diagnostic* models (fewer trees, smaller training sets): they probe mechanisms, they are not replacements for the headline numbers of Part 1. Source-train median duration (used to fill missing durations) is computed on the sample.

# %%
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
FEAT_SEED = 221
NETCODE = {"CSE": 1, "ToN": 2, "UNSW": 3}
N_TR, N_VA, N_TE = 150_000, 60_000, 100_000
SUB_FILE = CACHE / "sample_seed221.parquet"
def strat_sample(idx, y_all, n, rng):
    """n indices out of idx keeping the label proportions; sorted."""
    if n >= len(idx): return np.sort(idx)
    out = []
    for lab in (0, 1):
        ii = idx[y_all[idx] == lab]; k = int(round(n * len(ii) / len(idx))); out.append(rng.choice(ii, size=min(k, len(ii)), replace=False))
    return np.sort(np.concatenate(out))
def build_sub():
    parts = []
    for k in SRCS:
        d = prep.load(DSN[k]); y = d.Label.values; tr, va, te = prep.split(DSN[k], FEAT_SEED)
        rng = np.random.default_rng([FEAT_SEED, NETCODE[k]])
        for part, idx, n in (("train", tr, N_TR), ("val", va, N_VA), ("test", te, N_TE)):
            ii = strat_sample(idx, y, n, rng); x = d.iloc[ii].copy(); x["net"] = k; x["part"] = part; x["row_idx"] = ii; parts.append(x)
        del d
    return pd.concat(parts, ignore_index=True)
if SUB_FILE.exists(): SUB = pd.read_parquet(SUB_FILE)
else:
    t0 = time.time(); SUB = build_sub(); SUB.to_parquet(SUB_FILE); print(f"sample built in {time.time()-t0:.0f}s")
FEATS = [c for c in SUB.columns if c not in ("Label", "Attack", "net", "part", "row_idx")]
SUBP = {(k, p): g.reset_index(drop=True) for (k, p), g in SUB.groupby(["net", "part"])}
MED = {k: float(SUBP[(k, "train")].FLOW_DURATION_MILLISECONDS.median()) for k in SRCS}
_X = {}
def XS(src, net, part):
    """Pre-processed feature matrix of the sample (net, part), with the median of the SOURCE training sample."""
    if (src, net, part) not in _X: _X[(src, net, part)] = prep.prep(SUBP[(net, part)][FEATS], MED[src])
    return _X[(src, net, part)]
def Y(net, part): return SUBP[(net, part)].Label.values.astype(np.int8)
def stored_scores(A, net, part, col, seed=221):
    """Scores of the Part-1 model (source A) on the sampled flows (same flows, looked up by row index)."""
    d = SC[(A, seed)]; rows = d[f"{part}_{net}_row"]; pos = np.searchsorted(rows, SUBP[(net, part)].row_idx.values)
    assert (rows[pos] == SUBP[(net, part)].row_idx.values).all(); return d[f"{part}_{net}_{col}"][pos]
display(SUB.groupby(["net", "part"]).agg(flows=("Label", "size"), attack_share=("Label", "mean")).unstack("part").round(3))
print("source-train median duration (sample):", MED)

# helper shared by Parts 2-4: the Part-1 alert-budget evaluation applied to any score vector
def transfer_rows(model, src, s_val, s_te, b=.01, extra=None):
    """s_val: scores on the source validation sample; s_te: {network: scores on that network's test sample}.
    One row per target: AUC, miss rate at the source budget threshold, budget use, oracle miss rate, ranking loss, threshold drift."""
    yv = Y(src, "val"); t = budget_threshold(s_val[yv == 0], b); rows = []
    for B, sB in s_te.items():
        yB = Y(B, "test"); miss, fpr = fnr_fpr(sB, yB, t); ts = budget_threshold(sB[yB == 0], b); miss_o, _ = fnr_fpr(sB, yB, ts)
        rows.append(dict(model=model, source=src, target=B, budget=b, auc=roc_auc_score(yB, sB), miss=miss, fpr_over_budget=fpr / b, miss_oracle=miss_o, t_b=t, **(extra or {})))
    df = pd.DataFrame(rows); home = df[df.target == src].miss.iloc[0]
    df["miss_home"] = home; df["ranking_loss"] = df.miss_oracle - home; df["threshold_drift"] = df.miss - df.miss_oracle
    return df

# %% [markdown]
# ## 2.1 How much is noise? Seeds versus bootstrap
# **Simple.** The confidence intervals in Part 1 come from re-drawing the *test flows*. They say nothing about how much the result would change if the model were trained again on a different random 60% of the data. Here we compare the two sources of wobble for every cross-network cell.
#
# **Technical.** Bootstrap width = `ci_hi - ci_lo` of the stored seed-averaged percentile interval. Seed width = 95% *t*-interval of the 5 per-seed values, `2 * t(0.975, 4) * sd / sqrt(5)`. A ratio above 1 means retraining moves the result more than test sampling does. Only b = 1%, cross cells, measures `miss_rate` and `fpr_over_budget`.

# %%
tcrit = stats.t.ppf(.975, 4)
cross = AB[(AB.budget == .01) & (AB.source != AB.target)]
sd = cross.groupby(["source", "target", "model"])[["miss_rate", "fpr_over_budget"]].std()
w_seed = (2 * tcrit * sd / np.sqrt(5)).stack().rename("seed_width")
bw = saved_ab[(saved_ab.budget == .01) & (saved_ab.source != saved_ab.target) & saved_ab.measure.isin(["miss_rate", "fpr_over_budget"])].copy()
bw["boot_width"] = bw.ci_hi - bw.ci_lo
W = bw.set_index(["source", "target", "model", "measure"]).boot_width.to_frame().join(w_seed.rename_axis(["source", "target", "model", "measure"]))
W["ratio"] = W.seed_width / W.boot_width
print("Seed-to-bootstrap width ratio (cross cells, b = 1%%):  median %.1f,  25th-75th percentile %.1f-%.1f,  max %.0f" % (W.ratio.median(), *W.ratio.quantile([.25, .75]), W.ratio.max()))
display(W.round(3).sort_values("ratio", ascending=False).head(8))
W.reset_index().to_csv(RES / "p2_seed_vs_bootstrap.csv", index=False)
fig, ax = plt.subplots(figsize=(4.8, 4))
for meas, mk in (("miss_rate", "o"), ("fpr_over_budget", "s")):
    z = W.xs(meas, level="measure"); ax.scatter(z.boot_width, z.seed_width, marker=mk, color=C_RF if meas == "miss_rate" else C_IF, label=meas.replace("_", " "), alpha=.85)
lim = [W[["boot_width", "seed_width"]].min().min() * .6, W[["boot_width", "seed_width"]].max().max() * 1.6]
ax.plot(lim, lim, "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("bootstrap CI width (test-flow noise)"); ax.set_ylabel("seed 95% interval width (retraining noise)"); ax.set_title("Retraining noise >> test-sampling noise"); ax.legend()
plt.tight_layout(); savefig("p2_seed_vs_bootstrap")

# %% [markdown]
# **What this means.** `[measured]` Across the 24 cross-cell measurements (6 directions x 2 models x miss rate and false-alarm ratio), the seed-to-bootstrap width ratio has a median of 28 (middle half 13 to 50, largest 116). Retraining with a new seed therefore moves a result roughly 28 times more than resampling the test flows does. `[inference]` The bootstrap intervals in the paper are best read as lower bounds on the real uncertainty: an interval that excludes zero shows that test-set noise is not the explanation, not that the effect is stable across training runs. The sections below lean on effects that are large compared with the seed range, and the Part 4.7 table counts how many of the five seeds agree.
#
# ## 2.2 Which flows raise the false alarms?
# **Simple.** When a detector tuned on network A spends many times its false-alarm budget on network B, *which* of B's normal flows set it off? If the culprits are mostly one kind of traffic (say TCP connections), the problem is a **mix** problem: A simply did not see much normal traffic of that kind.
#
# **Technical.** For each direction we take the stored seed-221 scores of the Part-1 models, the 1% budget threshold `t_b` of the source, and the *normal* flows of the target test sample. We split them by transport protocol (TCP = 6, UDP = 17, other) and report (i) the alarm rate inside each protocol and (ii) each protocol's share of all false alarms.

# %%
PCLS = lambda p: np.where(p == 6, "TCP", np.where(p == 17, "UDP", "other"))
mixrows = []
for k in SRCS:
    z = SUBP[(k, "test")]; z = z[z.Label == 0]; pc = pd.Series(PCLS(z.PROTOCOL.values)).value_counts(normalize=True)
    mixrows.append(dict(network=k, **{p: float(pc.get(p, 0)) for p in ("TCP", "UDP", "other")}))
MIX = pd.DataFrame(mixrows).set_index("network"); print("Share of NORMAL flows by transport protocol (test sample):"); display(MIX.round(3))
rows = []
for A, B in PAIRS:
    for m, col in (("rf", "score_rf"), ("if", "score_if")):
        t = budget_threshold(sc(A, 221, "val", A, col)[yy(A, 221, "val", A) == 0], .01)
        s = stored_scores(A, B, "test", col); z = SUBP[(B, "test")]; ben = (z.Label == 0).values; alarm = s > t
        pcl = PCLS(z.PROTOCOL.values)
        for p in ("TCP", "UDP", "other"):
            mk = ben & (pcl == p)
            rows.append(dict(source=A, target=B, model=m, proto=p, normal_flows=int(mk.sum()), alarm_rate=float(alarm[mk].mean()) if mk.sum() else np.nan,
                             share_of_false_alarms=float((alarm & mk).sum() / max((alarm & ben).sum(), 1)), total_fpr_over_budget=float(alarm[ben].mean() / .01)))
PROT = pd.DataFrame(rows); PROT.to_csv(RES / "p2_false_alarms_by_protocol.csv", index=False)
display(PROT[PROT.model == "rf"].pivot_table(index=["source", "target"], columns="proto", values=["alarm_rate", "share_of_false_alarms"]).loc[PAIRS].round(3))
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), gridspec_kw={"width_ratios": [1, 1.5, 1.5]})
MIX.plot.bar(stacked=True, ax=axes[0], color=[C_RF, C_IF, C_GREY], rot=0, width=.7); axes[0].set_title("Normal traffic by protocol"); axes[0].set_ylabel("share of normal flows")
for ax, m in zip(axes[1:], ("rf", "if")):
    z = PROT[(PROT.model == m) & PROT.proto.isin(["TCP", "UDP"])].pivot_table(index=["source", "target"], columns="proto", values="alarm_rate").loc[PAIRS]
    x = np.arange(6); ax.bar(x - .2, z.TCP, .4, color=C_RF, label="TCP flows"); ax.bar(x + .2, z.UDP, .4, color=C_IF, label="UDP flows")
    ax.axhline(.01, color="k", ls="--", lw=1); ax.set_xticks(x, [f"{a}->{b}" for a, b in PAIRS], rotation=20); ax.set_ylabel("alarm rate on normal flows"); ax.set_title(f"{m.upper()}: alarm rate by protocol (dashed = 1% budget)")
axes[1].legend(); plt.tight_layout(); savefig("p2_false_alarms_by_protocol")

# %% [markdown]
# **Reading.** `[measured]` The false alarms are not spread evenly. Where a model overspends heavily, almost all of the damage sits in **TCP** flows. RF CSE->UNSW: 84% of UNSW's normal TCP flows alarm against 0.3% of its UDP flows, and TCP supplies 98% of the false alarms. RF CSE->ToN: 80% of TCP flows alarm, and UDP also alarms at 12%, so TCP supplies 66% of the false alarms. The IF shows the same pattern in four of six directions (CSE->ToN, CSE->UNSW, ToN->CSE, ToN->UNSW: TCP supplies 80% to 100% of its false alarms; the table prints RF only, the IF values are in `p2_false_alarms_by_protocol.csv`). The exceptions are RF ToN->CSE and RF UNSW->CSE, whose small overspends (1.8x and 1.3x) come from UDP, and the two UNSW-sourced IF cells. CSE's own normal traffic is 86% UDP and 14% TCP (ToN: 27% TCP, UNSW: 34% TCP), so a CSE-trained model has seen little normal TCP. `[inference]` The model may have learned that TCP-looking traffic is attack-like; the next section tests whether the traffic mix alone explains the failure.
#
# ## 2.3 Is it only the traffic mix? Re-weighting the source's validation data
# **Simple.** If the problem were only that the target has more TCP than the source, we could fix the threshold *without any target labels*: re-weight the source's normal validation flows so that they look like the target's traffic mix (count a TCP flow more, a UDP flow less), then set the 1% threshold on the re-weighted data. If that restores the budget, the failure is a mix (covariate) problem that is cheap to repair. If not, the source model's scores are *different within the same traffic type*.
#
# **Technical.** Importance weights `w(k) = P_target(k) / P_source(k)` on the *normal* flows of the source validation sample, with cells `k` = protocol class (TCP/UDP/other) or protocol x application-protocol (`L7_PROTO` integer part, top 8, else other). The weighted threshold is the smallest observed score with weighted mass above it at most `b`. Only the **features of normal flows** of the target are used (no labels of attacks, no target scores). Budget use is measured on the target's normal flows (sample) and compared with the unweighted threshold on the same sample. "Uncovered" = share of the target's normal flows that fall into cells the source never saw.

# %%
def weighted_budget_threshold(s, w, b):
    """smallest observed score t with (weighted share of s > t) <= b; ties stay inside the budget."""
    u, inv = np.unique(s, return_inverse=True); wu = np.bincount(inv, weights=w); tot = wu.sum()
    above = tot - np.cumsum(wu); j = int(np.argmax(above <= b * tot + 1e-12)); return float(u[j])
L7TOP = SUB[SUB.Label == 0].groupby(SUB.L7_PROTO.floordiv(1)).size().sort_values(ascending=False).head(8).index.tolist()
def cell_keys(z, kind):
    p = PCLS(z.PROTOCOL.values)
    if kind == "protocol": return p
    l7 = np.floor(z.L7_PROTO.values); return np.array([f"{a}/{int(l) if l in L7TOP else -1}" for a, l in zip(p, l7)])
def rw_row(A, B, m, col, kind, b=.01):
    zs, zt = SUBP[(A, "val")], SUBP[(B, "test")]; ms, mt = (zs.Label == 0).values, (zt.Label == 0).values
    ks, kt = cell_keys(zs[ms], kind), cell_keys(zt[mt], kind)
    ps = pd.Series(ks).value_counts(normalize=True); pt = pd.Series(kt).value_counts(normalize=True)
    w_cell = (pt / ps).dropna(); uncovered = float(pt[~pt.index.isin(ps.index)].sum())
    w = pd.Series(ks).map(w_cell).fillna(0).values
    sv = stored_scores(A, A, "val", col)[ms]; st = stored_scores(A, B, "test", col)[mt]
    t0_ = budget_threshold(sv, b); tw = weighted_budget_threshold(sv, w, b)
    return dict(source=A, target=B, model=m, weights=kind, budget_use_unweighted=float((st > t0_).mean() / b), budget_use_reweighted=float((st > tw).mean() / b),
                share_target_normal_uncovered=uncovered)
RW = pd.DataFrame([rw_row(A, B, m, col, kind) for A, B in PAIRS for m, col in (("rf", "score_rf"), ("if", "score_if")) for kind in ("protocol", "protocol x L7")])
RW.to_csv(RES / "p2_reweighting_budget_fix.csv", index=False)
display(RW.pivot_table(index=["source", "target", "model"], columns="weights", values=["budget_use_unweighted", "budget_use_reweighted"]).loc[[(a, b, m) for a, b in PAIRS for m in ("rf", "if")]].round(2))
fig, ax = plt.subplots(figsize=(10, 3.6)); lab_ = [f"{a}->{b}\n{m.upper()}" for a, b in PAIRS for m in ("rf", "if")]
z0 = RW[RW.weights == "protocol"].set_index(["source", "target", "model"]).loc[[(a, b, m) for a, b in PAIRS for m in ("rf", "if")]]
z1 = RW[RW.weights == "protocol x L7"].set_index(["source", "target", "model"]).loc[z0.index]
x = np.arange(len(z0)); w_ = .27
ax.bar(x - w_, np.maximum(z0.budget_use_unweighted, .02), w_, color=C_GREY, label="plain 1% threshold"); ax.bar(x, np.maximum(z0.budget_use_reweighted, .02), w_, color=C_RF, label="re-weighted to target protocol mix")
ax.bar(x + w_, np.maximum(z1.budget_use_reweighted, .02), w_, color=C_GREEN, label="re-weighted to protocol x L7 mix")
ax.axhline(1, color="k", ls="--", lw=1); ax.set_yscale("log"); ax.set_xticks(x, lab_, fontsize=8); ax.set_ylabel("budget use (1x = kept)"); ax.set_title("Does matching the traffic mix restore the budget?"); ax.legend(ncol=3, fontsize=8)
plt.tight_layout(); savefig("p2_reweighting")

# %% [markdown]
# **Reading.** `[measured]` Re-weighting the source's normal validation flows to the target's protocol mix does **not** repair the budget. For RF it lowers the overspend in only two cells, and only slightly (CSE->ToN 32x to 23x, CSE->UNSW 29x to 29x); it makes three cells *worse* (UNSW->CSE 1.3x to 13.7x, UNSW->ToN 8.1x to 14.5x, ToN->CSE 1.6x to 1.8x). For the IF it helps more often (CSE->ToN 7.5x to 3.2x, CSE->UNSW 23x to 16x, ToN->UNSW 21x to 20x) but no cell returns to 1x. The finer protocol x application-protocol weighting changes budget use by less than 1.5 points in 9 of 12 cells; the exceptions are RF UNSW->CSE (13.7x falls back to 1.3x, the unweighted value) and RF UNSW->ToN (14.5x to 7.9x, about the unweighted 8.1x), so it never beats doing nothing by much. Also, the target's normal flows that fall in cells the source never saw are tiny (at most 2.8%, in CSE->UNSW), so missing coverage of the cells is **not** the reason. `[inference]` The source model scores the *same kind of traffic* differently on the other network (different tools, hosts, timing), a change that no label-free re-weighting of the source can see. Part 4.3 tests a recalibration that uses a little target data.
#
# ## 2.4 How do normal-traffic scores shift, and why is ToN->UNSW silent?
# **Simple.** Plot, for every threshold, the share of normal flows scoring above it, on the source (validation) and on the target (test). If the target curve sits above the source curve at the source's threshold, the budget is overspent. A detector that raises *no* alert (RF ToN->UNSW) has a threshold above every score the target ever produces.
#
# **Technical.** Survival curves `P(score > t | normal)` from the full stored seed-221 scores (all flows, not the sample), log y-axis, vertical line at `t_b`. The table gives the threshold, the target's 99th percentile and maximum normal score, and the realised false-alarm rate.

# %%
fig, axes = plt.subplots(2, 3, figsize=(12.5, 6), sharey=True); rows = []
for ax, (A, B) in zip(axes.ravel(), PAIRS):
    col = "score_rf"; sv = np.sort(sc(A, 221, "val", A, col)[yy(A, 221, "val", A) == 0]); st = np.sort(sc(A, 221, "test", B, col)[yy(A, 221, "test", B) == 0])
    t = budget_threshold(sv, .01)
    grid_ = np.unique(np.quantile(np.concatenate([sv, st]), np.linspace(0, 1, 400)))
    ax.plot(grid_, 1 - np.searchsorted(sv, grid_, side="right") / len(sv), color=C_RF, label=f"source normal ({A} validation)")
    ax.plot(grid_, 1 - np.searchsorted(st, grid_, side="right") / len(st), color=C_RED, label=f"target normal ({B} test)")
    ax.axvline(t, color="k", ls="--", lw=1); ax.axhline(.01, color=C_GREY, lw=.8); ax.set_yscale("log"); ax.set_ylim(1e-5, 1.2); ax.set_title(f"RF {A}->{B}"); ax.set_xlabel("RF vote share")
    rows.append(dict(source=A, target=B, t_b=t, target_p99=float(np.quantile(st, .99)), target_max=float(st.max()), realised_fpr=float((st > t).mean()), budget_use=float((st > t).mean() / .01)))
axes[0, 0].legend(fontsize=7.5); axes[0, 0].set_ylabel("share of normal flows above t"); axes[1, 0].set_ylabel("share of normal flows above t")
plt.tight_layout(); savefig("p2_score_survival"); SHIFT = pd.DataFrame(rows); display(SHIFT.round(4)); SHIFT.to_csv(RES / "p2_benign_score_shift_rf.csv", index=False)

# %% [markdown]
# **Reading.** `[measured]` For CSE->ToN and CSE->UNSW the target curve lies far above the source curve at `t_b` (the source's 1% threshold is a very low vote share, about 0.04, so a large part of the target's normal flows exceeds it: realised false-alarm rates 32% and 29%). For ToN->UNSW the ToN threshold (about 0.92) lies above the largest score any UNSW normal flow reaches (0.87), so the model never alerts: *"within budget" there means "silent"*, and its miss rate is 100%. `[inference]` ToN's high threshold reflects ToN-normal traffic that its own forest confidently calls attack (about 13% of ToN attacks are still missed at 1% FPR at home despite a high AUC). Possible causes are label noise or benign look-alike traffic; this notebook did not inspect those flows.
#
# ## 2.5 Why does the RF trained on UNSW rank CSE and ToN *backwards*?
# **Simple.** The main results show AUC *below 0.5* for UNSW->CSE (0.16) and UNSW->ToN (0.23): the model scores attacks as *more normal* than normal traffic, worse than a coin flip. That cannot come from the threshold; the order itself is reversed. We test four explanations, one per step: (a) single features point the opposite way in different networks; (b) it needs *combinations* of features (depth test); (c) it is a few simple rules (a 3-question tree reproduces it); (d) one group of columns is to blame (ablation).
#
# **Technical.** All models here are diagnostic RFs (100 trees, `min_samples_leaf = 5`, `random_state = 221`) trained on the UNSW training sample (all 142k flows) and scored on the CSE and ToN test samples. AUC is the area under the ROC curve (0.5 = random order).

# %%
# (a) one feature at a time: AUC of each raw feature as a score, in each network (test samples)
def uni_auc(net):
    X = XS("UNSW", net, "test"); y = Y(net, "test"); return {c: roc_auc_score(y, X[c].fillna(X[c].median()).values) for c in FEATS}
UNI = pd.DataFrame({k: uni_auc(k) for k in SRCS}); UNI.to_csv(RES / "p2_univariate_auc.csv")
def strong(s): return np.abs(s - .5) > .05
flip = UNI[(strong(UNI.UNSW) & strong(UNI.CSE) & ((UNI.UNSW > .5) != (UNI.CSE > .5)))]
print(f"features pointing the SAME way in UNSW and CSE (|AUC-0.5| > 0.05 in both): {int((strong(UNI.UNSW) & strong(UNI.CSE) & ((UNI.UNSW > .5) == (UNI.CSE > .5))).sum())}; pointing the OPPOSITE way: {len(flip)}")
display(flip.round(2))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4));
for ax, k in zip(axes, ("CSE", "ToN")):
    ax.scatter(UNI.UNSW, UNI[k], s=22, color=C_RF); ax.axhline(.5, color=C_GREY, lw=.8); ax.axvline(.5, color=C_GREY, lw=.8); ax.plot([0, 1], [0, 1], "k:", lw=.8)
    ax.set_xlabel("single-feature AUC in UNSW"); ax.set_ylabel(f"single-feature AUC in {k}"); ax.set_title(f"37 features: UNSW vs {k}"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
plt.tight_layout(); savefig("p2_univariate_auc")

# %%
# (b) depth test: how many questions per tree are needed to invert the ranking?  (c) one 3-question tree
Xu = XS("UNSW", "UNSW", "train"); yu = Y("UNSW", "train")
Xte = {k: XS("UNSW", k, "test") for k in SRCS}
def auc_of(model):
    return {k: roc_auc_score(Y(k, "test"), model.predict_proba(Xte[k])[:, 1]) for k in SRCS}
def depth_run():
    rows = []
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=221)).fit(Xu, yu); rows.append(dict(model="logistic regression", depth=0, **auc_of(lr)))
    for d_ in (1, 2, 3, 4, 6, 10, None):
        rf = RandomForestClassifier(100, max_depth=d_, min_samples_leaf=5, n_jobs=4, random_state=221).fit(Xu, yu)
        rows.append(dict(model="forest", depth=99 if d_ is None else d_, **auc_of(rf)))
    return pd.DataFrame(rows)
DEPTH = cached_csv("p2_depth_test_unsw", depth_run); display(DEPTH.round(3))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); z = DEPTH[DEPTH.model == "forest"]
for k, col in (("CSE", C_RED), ("ToN", C_IF), ("UNSW", C_GREEN)): ax.plot(z.depth.astype(str).replace("99", "none"), z[k], "o-", color=col, label=f"tested on {k}" + (" (home)" if k == "UNSW" else ""))
ax.axhline(.5, color="k", ls="--", lw=1); ax.set_xlabel("max. questions per tree (depth)"); ax.set_ylabel("AUC"); ax.set_title("UNSW-trained forest: AUC vs tree depth"); ax.legend(); plt.tight_layout(); savefig("p2_depth_test")
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=221).fit(Xu, yu)
print(export_text(tree, feature_names=list(Xu.columns), show_weights=False))
leaf_rows = []
for k in SRCS:
    lid = tree.apply(Xte[k]); y_ = Y(k, "test")
    for L in np.unique(tree.apply(Xu)):
        leaf_rows.append(dict(network=k, leaf=int(L), p_attack_in_leaf=float(tree.tree_.value[L][0][1] / tree.tree_.value[L][0].sum()), share_of_normal=float((lid[y_ == 0] == L).mean()), share_of_attacks=float((lid[y_ == 1] == L).mean())))
LEAF = pd.DataFrame(leaf_rows); LEAF.to_csv(RES / "p2_three_question_tree_leaves.csv", index=False)
big = LEAF[(LEAF.share_of_normal > .1) | (LEAF.share_of_attacks > .1)].sort_values(["leaf", "network"]); display(big.round(3))
print("AUC of the single 3-question tree:", {k: round(roc_auc_score(Y(k, "test"), tree.predict_proba(Xte[k])[:, 1]), 3) for k in SRCS})

# %%
# (d) ablation: remove one group of columns, retrain on UNSW, score CSE and ToN
GROUPS = {"none (full)": [], "DNS columns": [c for c in FEATS if c.startswith("DNS_")], "protocol ids": ["PROTOCOL", "L7_PROTO"],
          "TCP state": ["TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT"], "packet-size bins": [c for c in FEATS if c.startswith("NUM_PKTS")],
          "throughput / rates": [c for c in FEATS if "THROUGHPUT" in c or "SECOND_BYTES" in c], "ICMP + FTP": ["ICMP_TYPE", "ICMP_IPV4_TYPE", "FTP_COMMAND_RET_CODE"]}
GROUPS["all of the above"] = sorted({c for g in GROUPS.values() for c in g})
def ablate():
    rows = []
    for name, drop in GROUPS.items():
        keep = [c for c in FEATS if c not in drop]
        rf = RandomForestClassifier(100, min_samples_leaf=5, n_jobs=4, random_state=221).fit(Xu[keep], yu)
        rows.append(dict(dropped=name, n_dropped=len(drop), **{k: roc_auc_score(Y(k, "test"), rf.predict_proba(Xte[k][keep])[:, 1]) for k in SRCS}))
    return pd.DataFrame(rows)
ABL = cached_csv("p2_group_ablation_unsw", ablate); display(ABL.round(3))
print(f"Best AUC on CSE / ToN over all ablations: {ABL.CSE.max():.3f} / {ABL.ToN.max():.3f}  (0.5 = random order)")

# %% [markdown]
# **Reading.** `[measured]` (a) Single features mostly point the same way in the three networks (29 features point the same way in UNSW and CSE, 3 the opposite way), so the inversion is **not** a collection of simple sign flips. (b) A forest limited to one question per tree is not inverted (AUC 0.82 on CSE, 0.61 on ToN), but from two questions per tree on, the AUC on CSE drops to 0.31 and keeps falling to 0.17 for full trees, while the home AUC stays above 0.96. Logistic regression is not inverted on CSE (0.64) and sits near random on ToN (0.47). So the inversion needs a **combination** of features. (c) A **single tree with three questions** already scores 0.15 on CSE and 0.34 on ToN (home 0.975). Its leaves show why: the leaf that holds 90% of UNSW normal flows (predicting normal) also holds 67% of CSE attacks and 49% of ToN attacks, and the leaf with a 74% attack share in UNSW training holds 74% of CSE normal flows and 51% of ToN normal flows. (d) Removing a whole column group, or all 22 columns of the listed groups at once, does **not** restore the AUC to 0.5: the best case is 0.27 on CSE and 0.30 on ToN. `[inference]` The simplest account is *coverage*: a forest must answer for every region of feature space; UNSW's training data barely populate the region where CSE/ToN traffic lives, and the few UNSW flows there are mostly attacks. This is a statement about one tree's leaf shares, not proof for the whole forest; the next section checks whether training-set size is the driver.
#
# ## 2.6 Source network or training-set size?
# **Simple.** UNSW is the *smallest* network (about 142k training flows against 1M for the other two in the main runs). Maybe small training sets produce inverted rankings, whatever the network. To separate the two, train the same forest on training sets of the **same size** from each network.
#
# **Technical.** For each source and each size n in {2k, 8k, 30k, 142k} we draw n training flows (label-stratified, 3 seeds), train a forest (100 trees, `min_samples_leaf = 5`), and report the AUC on the other two networks' test samples and the budget use at b = 1% (threshold from the source validation sample). 142k = the UNSW training size. Mean and range over 3 seeds.

# %%
SIZES = (2_000, 8_000, 30_000, 142_000)
def size_run():
    rows = []
    for A in SRCS:
        Xtr_all, ytr_all = XS(A, A, "train"), Y(A, "train"); Xv = XS(A, A, "val"); Xt = {k: XS(A, k, "test") for k in SRCS}
        for n in SIZES:
            for sd_ in (221, 222, 223):
                rng = np.random.default_rng([sd_, NETCODE[A], n]); ii = strat_sample(np.arange(len(ytr_all)), ytr_all, n, rng)
                rf = RandomForestClassifier(100, min_samples_leaf=5, n_jobs=4, random_state=sd_).fit(Xtr_all.iloc[ii], ytr_all[ii])
                r = transfer_rows("rf", A, rf.predict_proba(Xv)[:, 1], {k: rf.predict_proba(Xt[k])[:, 1] for k in SRCS}); r["n_train"] = len(ii); r["seed"] = sd_; rows.append(r)
    return pd.concat(rows, ignore_index=True)
SIZE = cached_csv("p2_size_vs_network", size_run)
agg = SIZE[SIZE.source != SIZE.target].groupby(["source", "target", "n_train"]).agg(auc=("auc", "mean"), auc_min=("auc", "min"), auc_max=("auc", "max"), budget_use=("fpr_over_budget", "mean"), miss=("miss", "mean")).reset_index()
display(agg[agg.n_train.between(100_000, 150_000)].round(3))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for (A, B), col in zip(PAIRS, [C_RF, "#6aa0d8", C_IF, "#f3b869", C_RED, "#e8a0a0"]):
    q = agg[(agg.source == A) & (agg.target == B)]
    axes[0].errorbar(q.n_train, q.auc, yerr=[q.auc - q.auc_min, q.auc_max - q.auc], marker="o", color=col, label=f"{A}->{B}", capsize=2)
    axes[1].plot(q.n_train, np.maximum(q.budget_use, .02), "o-", color=col, label=f"{A}->{B}")
axes[0].axhline(.5, color="k", ls="--", lw=1); axes[0].set_xscale("log"); axes[0].set_xlabel("training flows"); axes[0].set_ylabel("AUC on the other network"); axes[0].set_title("Ranking quality vs training-set size"); axes[0].legend(ncol=2, fontsize=7.5)
axes[1].axhline(1, color="k", ls="--", lw=1); axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("training flows"); axes[1].set_ylabel("budget use (1x = kept)"); axes[1].set_title("Budget use vs training-set size")
plt.tight_layout(); savefig("p2_size_vs_network")

# %% [markdown]
# **Reading.** `[measured]` At the same training size (142k) the **source network still matters**: models trained on CSE or ToN do not invert on the other networks (AUC 0.58 to 0.78), while the UNSW-trained model does (0.16 and 0.25). More UNSW data makes the inversion *stronger*, not weaker (UNSW->CSE AUC 0.25 at 2k flows, 0.16 at 142k; UNSW->ToN 0.43 to 0.25), and cross-network AUC of the CSE- and ToN-trained models mostly falls slightly with more data (e.g. ToN->CSE 0.68 to 0.60) except ToN->UNSW (0.70 to 0.78). The overspend of CSE-trained models stays large at every size (21x to 31x for CSE->ToN, 8x to 26x for CSE->UNSW). So the small size of UNSW is not the explanation for the inversion. `[inference]` The *kind* of traffic UNSW contains (88% exploit/fuzz/generic attacks; see 2.7) is the likelier driver; this notebook cannot rule out an interaction between size and diversity, and it used 3 seeds and 100-tree diagnostic forests.
#
# ## 2.7 Do the networks contain the same attacks, and which are missed?
# **Simple.** "Attack" is a different mix of behaviours in each network. A detector trained where the attacks are mostly floods will not necessarily recognise password-guessing or web injection. We group the original attack labels into families (the grouping is ours, not the dataset authors') and measure which families the transferred detector misses.
#
# **Technical.** `FAM` maps the original labels to 7 families. Miss rate per family at the source's 1% budget threshold on the target test set, mean over the 5 seeds (full test sets, all stored scores).

# %%
FAM = {'Benign': 'benign', 'dos': 'DoS/DDoS', 'ddos': 'DoS/DDoS', 'xss': 'web injection', 'injection': 'web injection', 'password': 'brute force / password', 'scanning': 'scan / recon', 'ransomware': 'other', 'backdoor': 'other',
       'DoS attacks-Hulk': 'DoS/DDoS', 'DDOS attack-HOIC': 'DoS/DDoS', 'DoS attacks-GoldenEye': 'DoS/DDoS', 'DDoS attacks-LOIC-HTTP': 'DoS/DDoS', 'DDOS attack-LOIC-UDP': 'DoS/DDoS', 'DoS attacks-Slowloris': 'DoS/DDoS', 'DoS attacks-SlowHTTPTest': 'DoS/DDoS',
       'SSH-Bruteforce': 'brute force / password', 'FTP-BruteForce': 'brute force / password', 'Brute Force -Web': 'brute force / password', 'Brute Force -XSS': 'web injection', 'SQL Injection': 'web injection',
       'Infilteration': 'infiltration', 'Bot': 'other', 'Exploits': 'exploit/fuzz/generic', 'Fuzzers': 'exploit/fuzz/generic', 'Generic': 'exploit/fuzz/generic', 'DoS': 'DoS/DDoS', 'Reconnaissance': 'scan / recon',
       'Analysis': 'other', 'Shellcode': 'other', 'Backdoor': 'other', 'Worms': 'other'}
FAMS = ["DoS/DDoS", "brute force / password", "web injection", "exploit/fuzz/generic", "infiltration", "scan / recon", "other"]
FAMV = {k: LAB[k].Attack.astype(str).map(FAM).values for k in SRCS}
unk = {a for k in SRCS for a in LAB[k].Attack.astype(str).unique() if a not in FAM}; assert not unk, unk
mix = pd.DataFrame({k: pd.Series(FAMV[k][LAB[k].Label.values == 1]).value_counts(normalize=True) for k in SRCS}).reindex(FAMS).fillna(0); print("Share of each network's attacks by family:"); display(mix.round(3))
def family_miss():
    rows = []
    for A, B in [(a, b) for a in SRCS for b in SRCS]:
        for m, col in (("rf", "score_rf"), ("if", "score_if")):
            for s in SEEDS:
                t = budget_threshold(sc(A, s, "val", A, col)[yy(A, s, "val", A) == 0], .01); sB = sc(A, s, "test", B, col); yB = yy(A, s, "test", B)
                fam = FAMV[B][SC[(A, s)][f"test_{B}_row"]]
                g = pd.DataFrame({"fam": fam[yB == 1], "miss": (sB[yB == 1] <= t)}).groupby("fam").miss.agg(["mean", "size"])
                for f_, r in g.iterrows(): rows.append(dict(source=A, target=B, model=m, seed=s, family=f_, miss_rate=r["mean"], n=int(r["size"])))
    return pd.DataFrame(rows)
FM = cached_csv("p2_family_miss_by_seed", family_miss); FMM = FM.groupby(["source", "target", "model", "family"]).miss_rate.mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
order = [(a, b) for a in SRCS for b in SRCS]
for ax, m in zip(axes, ("rf", "if")):
    z = FMM[FMM.model == m].pivot_table(index=["source", "target"], columns="family", values="miss_rate").reindex(order)[[f for f in FAMS if f in set(FMM.family)]]
    im = ax.imshow(z.values, cmap="viridis_r", vmin=0, vmax=1, aspect="auto"); ax.set_xticks(range(z.shape[1]), z.columns, rotation=35, ha="right", fontsize=8); ax.set_yticks(range(len(z)), [f"{a}->{b}" for a, b in z.index]); ax.grid(False)
    for (r, c), v in np.ndenumerate(z.values):
        if not np.isnan(v): ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > .55 else "black")
    ax.set_title(f"{m.upper()}: miss rate by attack family at the 1% budget (blank = family absent)")
plt.tight_layout(); savefig("p2_family_miss")

# %% [markdown]
# **Reading.** `[measured]` The networks hold different attack populations: CSE is 83% DoS/DDoS, ToN a mix (48% DoS/DDoS, 33% web injection, 17% password attacks), UNSW 88% exploit/fuzz/generic. Cross-network rows of the heat map are mostly dark (families missed almost completely), with these exceptions: RF CSE->ToN misses 19% of password and 17% of injection attacks but 61% of DoS; IF trained on ToN or UNSW misses only 5% of CSE brute-force traffic (IF CSE->CSE also 4%), and IF CSE->UNSW and ToN->UNSW miss about 61% to 68% of exploit/fuzz traffic. Same-family transfer is **not automatic**: ToN is 48% DoS/DDoS, yet RF ToN->CSE misses 100% of CSE's DoS. `[inference]` The label "attack" does not mean one pattern across networks (different tools, protocols and capture setups), which, together with 2.5, is a plausible reason that *ranking*, not the threshold, is what fails.
#
# ### Part 2 in one table
# | Observation | Evidence | Strength |
# |---|---|---|
# | Retraining noise is much larger than test-set noise | 2.1: median ratio about 28x (middle half 13-50x) | measured |
# | False alarms are mostly TCP flows where the overspend is large | 2.2 (RF CSE->UNSW, CSE->ToN; IF in 4 of 6 directions) | measured |
# | Traffic-mix re-weighting does not restore the budget (RF: two cells slightly better, three worse) | 2.3 | measured; reason is inference |
# | ToN->UNSW RF is silent because ToN's threshold is above every UNSW normal score | 2.4 | measured; cause of the high threshold is inference |
# | UNSW->CSE/ToN inversion needs feature combinations, is reproduced by a 3-question tree, and no column group removes it | 2.5 | measured; coverage explanation is inference |
# | Not a pure training-set-size effect | 2.6 | measured at 3 seeds, diagnostic forests |
# | Attack families differ across networks and are not missed uniformly | 2.7 | measured; family grouping is ours |
