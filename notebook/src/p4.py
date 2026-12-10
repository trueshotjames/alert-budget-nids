# %% [markdown]
# ---
# # PART 4: Other angles on the research question: budgets, priors, and what could help
# Part 1 fixed one budget (1%, plus 0.1%), one attack prior (1%) and three cost ratios. Part 4 checks whether those choices matter, and tests simple remedies that a practitioner might try. Each remedy is a *question about the mechanism*, not a product recommendation.
#
# | Section | Question |
# |---|---|
# | 4.1 | Is the 1% budget special? Sweep the alert budget from 0.1% to 10%. |
# | 4.2 | Is the cost result tied to the 1% attack prior? Sweep the prior and the cost ratio. |
# | 4.3 | How many *target* normal flows are needed to repair the threshold? |
# | 4.4 | Does a *little labelled target data* during training help (few-shot retraining)? |
# | 4.5 | Does training on *several* networks help a network the model has never seen? |
# | 4.6 | Does *per-network feature rescaling* (no labels) remove the shift? |
# | 4.7 | Which Part-1 findings are stable across the five seeds? |

# %% [markdown]
# ## 4.1 Is the 1% budget special? Budget sweep
# **Simple.** A budget of 1% is a choice. A security team might allow 0.1% (very few false alarms) or 10% (lots). We repeat the main test at seven budgets and ask: does the failure of the threshold to carry over appear at every budget, or only at some?
#
# **Technical.** Same estimator as Part 1 (`ab_point`) on the stored full-data scores, all 5 seeds, b in {0.1%, 0.25%, 0.5%, 1%, 2%, 5%, 10%}. Reported: mean over seeds of miss rate, and `fpr / b` (budget use). A cross cell "overspends" if budget use > 2.

# %%
BSWEEP = (.001, .0025, .005, .01, .02, .05, .1)
BS = cached_csv("p4_budget_sweep_all_seeds", lambda: pd.DataFrame([ab_point(A, B, m, b, s) for A in SRCS for B in SRCS for m in ("rf", "if") for b in BSWEEP for s in SEEDS]))
BSM = BS.groupby(["source", "target", "model", "budget"])[["miss_rate", "fpr_over_budget", "oracle_miss_rate", "ranking_loss", "threshold_drift"]].mean().reset_index()
BSM["cell"] = np.where(BSM.source == BSM.target, "home", "cross")
agg = BSM.groupby(["model", "budget", "cell"]).agg(miss=("miss_rate", "mean"), oracle_miss=("oracle_miss_rate", "mean"), median_budget_use=("fpr_over_budget", "median"),
                                                   share_overspending=("fpr_over_budget", lambda v: float((v > 2).mean()))).reset_index()
agg.to_csv(RES / "p4_budget_sweep_summary.csv", index=False)
display(agg[agg.cell == "cross"].pivot_table(index="budget", columns="model", values=["miss", "oracle_miss", "median_budget_use", "share_overspending"]).round(3))
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
for m, col in (("rf", C_RF), ("if", C_IF)):
    for cell, ls in (("home", "-"), ("cross", "--")):
        z = agg[(agg.model == m) & (agg.cell == cell)]; axes[0].plot(z.budget, z.miss, ls, color=col, marker="o", ms=3, label=f"{m.upper()} {cell}")
    z = agg[(agg.model == m) & (agg.cell == "cross")]; axes[1].plot(z.budget, z.median_budget_use, color=col, marker="o", ms=3, label=m.upper()); axes[2].plot(z.budget, z.share_overspending, color=col, marker="o", ms=3, label=m.upper())
axes[0].set_xscale("log"); axes[0].set_ylabel("miss rate"); axes[0].set_title("Miss rate: home vs other networks"); axes[0].legend(fontsize=7)
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].axhline(1, color="k", ls=":"); axes[1].set_ylabel("median budget use (fpr / b)"); axes[1].set_title("Budget use on other networks")
axes[2].set_xscale("log"); axes[2].set_ylabel("share of 6 cross cells with budget use > 2"); axes[2].set_title("How often is the budget overspent?")
for ax in axes: ax.set_xlabel("alert budget b")
plt.tight_layout(); savefig("p4_budget_sweep")

# %% [markdown]
# **Reading.** `[measured]` The failure is not special to the 1% budget. At every budget from 0.1% to 10% the cross-network cells overspend, and the oracle miss rate (the miss rate if the budget *were* kept on the target) stays high: RF 0.90-1.00 and IF 0.69-0.99 across the sweep, against home miss rates of 4-40% (RF) at the same budgets. The overspend is largest at the strictest budgets for the CSE-trained RF (198x on ToN and 234x on UNSW at 0.1%, 32x and 29x at 1%, 4.1x and 3.2x at 10%); `[measured, derived: budget use x b]` the *absolute* false-alarm rate on those targets hardly moves (20-23% at b = 0.1%, 29-32% at 1%, 32-41% at 10%), `[inference]` the forest's CSE-tuned threshold sits near the bottom of the score range (a vote share of about 0.04 at b = 1%). The "median budget use" column must be read with care: it is a median over six cells, and for RF it is low at small b (1.5-1.7x at 0.1-0.5%) because three of the six cells are silent or near 1x there, while the CSE-sourced cells are 56-234x; it is not evidence that RF keeps small budgets. At the largest budget the apparent miss rate falls (RF 0.20, IF 0.26 across networks), but the oracle miss rate says that is the overspend again (RF oracle 0.90, IF 0.69). `[inference]` A more generous budget makes the threshold problem smaller in relative terms (median 2.8-4.8x at 10% instead of 6-7x at 1%, but still 10x in UNSW-sourced RF cells) but does not change the picture of Part 1, where detection across networks is only obtained by giving up the budget.
#
# ## 4.2 Is the cost result tied to the 1% attack prior? Prior and cost-ratio sweep
# **Simple.** The cost analysis assumes attacks are 1% of traffic and that a missed attack costs c times a false alarm. Both are guesses. Here the attack share is moved to 0.1%, 5% and 20%, with c = 10, 100, 1000. We ask whether the source-tuned threshold still beats the two "do nothing smart" rules (alert on everything, alert on nothing).
#
# **Technical.** `cost_point` from Part 1.7 with `pi` in {0.1%, 1%, 5%, 20%}; strategies RF-C and IF-C (threshold chosen to minimise normalised expected cost on the source validation data, under the *same* prior pi; the validation attack share stays as it is in the data). Regret = NEC minus the NEC of the best threshold for the same scores on the target. Seeds 221 and 222 only, to keep the run short; cross cells only. "Beats lazy" = NEC below `min(alert-all, alert-none)`. RF-A is excluded because its class weight is trained for the stored c, not for the changed prior.

# %%
PRIORS = (.001, .01, .05, .2)
def prior_run():
    rows = []
    for A, B in PAIRS:
        for c in CS:
            for pi in PRIORS:
                for s in (221, 222):
                    o = cost_point(A, B, s, c, pi); lz = o.pop("_lazy")
                    for k in ("RF-C", "IF-C"): rows.append(dict(source=A, target=B, c=c, pi=pi, seed=s, strategy=k, **o[k], **lz))
    return pd.DataFrame(rows)
PR = cached_csv("p4_prior_sweep", prior_run)
PR["lazy_best"] = PR[["alert_all", "alert_none"]].min(axis=1); PR["beats_lazy"] = PR.nec < PR.lazy_best
PRS = PR.groupby(["strategy", "pi", "c"]).agg(mean_regret=("regret", "mean"), share_beats_lazy=("beats_lazy", "mean"), share_regret_gt_005=("regret", lambda v: float((v > .005).mean()))).reset_index()
PRS.to_csv(RES / "p4_prior_sweep_summary.csv", index=False)
display(PRS.pivot_table(index=["strategy", "pi"], columns="c", values=["mean_regret", "share_beats_lazy"]).round(3))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
for st, col in (("RF-C", C_RF), ("IF-C", C_IF)):
    for c, ls in zip(CS, (":", "--", "-")):
        z = PRS[(PRS.strategy == st) & (PRS.c == c)]; axes[0].plot(z.pi, z.share_beats_lazy, ls, color=col, marker="o", ms=3, label=f"{st} c={c}"); axes[1].plot(z.pi, z.mean_regret, ls, color=col, marker="o", ms=3)
for ax in axes: ax.set_xscale("log"); ax.set_xlabel("attack prior pi")
axes[0].set_ylabel("share of cross cell-seeds that beat the best lazy rule"); axes[0].set_title("Does the tuned threshold beat doing nothing smart?"); axes[0].legend(fontsize=6.5)
axes[1].set_ylabel("mean regret (NEC)"); axes[1].set_title("Regret against the target-best threshold")
plt.tight_layout(); savefig("p4_prior_sweep")

# %% [markdown]
# **Reading.** `[measured]` (seeds 221-222, cross cells, RF-C and IF-C, mean regret and the share of the six cells in which the detector is cheaper than the better lazy rule.) The cost finding does not hinge on the 1% prior. RF-C beats the best lazy rule in at most 1 of 6 cells at any prior (0.001, 0.01, 0.05, 0.2) and cost ratio (10, 100, 1000): the largest share is 0.17. Its regret is large wherever the lazy rules are not already cheap, and grows with the prior at c = 10 (0.004, 0.045, 0.18, 0.39 for pi = 0.1%, 1%, 5%, 20%); at pi = 5% and c = 100 it is 0.47. IF-C has the lower regret in 10 of 12 (pi, c) settings (RF-C has the lower regret at pi = 0.1%, c = 100 and pi = 1%, c = 10), and it beats the lazy rules in all six cells at pi = 1%, c = 100 and at pi = 0.1%, c = 1,000, in 5 of 6 at pi = 5%, c = 10 and in 3 of 6 at pi = 5%, c = 100 and pi = 20%, c = 10. `[inference]` IF's advantage here is in cost and regret, not in ranking: Part 3 gives its cross-network AUC as 0.76 but its home AUC as only 0.81, and this notebook did not test why its threshold transfers better in cost terms. Part 1's conclusion "a copied RF threshold is not cheaper than a lazy rule" holds across the whole prior range tested here; the exact regret values depend on pi and c and should not be quoted outside this grid.
#
# ## 4.3 How many target normal flows repair the threshold?
# **Simple.** Suppose the operator can watch the new network for a while and collect some flows they trust to be normal. How many are needed before the alert line is back near the right place? We simulate this: take N normal flows of the new network, set the 1% line from them, and check on a *different* part of the new network.
#
# **Technical.** For each (source A, target B, model, seed) the stored target test scores are split at random into a *calibration half* and a disjoint *evaluation half* (fixed rng). Variant `benign`: N normal flows are drawn from the calibration half and the budget-b threshold is set on them. Variant `unlabelled`: N flows of any class are drawn and the threshold is the budget-b point of *all* of them (an operator who cannot tell attacks from normal traffic and simply caps alerts at b of the traffic). 100 repetitions per N; reported are the mean over repetitions and the 10th/90th percentile of the miss rate and of the budget use on the evaluation half. `none` = source threshold (Part 1); `oracle` = threshold from all benign flows of the evaluation half. With `N * b < 1` the budget threshold is the largest sampled score, so no flow is flagged (e.g. N = 30, b = 1%), an artefact worth seeing.

# %%
NS = (30, 100, 300, 1000, 3000, 10000); REPS = 100
def recal_cell(A, B, m, seed, b=.01):
    col = COL[m]; sB, yB = sc(A, seed, "test", B, col), yy(A, seed, "test", B)
    t_src = budget_threshold(sc(A, seed, "val", A, col)[yy(A, seed, "val", A) == 0], b)
    rng = np.random.default_rng([seed, NETCODE[A] * 10 + NETCODE[B], 4300]); perm = rng.permutation(len(sB)); half = len(sB) // 2; cal, ev = perm[:half], perm[half:]
    ben_ev, att_ev = np.sort(sB[ev][yB[ev] == 0]), np.sort(sB[ev][yB[ev] == 1])
    def at(t): return float(np.searchsorted(att_ev, t, "right") / len(att_ev)), float(1 - np.searchsorted(ben_ev, t, "right") / len(ben_ev))
    rows = []
    m0, f0 = at(t_src); rows.append(dict(variant="none", N=0, miss=m0, miss_p10=m0, miss_p90=m0, use=f0 / b, use_p10=f0 / b, use_p90=f0 / b))
    m1, f1 = at(budget_threshold(ben_ev, b)); rows.append(dict(variant="oracle", N=0, miss=m1, miss_p10=m1, miss_p90=m1, use=f1 / b, use_p10=f1 / b, use_p90=f1 / b))
    cal_ben, cal_all = cal[yB[cal] == 0], cal
    for N in NS:
        for variant, pool in (("benign", cal_ben), ("unlabelled", cal_all)):
            res = np.array([at(budget_threshold(sB[rng.choice(pool, N, replace=False)], b)) for _ in range(REPS)])
            ms, fs = res[:, 0], res[:, 1] / b
            rows.append(dict(variant=variant, N=N, miss=ms.mean(), miss_p10=np.quantile(ms, .1), miss_p90=np.quantile(ms, .9), use=fs.mean(), use_p10=np.quantile(fs, .1), use_p90=np.quantile(fs, .9)))
    return pd.DataFrame(rows).assign(source=A, target=B, model=m, seed=seed)
RC = cached_csv("p4_recalibration_by_cell", lambda: pd.concat([recal_cell(A, B, m, s) for A, B in PAIRS for m in ("rf", "if") for s in SEEDS], ignore_index=True))
RCM = RC.groupby(["model", "variant", "N"])[["miss", "miss_p10", "miss_p90", "use", "use_p10", "use_p90"]].mean().reset_index(); RCM.to_csv(RES / "p4_recalibration_summary.csv", index=False)
display(RCM.pivot_table(index=["variant", "N"], columns="model", values=["miss", "use"]).round(3))
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
for m, col in (("rf", C_RF), ("if", C_IF)):
    for variant, ls in (("benign", "-"), ("unlabelled", "--")):
        z = RCM[(RCM.model == m) & (RCM.variant == variant)]
        axes[0].plot(z.N, z.miss, ls, color=col, marker="o", ms=3, label=f"{m.upper()} {variant}"); axes[1].plot(z.N, z.use, ls, color=col, marker="o", ms=3)
    for k, (v, lsn) in enumerate((("none", ":"), ("oracle", "-."))):
        r = RCM[(RCM.model == m) & (RCM.variant == v)].iloc[0]; axes[0].axhline(r.miss, ls=lsn, color=col, lw=1, alpha=.6); axes[1].axhline(r.use, ls=lsn, color=col, lw=1, alpha=.6)
axes[1].axhline(1, color="k", lw=.8)
for ax in axes: ax.set_xscale("log"); ax.set_xlabel("number N of target flows used to set the threshold")
axes[0].set_ylabel("miss rate (mean of 6 cross cells x 5 seeds)"); axes[0].set_title("Miss rate (dotted = no recalibration, dash-dot = oracle)"); axes[0].legend(fontsize=7)
axes[1].set_yscale("log"); axes[1].set_ylabel("budget use"); axes[1].set_title("Budget use (1 = budget kept)")
plt.tight_layout(); savefig("p4_recalibration")

# %% [markdown]
# **Reading.** `[measured]` (mean of the six cross cells and five seeds; 100 random draws per cell and N.) With *normal* target flows, the budget is repaired quickly: budget use falls from 10x (IF) and 13x (RF) without recalibration to about 3.2x with N = 30 flows, 2x with 100, 1.3x with 300, 1.1x with 1,000 and 1.0x with 10,000. The miss rate, however, only moves to the oracle level: RF from 0.88 to 0.98, IF from 0.82 to 0.93. That is, recalibration buys back the *promise* (the budget) and costs the *detection* the overspend had been giving: after repair, an alert budget of 1% still leaves 93-98% of attacks undetected. With *unlabelled* target flows (benign and attack mixed, threshold at the budget point of all of them) budget use is 0.96-1.2x at N >= 1,000 but the miss rate is 0.97-0.99, higher than the benign-based oracle. `[inference]` Because the pooled flows include attacks (up to 64% of ToN flows), the budget point of *all* flows lies above the budget point of the normal flows alone. `[inference]` With a few hundred trusted normal flows a team can restore the false-alarm budget cheaply. This is the cheap answer to *threshold drift* and the Part-1 logic still applies: it does not touch ranking loss, which is the larger part of the damage.
#
# ## 4.4 Does a little labelled target data during training help?
# **Simple.** Another option is to retrain, adding a small number of *labelled* flows from the new network to the old network's training data. We test 0, 300, 3,000 and 30,000 labelled target flows, with and without giving those flows extra weight, and always put the alert line from 2,000 normal target flows (so threshold and training are tested separately from Section 4.3).
#
# **Technical.** Diagnostic RF (100 trees, min leaf 5) on the Part-2.0 sample. Training set = 60,000 stratified source training flows + `k` stratified target training flows. Variant `plain`: all rows weight 1. Variant `upweighted`: target rows weighted so that together they carry 20% of the total weight (only for k > 0). Threshold = 1% budget point of 2,000 random normal flows from the *target validation sample*; evaluation on the target test sample. `k = 0` is the recalibrated source-only baseline. One seed (221).

# %%
def fewshot_cell(A, B, k, variant, b=.01):
    rng = np.random.default_rng([221, NETCODE[A] * 10 + NETCODE[B], 4400 + k])
    Xa, ya = XS(A, A, "train"), Y(A, "train"); ia = strat_sample(np.arange(len(Xa)), ya, 60000, rng); X, y = Xa.iloc[ia], ya[ia]; w = np.ones(len(ia))
    if k > 0:
        Xb, yb = XS(A, B, "train"), Y(B, "train"); ib = strat_sample(np.arange(len(Xb)), yb, k, rng)
        X = pd.concat([X, Xb.iloc[ib]]); y = np.concatenate([y, yb[ib]]); w = np.concatenate([w, np.full(len(ib), .25 * len(ia) / len(ib)) if variant == "upweighted" else np.ones(len(ib))])
    m = RandomForestClassifier(100, min_samples_leaf=5, n_jobs=NJ, random_state=7).fit(X, y, sample_weight=w)
    vb = XS(A, B, "val")[(Y(B, "val") == 0)]; vb = vb.iloc[rng.choice(len(vb), 2000, replace=False)]
    t = budget_threshold(m.predict_proba(vb)[:, 1], b); sB, yB = m.predict_proba(XS(A, B, "test"))[:, 1], Y(B, "test")
    miss, fpr = fnr_fpr(sB, yB, t); ts = budget_threshold(sB[yB == 0], b); mo, _ = fnr_fpr(sB, yB, ts)
    return dict(source=A, target=B, k=k, variant=variant, miss=miss, budget_use=fpr / b, miss_oracle=mo, auc=roc_auc_score(yB, sB))
def fewshot_run():
    return pd.DataFrame([fewshot_cell(A, B, k, v) for A, B in PAIRS for k in (0, 300, 3000, 30000) for v in (("plain",) if k == 0 else ("plain", "upweighted"))])
FS = cached_csv("p4_fewshot_retraining", fewshot_run)
FSM = FS.groupby(["variant", "k"])[["miss", "budget_use", "miss_oracle", "auc"]].mean().reset_index(); display(FSM.round(3))
display(FS.pivot_table(index=["source", "target"], columns=["variant", "k"], values="miss").loc[PAIRS].round(2))
fig, ax = plt.subplots(figsize=(6.2, 4))
for v, ls in (("plain", "-"), ("upweighted", "--")):
    z = FSM[(FSM.variant == v) | ((FSM.k == 0) & (FSM.variant == "plain"))].sort_values("k"); ax.plot(np.maximum(z.k, 100), z.miss, ls, marker="o", color=C_RF, label=f"{v} (miss rate)"); ax.plot(np.maximum(z.k, 100), z.miss_oracle, ls, marker="s", color=C_GREEN, alpha=.7, label=f"{v} (oracle miss)")
ax.set_xscale("log"); ax.set_xlabel("labelled target flows added (0 plotted at 100)"); ax.set_ylabel("miss rate, mean of 6 cross cells"); ax.set_title("Few-shot retraining (1% budget from 2,000 target normal flows)"); ax.legend(fontsize=7)
plt.tight_layout(); savefig("p4_fewshot_retraining")

# %% [markdown]
# **Reading.** `[measured]` (diagnostic RF, seed 221; threshold from 2,000 normal target flows, so the budget is kept: budget use 1.0-1.2x in all rows.) With no target data the miss rate across networks is 0.97 (AUC 0.55). Adding 300 labelled target flows lowers it to 0.62 (AUC 0.93); 3,000 flows to 0.26 (AUC 0.97); 30,000 to 0.16, close to the home miss rates of Part 1 (0.11-0.13 for the full RF). Giving the target flows 20% of the total weight helps most when there are few of them (0.44 at 300, 0.23 at 3,000, 0.16 at 30,000). The benefit differs by direction: with 300 flows and extra weight, the CSE-target cells (ToN->CSE and UNSW->CSE) fall to 0.15, whereas CSE->ToN stays at 0.54 and UNSW->ToN at 0.68 (ToN has the most attack families, Part 2.7). `[inference]` The ranking can be repaired with a few hundred to a few thousand labelled flows from the target, which supports the interpretation that the failure is about *which attacks and traffic were seen*, not about the algorithm; this is one seed and one 60,000-flow source sample, so the exact numbers would move by the seed range of Part 2.1. Which target flows are labelled in practice (cost of labelling) is outside what the notebook can say.
#
# ## 4.5 Does training on several networks help a network the model has never seen?
# **Simple.** One reason a model fails on a new network is that it has seen only *one* kind of normal traffic. If we train on two networks together and test on the third (never seen), does it do better than either network alone? We also train on all three and test on each, to show how much the "never seen" part costs.
#
# **Technical.** Leave-one-network-out (LONO): training = 50,000 stratified training-sample flows from each of the two other networks (100,000 in total); threshold = 1% budget point of the pooled normal validation flows of those two networks; evaluation on the held-out network's test sample. Single-source baselines: the same size (100,000 stratified flows) from each one source alone, same recipe. `pooled_all` = 50,000 from each of the three networks, evaluated on each network's test sample (the target *is* in training, so it is not a transfer test). Diagnostic RF (100 trees, leaf 5) and IF (200 trees, 256 samples, benign-only). Missing durations are filled with the median of the pooled training flows. One seed (221).

# %%
def pooled_feats(net, part, med): return prep.prep(SUBP[(net, part)][FEATS], med)
def pool_run():
    rows = []
    def go(name, train_nets, targets, n_each, model):
        rng = np.random.default_rng([221, 4500, len(train_nets), sum(NETCODE[n] for n in train_nets)])
        med = float(np.mean([MED[n] for n in train_nets]))
        Xs, ys, Xv, yv = [], [], [], []
        for n in train_nets:
            Xn, yn = pooled_feats(n, "train", med), Y(n, "train"); i = strat_sample(np.arange(len(Xn)), yn, n_each, rng); Xs.append(Xn.iloc[i]); ys.append(yn[i])
            Xv.append(pooled_feats(n, "val", med)); yv.append(Y(n, "val"))
        X, y = pd.concat(Xs), np.concatenate(ys); Xv, yv = pd.concat(Xv), np.concatenate(yv)
        if model == "rf": m = RandomForestClassifier(100, min_samples_leaf=5, n_jobs=NJ, random_state=7).fit(X, y); f = lambda Z: m.predict_proba(Z)[:, 1]
        else: m = IsolationForest(n_estimators=200, max_samples=256, random_state=7, n_jobs=NJ).fit(X[y == 0]); f = lambda Z: -m.score_samples(Z)
        t = budget_threshold(f(Xv)[yv == 0], .01)
        for B in targets:
            sB, yB = f(pooled_feats(B, "test", med)), Y(B, "test"); miss, fpr = fnr_fpr(sB, yB, t); ts = budget_threshold(sB[yB == 0], .01); mo, _ = fnr_fpr(sB, yB, ts)
            rows.append(dict(setting=name, model=model, target=B, seen_in_training=B in train_nets, miss=miss, budget_use=fpr / .01, miss_oracle=mo, auc=roc_auc_score(yB, sB)))
    for model in ("rf", "if"):
        for B in SRCS:
            others = [n for n in SRCS if n != B]
            go("pooled_two_others", others, [B], 50000, model)
            for A in others: go(f"single_{A}", [A], [B], 100000, model)
        go("pooled_all", list(SRCS), list(SRCS), 50000, model)
    return pd.DataFrame(rows)
PL = cached_csv("p4_pooled_training", pool_run)
display(PL.pivot_table(index=["model", "target"], columns="setting", values="miss").round(3)); display(PL.pivot_table(index=["model", "target"], columns="setting", values="budget_use").round(2))
Pn = PL[~PL.seen_in_training].assign(kind=lambda d: np.where(d.setting == "pooled_two_others", "pooled (2 other networks)", "single other network"))
S = Pn.groupby(["model", "target", "kind"]).miss.mean().unstack("kind"); display(S.round(3)); S.to_csv(RES / "p4_pooled_vs_single_miss.csv")

# %% [markdown]
# **Reading.** `[measured]` (diagnostic models, seed 221; first table = miss rate, second = budget use, third = mean miss.) Training on the two *other* networks does **not** beat training on a single other network: the mean miss rate is 0.95-1.00 for RF (pooled) vs 0.69-1.00 (single source), and for IF 0.87-1.00 (pooled) vs 0.71-0.88. The one apparent pooled win in budget terms (RF: ToN 29x to 6.2x, UNSW 25.5x to 0x) comes from losing detection: the miss rate there is 0.95-1.00 (the CSE-only RF on ToN missed 0.39 at 29x overspend). Training on all three networks, including the target's own flows (`pooled_all`), restores the RF to home-like values (miss 0.05-0.15; budget use 0.1x on CSE, 1.0x on UNSW, 3.7x on ToN), which shows the model *can* represent all three networks in one ranking when the target is in training. `[inference]` Adding another source network does not help a model across a network it has never seen; coverage of the target's own traffic does (this agrees with 4.4). One seed, pooled sample of 100,000 flows.
#
# ## 4.6 Does per-network feature rescaling remove the shift?
# **Simple.** Maybe the networks differ only in the *scale* of their numbers (some use bigger packets, some have longer flows). If we replace each number by its *rank within its own network* (0 = smallest value seen on that network, 1 = largest), a "big" flow on one network means a big flow on the other. This uses the new network's flows (no labels, no attack information) but needs a batch of them.
#
# **Technical.** `QuantileTransformer(n_quantiles = 256, output = uniform)` fitted separately for each network on its sampled *training* flows (all classes, labels not used); the source model is trained on the source-transformed training flows and applied to the target-transformed test flows; the threshold is the 1% point of source-transformed normal validation flows. Diagnostic RF and IF (as in 3.1). One seed. Compared to the same models on raw features from Section 3.1. `[measured]` rescaling can only remove differences that act on each feature's *marginal distribution*; combination effects (Section 2.5) are untouched by construction.

# %%
from sklearn.preprocessing import QuantileTransformer
def qt_run():
    QT = {n: QuantileTransformer(n_quantiles=256, output_distribution="uniform", subsample=200_000, random_state=7).fit(XS(n, n, "train")) for n in SRCS}
    def T(src, net, part): return pd.DataFrame(QT[net].transform(XS(src, net, part)), columns=FEATS)
    rows = []
    for A in SRCS:
        Xtr, ytr = T(A, A, "train"), Y(A, "train")
        for name, (fam, fn) in (("rf_quantile", ("supervised", sup(lambda: RandomForestClassifier(100, min_samples_leaf=5, n_jobs=NJ, random_state=7)))), ("if_quantile", ("benign-only", benign("if", n_estimators=200, max_samples=256)))):
            outs = fn(Xtr, ytr, [T(A, A, "val")] + [T(A, B, "test") for B in SRCS]); rows.append(transfer_rows(name, A, outs[0], dict(zip(SRCS, outs[1:])), extra=dict(family=fam)))
    return pd.concat(rows, ignore_index=True)
QZ = cached_csv("p4_quantile_rescaling", qt_run)
QS = zoo_summary(pd.concat([QZ, ZOO[ZOO.model.isin(["rf", "if"])]], ignore_index=True)).loc[["rf", "rf_quantile", "if", "if_quantile"]]
QS.to_csv(RES / "p4_quantile_rescaling_summary.csv"); display(QS[["home_miss", "cross_miss", "median_budget_use", "ranking_loss", "threshold_drift", "home_auc", "cross_auc"]].round(3))
Q2 = pd.concat([QZ, ZOO[ZOO.model.isin(["rf", "if"])]]); Q2 = Q2[Q2.source != Q2.target].assign(cell=lambda d: d.source + "->" + d.target)
display(Q2.pivot_table(index="cell", columns="model", values="fpr_over_budget").loc[[f"{a}->{b}" for a, b in PAIRS]].round(2))

# %% [markdown]
# **Reading.** `[measured]` Rank-rescaling each network's features (no labels, but all target flows) leaves the supervised ranking essentially unchanged: RF home AUC 0.977 vs 0.977, cross AUC 0.504 to 0.595, ranking loss 0.844 to 0.853, cross miss 0.887 to 0.887. Its *median* budget use falls from 5.2x to 1.1x, but this is a median across cells; per cell, the CSE-trained RF still overspends 20x on ToN (29x before) and 23x on UNSW (27x before), while the other RF cells stay near or below 2x (UNSW->ToN improves from 9.3x to 2.0x). For the IF, rescaling raises the home AUC (0.81 to 0.87) and lowers the cross miss rate (0.82 to 0.65), but the median budget use rises from 6.1x to 9.3x and the budget use per cell moves in both directions (CSE->UNSW 20x to 12x; ToN->UNSW 21x to 26x; UNSW->ToN 3.7x to 11x). `[inference]` Marginal rescaling removes only part of the shift: what remains is in the *combinations* of features (Part 2.5) and in the *kind* of traffic (Part 2.2/2.7). One seed; diagnostic models.
#
# ## 4.7 Which Part-1 findings are stable across the five seeds?
# **Simple.** Part 2.1 showed that retraining changes results much more than test-set resampling. So before leaning on a finding, count in how many of the five training runs it holds.
#
# **Technical.** For each cross cell at b = 1% (stored full-data scores): the number of seeds (out of 5) in which (i) RF overspends the budget by more than 2x, (ii) RF is silent (budget use < 0.5), (iii) RF misses fewer attacks than IF, (iv) IF overspends by more than 2x. `5` or `0` mean the statement has the same truth value in every seed; values in between mean the finding depends on the training run.

# %%
Z1 = AB[(AB.budget == .01) & (AB.source != AB.target)]
rf_, if_ = Z1[Z1.model == "rf"].set_index(["source", "target", "seed"]), Z1[Z1.model == "if"].set_index(["source", "target", "seed"])
ST = pd.DataFrame({"RF overspends >2x": (rf_.fpr_over_budget > 2), "RF silent (<0.5x)": (rf_.fpr_over_budget < .5), "RF misses fewer than IF": (rf_.miss_rate < if_.miss_rate), "IF overspends >2x": (if_.fpr_over_budget > 2)})
ST = ST.groupby(["source", "target"]).sum().loc[PAIRS]; ST.to_csv(RES / "p4_seed_stability_of_findings.csv"); display(ST)
fig, ax = plt.subplots(figsize=(7, 3.2)); im = ax.imshow(ST.values, cmap="Blues", vmin=0, vmax=5, aspect="auto")
ax.set_xticks(range(4), ST.columns, fontsize=8, rotation=15); ax.set_yticks(range(6), [f"{a}->{b}" for a, b in PAIRS], fontsize=8)
for i in range(6):
    for j in range(4): ax.text(j, i, int(ST.values[i, j]), ha="center", va="center", color="white" if ST.values[i, j] > 2.5 else "black")
ax.set_title("Seeds (of 5) in which the statement holds, b = 1%"); plt.colorbar(im, ax=ax, shrink=.8); plt.tight_layout(); savefig("p4_seed_stability")

# %% [markdown]
# **Reading.** `[measured]` (five seeds, b = 1%, stored full-data scores.) The strongest statements hold in all five seeds: RF overspends by more than 2x in CSE->ToN, CSE->UNSW and UNSW->ToN (5/5); RF ToN->UNSW is silent (5/5); IF overspends by more than 2x in CSE->ToN, CSE->UNSW, ToN->CSE and ToN->UNSW (5/5); RF misses fewer attacks than IF only in CSE->ToN (5/5) and in none of the other five directions (0/5). Other statements depend on the training run: RF overspends in ToN->CSE in 3 of 5 seeds and in UNSW->CSE in 2 of 5 (their means of 2.2x and 1.5x straddle the cut-off 2x); IF overspends in UNSW->ToN in 1 of 5 and UNSW->CSE in 0 of 5. `[inference]` Statements about the direction *leaving CSE* and about the silent ToN->UNSW RF are stable; statements about the size of the overspend in the other directions, and any RF-versus-IF ranking outside CSE->ToN, should be read with the seed range (Part 2.1) beside them.
