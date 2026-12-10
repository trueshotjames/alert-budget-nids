# %% [markdown]
# ---
# # PART 3: Is it the model? Other classical detectors, and Random Forest / Isolation Forest settings
# Parts 1-2 used one supervised model (Random Forest) and one benign-only model (Isolation Forest). A fair worry is that the failure is a quirk of those two. Part 3 re-runs the *same transfer test* with other classical models, and with different settings of RF and IF.
#
# **Protocol (same for every model).** Train on the source network's sampled training flows (Part 2.0 sample, seed 221). Fix the threshold at the 1% alert budget on the source's normal validation flows. Apply that threshold to every network's test sample. Report, per source -> target cell: miss rate (share of attacks not alerted), budget use (`fpr / b`, where 1.0 means the false-alarm budget was kept), AUC, and the Part-1 split of the extra misses into *ranking loss* and *threshold drift*.
#
# **Technical notes.** `[measured]` = read from the tables below. All forests here have 100 trees (Part 1 used 300), so these numbers are *diagnostic* and must not be mixed with the Part 1 tables. One seed (221) and one sample: differences smaller than the seed range seen in Part 2.1 (a median 28x the bootstrap width) should not be read as real. Benign-only models (IF, OCSVM, LOF, Mahalanobis, PCA) see only normal flows in training; supervised models see both classes. Scores: supervised = P(attack); benign-only = anomaly score, higher means more unusual. Scaling (z-score using the source's training flows) is used where the model needs it (LogReg, kNN, NB, OCSVM, LOF, Mahalanobis, PCA); tree models use raw prepared features.

# %%
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.naive_bayes import GaussianNB
from sklearn.decomposition import PCA
ZOO_DIR = CACHE / "zoo"; ZOO_DIR.mkdir(exist_ok=True)
NJ = -1

def _sub(Xtr, ytr, n, seed, benign_only=False):
    idx = np.where(ytr == 0)[0] if benign_only else np.arange(len(Xtr))
    if n is not None and n < len(idx):
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, n, replace=False) if benign_only else strat_sample(idx, ytr, n, rng)
    return Xtr.iloc[idx], ytr[idx]

def sup(make, scale=False, n_fit=None, seed=7):
    def f(Xtr, ytr, Xs):
        X, y = _sub(Xtr, ytr, n_fit, seed)
        m = make_pipeline(StandardScaler(), make()) if scale else make()
        m.fit(X, y); return [m.predict_proba(x)[:, 1] for x in Xs]
    return f

def benign(kind, n_fit=None, seed=7, contaminated=False, **kw):
    def f(Xtr, ytr, Xs):
        if kind == "if":
            X, _ = _sub(Xtr, ytr, None, seed, benign_only=not contaminated)
            m = IsolationForest(random_state=seed, n_jobs=NJ, **kw).fit(X); return [-m.score_samples(x) for x in Xs]
        X, _ = _sub(Xtr, ytr, n_fit, seed, benign_only=True); sc_ = StandardScaler().fit(X); Z = sc_.transform(X)
        if kind == "ocsvm":
            m = OneClassSVM(nu=.05, gamma="scale").fit(Z); return [-m.decision_function(sc_.transform(x)) for x in Xs]
        if kind == "lof":
            m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=NJ).fit(Z); return [-m.score_samples(sc_.transform(x)) for x in Xs]
        if kind == "mahalanobis":
            mu = Z.mean(0); P = np.linalg.pinv(np.cov(Z, rowvar=False) + 1e-3 * np.eye(Z.shape[1]))
            out = []
            for x in Xs:
                d = sc_.transform(x) - mu; out.append(np.einsum("ij,jk,ik->i", d, P, d))
            return out
        if kind == "pca":
            m = PCA(n_components=10, random_state=seed).fit(Z)
            return [((sc_.transform(x) - m.inverse_transform(m.transform(sc_.transform(x)))) ** 2).sum(1) for x in Xs]
        raise ValueError(kind)
    return f

def run_model(name, fn, family):
    rows = []
    for A in SRCS:
        t0 = time.time(); Xtr, ytr = XS(A, A, "train"), Y(A, "train")
        outs = fn(Xtr, ytr, [XS(A, A, "val")] + [XS(A, B, "test") for B in SRCS])
        rows.append(transfer_rows(name, A, outs[0], dict(zip(SRCS, outs[1:])), extra=dict(family=family, secs=round(time.time() - t0, 1))))
    return pd.concat(rows, ignore_index=True)

def run_all(specs):
    out = []
    for name, (family, fn) in specs.items():
        out.append(cached_csv(f"zoo_{name}", lambda: run_model(name, fn, family), where=ZOO_DIR))
    return pd.concat(out, ignore_index=True)

def zoo_summary(Z):
    Z = Z.assign(cell=np.where(Z.source == Z.target, "home", "cross"))
    h = Z[Z.cell == "home"].groupby("model").agg(home_miss=("miss", "mean"), home_auc=("auc", "mean"))
    c = Z[Z.cell == "cross"].groupby("model").agg(cross_miss=("miss", "mean"), cross_auc=("auc", "mean"), median_budget_use=("fpr_over_budget", "median"),
                                                  ranking_loss=("ranking_loss", "mean"), threshold_drift=("threshold_drift", "mean"), cross_miss_oracle=("miss_oracle", "mean"))
    fam = Z.groupby("model").family.first()
    S = h.join(c).join(fam); S["rise"] = S.cross_miss - S.home_miss; return S

# %% [markdown]
# ## 3.1 Other classical models, same protocol
# **Simple.** Eleven different ways of spotting attacks: two families. *Supervised* models learn from labelled normal **and** attack flows (decision-tree ensembles, boosting, a linear model, nearest neighbours, Naive Bayes). *Benign-only* models learn only what normal looks like and flag anything unusual (Isolation Forest, one-class SVM, nearest-neighbour outlier factor, distance from the average, PCA reconstruction error). They are common classical choices for this kind of data. If the failure to carry a threshold across networks belongs to Random Forest and Isolation Forest only, other models should keep their budget. If it belongs to the setting, they should fail too.
#
# **Technical.** Specs: `rf` 100 trees, min leaf 5; `extra_trees` 100 trees, leaf 5; `hist_gb` (HistGradientBoosting, 150 iterations, depth-limited by default leaves 31); `logreg` (z-score, L2, C = 1); `knn15` (z-score, 15 neighbours, 20,000-flow stratified training subsample for speed); `naive_bayes` (Gaussian, z-score); `if` (200 trees, 256 samples, benign-only); `ocsvm` (RBF, nu = 0.05, 8,000 benign flows); `lof` (20 neighbours, novelty mode, 15,000 benign flows); `mahalanobis` (distance to the benign mean using the benign covariance, ridge 1e-3); `pca_recon` (10 components, reconstruction error). kNN, OCSVM and LOF are subsampled because their cost grows with the training size; the subsample is drawn with a fixed seed. Each model is cached in `cache/zoo/` so an interrupted run resumes.

# %%
SPECS = {
    "rf": ("supervised", sup(lambda: RandomForestClassifier(100, min_samples_leaf=5, n_jobs=NJ, random_state=7))),
    "extra_trees": ("supervised", sup(lambda: ExtraTreesClassifier(100, min_samples_leaf=5, n_jobs=NJ, random_state=7))),
    "hist_gb": ("supervised", sup(lambda: HistGradientBoostingClassifier(max_iter=150, random_state=7))),
    "logreg": ("supervised", sup(lambda: LogisticRegression(C=1.0, max_iter=300), scale=True)),
    "knn15": ("supervised", sup(lambda: KNeighborsClassifier(15, n_jobs=NJ), scale=True, n_fit=20000)),
    "naive_bayes": ("supervised", sup(lambda: GaussianNB(), scale=True)),
    "if": ("benign-only", benign("if", n_estimators=200, max_samples=256)),
    "ocsvm": ("benign-only", benign("ocsvm", n_fit=8000)),
    "lof": ("benign-only", benign("lof", n_fit=15000)),
    "mahalanobis": ("benign-only", benign("mahalanobis")),
    "pca_recon": ("benign-only", benign("pca")),
}
ZOO = run_all(SPECS); ZOO.to_csv(RES / "p3_model_zoo_cells.csv", index=False)
ZS = zoo_summary(ZOO); ZS.to_csv(RES / "p3_model_zoo_summary.csv")
order = ZS.sort_values(["family", "cross_miss"]).index.tolist()
display(ZS.loc[order, ["family", "home_miss", "cross_miss", "rise", "median_budget_use", "ranking_loss", "threshold_drift", "cross_miss_oracle", "home_auc", "cross_auc"]].round(3))

# %%
def heat(ax, M, title, cmap, vmin=None, vmax=None, fmt="{:.2f}", norm=None):
    im = ax.imshow(M.values, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=40, ha="right", fontsize=8); ax.set_yticks(range(M.shape[0]), M.index, fontsize=8); ax.set_title(title, fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isfinite(v): ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5, color="white" if (norm is None and vmax and v > .6 * vmax) else "black")
    return im
from matplotlib.colors import LogNorm
def zoo_heat(Z, order, name):
    Zc = Z.assign(cell=Z.source + "->" + Z.target)
    cells = [f"{a}->{a}" for a in SRCS] + [f"{a}->{b}" for a, b in PAIRS]
    Mm = Zc.pivot_table(index="model", columns="cell", values="miss").loc[order, cells]
    Mb = Zc.pivot_table(index="model", columns="cell", values="fpr_over_budget").loc[order, cells]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(order) + 2.2))
    heat(axes[0], Mm, "Miss rate at the 1% alert budget (lower = better)", "viridis_r", 0, 1)
    heat(axes[1], Mb.clip(lower=0.03), "Budget use = false-alarm rate / 1%  (1.0 = budget kept)", "RdBu_r", fmt="{:.2g}", norm=LogNorm(.03, 30))
    for ax in axes: ax.axvline(2.5, color="k", lw=1.5)
    plt.tight_layout(); savefig(name)
zoo_heat(ZOO, order, "p3_model_zoo_heatmaps")

# %% [markdown]
# **Reading.** `[measured]` (diagnostic 100-tree models, seed 221, 1% budget, mean of the six cross cells). **No model type both keeps its alarm budget and keeps its detection.** Every model except Naive Bayes (which raises no alerts at all: miss rate 100% everywhere) overspends the budget by at least 17x in at least one direction (kNN 17x, HistGB 23x, IF 21x, ExtraTrees 31x, RF 30x, LogReg 65x, OCSVM and PCA about 70x, Mahalanobis 68x, LOF 94x). The three supervised tree models that detect well at home (RF, ExtraTrees, HistGB: 13-17% missed at home) miss 86-92% of attacks on other networks. The benign-only models OCSVM, Mahalanobis, PCA and LOF miss *fewer* attacks on other networks than at home (e.g. OCSVM 70% at home, 54% across): that is not better transfer, it is the overspend (median budget use 20-44x) letting more traffic through. The column `cross_miss_oracle` makes this visible: it is the miss rate *if the budget were kept* on the target (oracle threshold; equal to `home_miss + ranking_loss`): it is 0.90-1.00 for every model, i.e. with an honest 1% budget, no model in this zoo detects more than about 10% of the target's attacks on average (IF is the best at 0.905, and it was already weak at home). Cross-network AUC is below 0.5 for HistGB (0.28) and LOF (0.38), near 0.5 for RF, LogReg and ExtraTrees, and highest for IF (0.76), Naive Bayes (0.75) and Mahalanobis/PCA (0.69). `[inference]` The Part-1 failure is therefore not specific to RF and IF: a ranking that does not transfer shows up in tree ensembles, boosting, linear, distance and density models alike. The benign-only family has the more stable *ranking* (AUC 0.66-0.76, except LOF) but is weak at home, so it has little to lose and little to offer.

# %% [markdown]
# ### 3.1b Does a model carry a *better ranking* even when its threshold fails?
# **Simple.** Two separate things can go wrong when a detector is moved: it can **rank** flows worse on the new network (attacks no longer look more suspicious than normal), or the alarm line can sit in the **wrong place** (right order, but the cut-off lets in too many or too few). The plot splits the extra misses into those two parts for each model, averaged over the six cross cells.
#
# **Technical.** `ranking_loss = miss_oracle(B) - miss(A home)`; `threshold_drift = miss(B at t_b) - miss_oracle(B)`; their sum is the rise in miss rate. Oracle = threshold re-set on the target's own normal test flows (not available in practice). Averages of per-cell values; individual cells can have opposite signs.

# %%
fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.2)); y = np.arange(len(order)); S2 = ZS.loc[order]
ax.barh(y, S2.ranking_loss, color=C_RF, label="ranking loss (model orders flows worse on target)")
ax.barh(y, S2.threshold_drift, left=S2.ranking_loss.clip(lower=0), color=C_RED, label="threshold drift (cut-off in the wrong place)")
ax.set_yticks(y, order); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("mean extra miss rate in the 6 cross cells"); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Where each model's extra misses come from")
plt.tight_layout(); savefig("p3_ranking_vs_drift_by_model")

# %% [markdown]
# **Reading.** `[measured]` For the supervised models the extra misses are almost entirely **ranking loss** (RF 0.84, ExtraTrees 0.81, HistGB 0.85, LogReg 0.50, kNN 0.50), while the **threshold drift is negative** for every model in the zoo (RF -0.09; Naive Bayes 0 because it raises no alerts). Negative drift means the source threshold lets in *more* alarms than the budget allows on the new network, so it misses *fewer* attacks than a correctly re-tuned threshold would. (Among the RF/IF variants of 3.2, only the *contaminated* IF has a positive drift.) A negative drift is not good news, it is the overspend of Part 1 seen from the miss-rate side. For the benign-only models the ranking loss is smaller (IF 0.10, LOF 0.07, OCSVM/PCA 0.27, Mahalanobis 0.23) but the (negative) drift is large (-0.40 to -0.43 for OCSVM, Mahalanobis, PCA). `[inference]` Re-tuning the threshold (the remedy suggested when drift dominates) would not help any supervised model here, because the loss is in the ranking; for benign-only models, re-tuning would *reduce* false alarms and raise misses, moving them toward the oracle miss rates of 0.9-1.0.

# %% [markdown]
# ## 3.2 Does tuning Random Forest or Isolation Forest change the picture?
# **Simple.** The main experiments tuned only the RF leaf size (1, 5 or 20 samples) and used fixed IF settings. A reader may ask whether a smarter setting would fix the transfer problem. We change **one setting at a time** around a base setting and look at the same summary numbers.
#
# **Technical.** RF base: 100 trees, `min_samples_leaf = 5`, `max_features = sqrt`, no depth limit, no class weights. Variants: leaf in {1, 20, 100}; `max_features` in {0.5, 1.0}; `max_depth` in {4, 8}; `class_weight = balanced_subsample`; 30 trees. IF base: 200 trees, 256 samples per tree, all features per split, benign-only. Variants: trees in {50, 400}; samples per tree in {64, 1024, 4096}; `max_features = 0.5`; *contaminated* training (IF fitted on **all** training flows including attacks, as in an unlabelled deployment). Cells are the same six cross cells and three home cells as above.

# %%
RF_VARS = {"rf_base": dict(), "rf_leaf1": dict(min_samples_leaf=1), "rf_leaf20": dict(min_samples_leaf=20), "rf_leaf100": dict(min_samples_leaf=100),
           "rf_maxfeat0.5": dict(max_features=.5), "rf_maxfeat1.0": dict(max_features=1.0), "rf_depth4": dict(max_depth=4), "rf_depth8": dict(max_depth=8),
           "rf_balanced": dict(class_weight="balanced_subsample"), "rf_30trees": dict(n_estimators=30)}
def rf_spec(**kw):
    p = dict(n_estimators=100, min_samples_leaf=5, n_jobs=NJ, random_state=7); p.update(kw)
    return ("supervised", sup(lambda: RandomForestClassifier(**p)))
IF_VARS = {"if_base": dict(), "if_50trees": dict(n_estimators=50), "if_400trees": dict(n_estimators=400), "if_samples64": dict(max_samples=64),
           "if_samples1024": dict(max_samples=1024), "if_samples4096": dict(max_samples=4096), "if_maxfeat0.5": dict(max_features=.5)}
def if_spec(contaminated=False, **kw):
    p = dict(n_estimators=200, max_samples=256); p.update(kw); return ("benign-only", benign("if", contaminated=contaminated, **p))
VSPECS = {k: rf_spec(**v) for k, v in RF_VARS.items()}
VSPECS.update({k: if_spec(**v) for k, v in IF_VARS.items()}); VSPECS["if_contaminated"] = if_spec(contaminated=True)
VZ = run_all(VSPECS); VZ.to_csv(RES / "p3_rf_if_variants_cells.csv", index=False)
VS = zoo_summary(VZ); VS.to_csv(RES / "p3_rf_if_variants_summary.csv")
vorder = [k for k in VSPECS]
display(VS.loc[vorder, ["family", "home_miss", "cross_miss", "rise", "median_budget_use", "ranking_loss", "threshold_drift", "cross_miss_oracle", "home_auc", "cross_auc"]].round(3))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
for ax, fam, nm in zip(axes, ("supervised", "benign-only"), ("Random Forest settings", "Isolation Forest settings")):
    z = VS[VS.family == fam].loc[[k for k in vorder if k in VS.index and VS.loc[k, "family"] == fam]]; y = np.arange(len(z))
    ax.barh(y - .2, z.home_miss, .4, color=C_GREEN, label="miss rate at home"); ax.barh(y + .2, z.cross_miss, .4, color=C_RED, label="miss rate on other networks (mean of 6 cells)")
    ax.set_yticks(y, z.index, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_title(nm); ax.set_xlabel("miss rate at 1% alert budget")
axes[0].legend(fontsize=7, loc="lower right"); plt.tight_layout(); savefig("p3_rf_if_variants")

# %% [markdown]
# **Reading.** `[measured]` **RF settings.** Across ten RF settings, the miss rate at home is 13-30% and across networks 83-98%; no setting brings the cross-network miss rate below 0.83. Settings change *how much the budget is broken* but not the ranking: a larger leaf lowers the median budget use from 5.2x to 1.3-1.5x (`leaf20`, `leaf100`) with the cross miss rate unchanged (0.87); class-balanced trees keep the budget (0.9x) but miss 98% across networks; `max_features = 1.0` is worst (7.6x, cross AUC 0.33). A shallow forest (depth 4) shows the smallest "rise" (0.57), only because it already misses 30% at home. The ranking loss stays between 0.69 and 0.86 in every setting. **IF settings.** Cross-network AUC is almost constant (0.745-0.765) while the home miss rate swings from 69% to 97% and the budget use from 2.9x to 15.6x: more samples per tree (1024, 4096) lowers the cross miss rate (0.68, 0.59) but only by overspending (12.6x, 15.6x); 64 samples per tree and contaminated training make the home detector much worse (miss 93% and 97%). `[inference]` Tuning moves a model along the same trade-off (more alarms, fewer misses) without changing the underlying ranking quality across networks, so the fix is not in these hyper-parameters; the diagnostic 100-tree forests, one seed and one sample do not allow differences below about the seed range (Part 2.1) to be read as real.

# %% [markdown]
# ## 3.3 All models on one map
# **Simple.** Every model gets a dot: horizontal = how many attacks it misses on its *own* network, vertical = how many it misses on *other* networks (threshold set at home). A model near the diagonal transfers as well as it works at home. Dots well above the diagonal pay a price when moved.
#
# **Technical.** Mean over the three home cells and over the six cross cells, b = 1%, seed 221, diagnostic models (Section 3.1 and 3.2 combined). Marker = family. The dashed line is `cross = home`.

# %%
ALL = pd.concat([ZS, VS.drop(index=[i for i in VS.index if i in ZS.index])]); ALL.to_csv(RES / "p3_all_models_summary.csv")
fig, ax = plt.subplots(figsize=(6.4, 5.4))
for fam, col, mk in (("supervised", C_RF, "o"), ("benign-only", C_IF, "s")):
    z = ALL[ALL.family == fam]; ax.scatter(z.home_miss, z.cross_miss, color=col, marker=mk, s=40, alpha=.85, label=fam)
for nm in ZS.index: ax.annotate(nm, (ALL.loc[nm, "home_miss"], ALL.loc[nm, "cross_miss"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlim(-.02, 1.02); ax.set_ylim(-.02, 1.02); ax.set_xlabel("miss rate on the source's own network"); ax.set_ylabel("miss rate on the other networks (mean of 6 cells)")
ax.set_title("Home vs other-network miss rate (b = 1%, diagnostic models)"); ax.legend(); plt.tight_layout(); savefig("p3_home_vs_cross_map")

# %% [markdown]
# **Reading.** `[measured]` The supervised tree models (RF, ExtraTrees, HistGB, with their variants) sit in the upper-left corner: they miss 13-30% at home and 83-98% across networks, far above the diagonal. The benign-only models sit near or *below* the diagonal (OCSVM, Mahalanobis, PCA, LOF, IF with 1024-4096 samples): their cross-network miss rate is no higher than at home, but they start from a home miss rate of 69-80% and, as Section 3.1 showed, get there by overspending the budget (12-23x; LOF 44x). Naive Bayes is at (1.0, 1.0) because it raises no alert. `[inference]` No point lies in the region that a deployable detector needs: low miss rate at home *and* a low miss rate elsewhere *with* the budget kept.
