# %% [markdown]
# # Does an Alert Budget Survive a New Network?
# ## Experiments and exploration notebook
# *Companion to the paper "Does an Alert Budget Survive a New Network? Cost-Aware Cross-Network Evaluation of Random Forest and Isolation Forest on NetFlow Data" (King James B. Villasin, AI 221 Classical ML).*
#
# **What this notebook does, in plain words.** An intrusion detector gives every network "flow" (a one-line summary of a conversation between two computers) a suspicion score, and raises an alarm when the score passes a *threshold*. A security team can only afford so many false alarms, so the threshold is usually set to a **budget**: "at most 1% of normal flows may raise an alarm". The paper asks: *if the threshold is set on one network and the detector is then moved, unchanged, to another network, is the budget still respected, and is it still worth its cost?*
#
# **Technically.** We train a supervised Random Forest (RF) and an unsupervised Isolation Forest (IF) on one of three public NetFlow-v2 datasets (A), fix thresholds on A's validation split, and apply them unchanged to the test split of another dataset (B). Measures: miss rate and realised false-positive rate (FPR) at a fixed FPR budget (AB1-AB3), and normalised expected cost with regret (C1-C3), with bootstrap confidence intervals.
#
# ### How the notebook is organised
# | Part | Content | Compute |
# |---|---|---|
# | **1** | **Required experiments**: cleaning, split, models, AB1-AB3, C1-C3, bootstrap CIs | scores re-trained if missing (2.5 h, once), everything else re-derived and checked against the paper run |
# | **2** | *Why* did the main results come out this way? (score shift, protocol mix, domain shift, ranking inversion, attack families, seed noise) | live + saved diagnostics |
# | **3** | **Other classical models** and **hyper-parameter variants** (as used in the related-literature papers) | live (seed 221, subsampled) |
# | **4** | **Other angles** on the research question: other budgets and priors, how much target data fixes the threshold, pooled training, few-shot retraining, input normalisation, seed stability | live |
# | **5** | Summary of what the exploration adds | - |
#
# ### Reading conventions
# * **Source / target.** `CSE->ToN` = trained and thresholded on CSE-CIC-IDS2018, tested on ToN-IoT. Network codes: `CSE` = NF-CSE-CIC-IDS2018-v2, `ToN` = NF-ToN-IoT-v2, `UNSW` = NF-UNSW-NB15-v2.
# * **Rates are fractions** (0.134 = 13.4%). *Miss rate* = share of attacks that raise no alarm (FNR). *FPR* = share of normal flows that raise an alarm. *Budget use* = realised FPR / budget (1x = kept, 30x = thirty times too many false alarms, 0x = detector silent).
# * **Reproducibility.** Seeds 221-225 everywhere; heavy results are cached as CSV in `results/` (delete a file to recompute it). All numbers in the paper come from Part 1 and `results/`. See the next box for running it offline.
# * **Honesty tags.** `[measured]` = read off a computation here; `[inference]` = plausible reading not proven by a test here.

# %% [markdown]
# ### Run it yourself, offline, with the same results
# * **Needs only** the cleaned data (`data_clean/*.parquet`, 21 files) and the folder `notebook/` next to it. No internet, no accounts, no downloads: the notebook never makes a network call.
# * **Install once** (with internet): `pip install -r notebook/requirements.txt` (standard PyPI packages: numpy, pandas, scikit-learn, numba, matplotlib, pyarrow, scipy, jupyter). Use these pinned versions for bit-for-bit scores; the cell below warns if yours differ.
# * **Run all cells.** Where the folder structure is different, set the environment variable `MINIPROJECT_DIR` to the Mini-project folder before starting Jupyter. Paths are built with `pathlib`, so Windows, macOS and Linux all work.
# * **Same results.** Every random step has a fixed seed (splits, forests, bootstrap draws, subsamples), and each verification step compares the new numbers with the ones in the paper (`reference/`) and stops with an error if they differ.
# * **How long.** First run: about **2.5-3 hours** on 4 cores, almost all of it training the 15 model sets once (resumable; scores are cached in `cache/scores/`, ~1 GB disk, 16 GB RAM recommended). **If the shipped `cache/metrics_cache/` (1.1 GB) is present, this training is skipped** and the full run takes about 10 minutes (Parts 1-4 together). Later runs: about 20-30 minutes, because cached scores and CSVs are reused. To start from scratch delete `cache/` and `results/`.

# %%
import os, sys, json, glob, time, warnings, math, itertools, inspect
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg") if os.environ.get("NB_BATCH") else None
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", lambda v: f"{v:,.4g}")

# ---- folders: nothing is hard-coded to one computer ------------------------------------------------------------------
# ROOT = the Mini-project folder (the one that contains data_clean/). Found automatically by walking up from the notebook's
# folder; set the environment variable MINIPROJECT_DIR if you keep the data elsewhere.
def _find_root():
    cwd = Path.cwd().resolve(); cands = ([Path(os.environ["MINIPROJECT_DIR"])] if os.environ.get("MINIPROJECT_DIR") else []) + [cwd, *cwd.parents]
    for c in cands:
        if (c / "data_clean").is_dir() or any(c.glob("*__clean_part-*.parquet")): return c
    raise FileNotFoundError("Cannot find the cleaned data. Put this notebook inside the Mini-project folder, or set MINIPROJECT_DIR.")
ROOT = _find_root()
DATA = ROOT / "data_clean" if (ROOT / "data_clean").is_dir() else ROOT          # *__clean_part-*.parquet files
NB   = next(p for p in [Path.cwd(), ROOT / "notebook", Path.cwd() / "notebook"] if (p / "pipeline" / "prep.py").exists())
REF  = NB / "reference"                       # shipped with the notebook: earlier outputs used only for CHECKING (CI arrays, tables)
CACHE = NB / "cache"                          # everything the notebook computes and can recompute: splits, scores, metric caches
RES, FIG = NB / "results", NB / "figures"     # exported results (CSV/JSON) and figures
for d in (CACHE / "splits", CACHE / "scores", CACHE / "metrics_cache", RES, FIG): d.mkdir(parents=True, exist_ok=True)
# Scores of the earlier pipeline are used if they happen to be next to the data (ROOT/results/scores); otherwise they are re-trained here.
os.environ.update(AB_DATA=str(DATA), AB_SPLITS=str(CACHE / "splits"), AB_OUT=str(RES / "replication"), METRICS_CACHE=str(CACHE / "metrics_cache"),
                  AB_SCORES=os.pathsep.join([str(CACHE / "scores")] + ([str(ROOT / "results" / "scores")] if (ROOT / "results" / "scores").is_dir() else [])))
sys.path.insert(0, str(NB / "pipeline"))
import common, prep, train_scores                         # modules in notebook/pipeline/
from common import SRCS, SEEDS, CS, BUDGETS, DS as DSN, load_cache

import sklearn, numba
from sklearn.ensemble import RandomForestClassifier
VERSIONS = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, numba=numba.__version__, matplotlib=matplotlib.__version__)
PINNED = dict(numpy="2.5.3", pandas="3.0.5", sklearn="1.9.1", numba="0.68.1")
print("versions:", VERSIONS); print("ROOT =", ROOT); print("DATA =", DATA); print("NB   =", NB)
for k, v in PINNED.items():
    if VERSIONS[k] != v: print(f"WARNING: {k} {VERSIONS[k]} differs from the version used for the paper ({v}); see requirements.txt. Tree-based scores can change slightly with other versions.")

# consistent look: RF blue, IF orange; colour-blind safe
C_RF, C_IF, C_GREY, C_RED, C_GREEN = "#1f5fa8", "#e08a1e", "#8a8f98", "#c0392b", "#2e8b57"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False})
def savefig(name):
    plt.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight"); plt.show()
NAMES = {"CSE": "CSE-CIC-IDS2018", "ToN": "ToN-IoT", "UNSW": "UNSW-NB15"}
PAIRS = [(a, b) for a in SRCS for b in SRCS if a != b]          # six cross directions
def cached_csv(name, fn, force=False, where=None):
    """Run fn() once, store as results/<name>.csv (or in `where`); later runs just load it (delete the file to recompute)."""
    f = (where or RES) / f"{name}.csv"
    if f.exists() and not force:
        print(f"[cache] loaded {f.name}"); return pd.read_csv(f)
    t0 = time.time(); df = fn(); df.to_csv(f, index=False); print(f"[computed] {f.name} in {time.time()-t0:.0f}s"); return df

# %% [markdown]
# ---
# # PART 1: The required experiments
# This part reproduces the experiment of the proposal end to end. Steps 1.1-1.3 build the data, splits and model scores. Steps 1.4-1.9 turn scores into the proposal's measures. The expensive steps (training 15 forests-of-forests on up to 1M flows, 27 000 bootstrap sweeps) were run once by the earlier pipeline; here they are **re-derived or re-run on a verified subset** so that every number can be traced.
#
# ## 1.1 Data and cleaning
# **Simple.** Three public data sets describe network traffic recorded in three different labs; each row is a *flow* with 43 numbers (bytes, packets, durations, TCP flags...) and a label *benign* or *attack*. Raw files contain shortcuts and errors that would flatter any model, so they are cleaned before anything else.
#
# **Technical.** NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2 and NF-UNSW-NB15-v2 [Sarhan 2022] share the NetFlow-v2 schema. Cleaning (function below, source in `pipeline/make_clean.py`), applied *before* any split:
# 1. drop IP addresses, ports and TTLs (identify the lab setup, not the behaviour);
# 2. `FLOW_DURATION_MILLISECONDS >= 4,294,000` is a 32-bit overflow, set to missing;
# 3. ToN-IoT only: drop all `mitm` rows and `xss` rows on DNS (label errors, Raskovalov 2022);
# 4. exact de-duplication on the 37 remaining features; drop any vector carrying both labels.
# Capping at 1e12, `log1p` of byte/throughput columns and median filling of duration are done **per model, with source-train statistics only** (`prep.prep`).

# %%
print(inspect.getsource(prep.prep))
manifest = json.load(open(REF / "manifest.json", encoding="utf-8"))
RAW_SHARE = {"ToN": .6399, "CSE": .1195, "UNSW": .0398}       # attack shares quoted for the raw data in the paper
LAB = {k: prep.labels(DSN[k]) for k in SRCS}          # only the two label columns are read here (light on memory)
rows = []
for k in SRCS:
    m = manifest[DSN[k]]; y = LAB[k].Label.values
    rows.append(dict(network=k, raw_rows=m["rows_raw"], after_drop_rule=m["rows_after_drop_rule"], conflicting_vectors=m["conflicting_vectors_dropped"],
                     clean_rows=len(y), kept_pct=100*len(y)/m["rows_raw"], attack_share_raw=RAW_SHARE[k], attack_share_clean=y.mean()))
CLEAN = pd.DataFrame(rows).set_index("network"); display(CLEAN)
assert all(CLEAN.clean_rows == [manifest[DSN[k]]["rows_clean"] for k in SRCS])
CLEAN.to_csv(RES / "p1_cleaning_summary.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
x = np.arange(3); w = .38
ax[0].bar(x - w/2, CLEAN.raw_rows/1e6, w, color=C_GREY, label="raw"); ax[0].bar(x + w/2, CLEAN.clean_rows/1e6, w, color=C_RF, label="after cleaning")
ax[0].set_xticks(x, SRCS); ax[0].set_ylabel("flows (millions)"); ax[0].set_title("Cleaning removes 53-90% of rows (mostly duplicates)"); ax[0].legend()
ax[1].bar(x - w/2, 100*CLEAN.attack_share_raw, w, color=C_GREY); ax[1].bar(x + w/2, 100*CLEAN.attack_share_clean, w, color=C_RED)
ax[1].set_xticks(x, SRCS); ax[1].set_ylabel("attack share (%)"); ax[1].set_title("...and changes each network's attack share")
plt.tight_layout(); savefig("p1_cleaning")

# %% [markdown]
# **Reading the figure.** Duplicates are not evenly spread over normal and attack flows (floods of identical packets are mostly attacks), so cleaning moves the attack share: CSE falls from 12% to 6%, UNSW rises from 4% to 16%, ToN stays near 64%. All later results use the **cleaned** shares. `[measured]`
#
# ## 1.2 Stratified 60/20/20 splits, five seeds
# **Simple.** Each network is cut into three non-overlapping parts: 60% to teach the model (train), 20% to choose its alarm threshold (validation), and 20% to judge it (test). Cuts keep the attack share the same in every part. Repeating with five different random cuts (seeds 221-225) shows how much results wobble.
#
# **Technical.** `train_test_split(stratify=Label, random_state=seed)` twice; the training part is capped at 1M flows by a second stratified draw (only ToN, 1.02M, and CSE, 5.3M, need it). Validation and test are never capped. All 15 splits are regenerated from the labels alone and checked, by SHA-256 fingerprint, against the indices used for the paper (`reference/splits_sha256.json`); then every split is tabulated.

# %%
import hashlib
SHA = json.load(open(REF / "splits_sha256.json", encoding="utf-8"))      # fingerprints of the split indices used for the paper
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
print(inspect.getsource(prep.make_split))
chk_rows = []
for k in SRCS:
    y = LAB[k].Label.values
    for s_ in SEEDS:
        mine = prep.make_split(y, s_)                                    # regenerated from the labels only
        f = CACHE / "splits" / f"{DSN[k]}__seed{s_}.npz"
        if not f.exists(): np.savez_compressed(f, train=mine[0], val=mine[1], test=mine[2])       # cached for the model steps
        ref = SHA[f"{DSN[k]}__seed{s_}.npz"]
        chk_rows.append(dict(network=k, seed=s_, same_as_paper=all(sha(a) == ref[n] for a, n in zip(mine, ("train", "val", "test")))))
CHK = pd.DataFrame(chk_rows); display(CHK.pivot(index="network", columns="seed", values="same_as_paper"))
assert CHK.same_as_paper.all(), "split indices differ from the paper's: check the clean parquet files and package versions"
print("All 15 splits (3 networks x 5 seeds) regenerated bit-identically.")
sp = []
for k in SRCS:
    z = prep.split(DSN[k], 221); y = LAB[k].Label.values
    for part, i in zip(("train", "val", "test"), z):
        sp.append(dict(network=k, split=part, flows=len(i), benign=int((y[i] == 0).sum()), attacks=int(y[i].sum()), attack_share=y[i].mean()))
SPLIT = pd.DataFrame(sp); display(SPLIT.pivot(index="network", columns="split", values=["flows", "benign"]))
nben = SPLIT[SPLIT.split == "val"].set_index("network").benign
chk = pd.DataFrame({"benign val flows": nben, "above t at b=1%": (nben*.01).round(), "above t at b=0.1%": (nben*.001).round(),
                    "rel. error of 0.1% budget ~1/sqrt(k)": 1/np.sqrt(nben*.001)})
print("\nIs the benign validation set big enough to pin down a 0.1% budget? (k = benign flows allowed above the threshold)"); display(chk)
SPLIT.to_csv(RES / "p1_splits_seed221.csv", index=False)

# %% [markdown]
# **Check of the 0.1% budget.** A budget of 0.1% means the threshold is the 99.9th percentile of benign validation scores, set by only *k* flows. Its relative sampling error is about 1/sqrt(k): small for CSE (k = 1,661, 2.5%), acceptable for ToN (121, 9%), and weak for UNSW (40, 16%). The 1% budget is therefore the main setting and 0.1% is reported with that caveat. `[measured]`
#
# ## 1.3 Models and scores
# **Simple.** *Random Forest (RF)*: a crowd of 300 decision trees that learn from labelled normal/attack flows; a flow's score is the share of trees voting "attack". *Isolation Forest (IF)*: 200 random trees trained **only on normal flows**; unusual flows are easier to isolate (fewer questions) and get higher scores. It never sees an attack label.
#
# **Technical.** RF: 300 trees, `min_samples_leaf` tuned over {1, 5, 20} by validation miss rate at 1% FPR (the only tuned parameter), score = `predict_proba[:,1]`. Three extra RFs with class weight {0:1, 1:c}, c in {10, 100, 1000} are needed for cost strategy A. IF: 200 trees, 256 samples per tree, trained on benign training flows, score = `-score_samples` (higher = more anomalous); its built-in contamination threshold is **not** used. All preprocessing statistics (duration median) come from the source training split.
#
# The training code is `pipeline/train_scores.py` (printed below), the exact code of the earlier pipeline. Training all 15 (source, seed) units takes about **2.5 hours on 4 cores** (ToN and CSE ~15 min per seed, UNSW ~2 min), so the notebook does it **only for units whose score file is missing** (step 1.4). Here we re-train **UNSW seed 221 live** (about 2 minutes) and compare with the earlier run, to show that a fresh run on this machine gives the same scores.
#
# **Determinism.** Every random choice is seeded: the splits (`random_state=seed`), the forests (`random_state=seed`), and the isolation forest (`random_state=seed`). Preprocessing statistics come from the training split. With the pinned package versions the scores are reproduced; across different library versions or CPU counts tiny float differences (about 1e-7) can appear in the forests' vote sums, which is why the checks below use a tolerance.

# %%
print(inspect.getsource(train_scores.train_and_score))
t0 = time.time()
live, live_meta, live_ix, live_y = train_scores.train_and_score("UNSW", 221, log=lambda m: print(m, flush=True))
print(f"re-trained UNSW seed 221 in {time.time()-t0:.0f}s; chosen min_samples_leaf = {live_meta['leaf']}; validation miss at 1% FPR by leaf: "
      + ", ".join(f"{k}: {v:.3f}" for k, v in live_meta["val_miss_at_1pct_fpr"].items()))
if common.score_file("UNSW", 221) is None:                       # fill the cache so that step 1.4 does not train this unit again
    train_scores.write_scores(CACHE / "scores" / "src=UNSW" / "scores_seed221.parquet", 221, live, live_ix, live_y)

# %%
from sklearn.metrics import roc_auc_score
FP = pd.read_csv(REF / "score_fingerprints.csv"); FP["column"] = FP.column.str.replace("score_", "")
rows = []
older = [d for d in common.SCORE_DIRS if Path(d) != CACHE / "scores"]                  # earlier pipeline's score files, if present on this PC
for (split, ds), sc_ in live.items():
    ref_df = None
    for d in older:
        f = Path(d) / "src=UNSW" / "seed=221.parquet"
        if f.exists():
            t = pd.read_parquet(f).rename(columns=lambda c: c.replace("_cw", "_w")); ref_df = t[(t.dataset == DSN[ds]) & (t.split == split)].set_index("row_idx").loc[live_ix[(split, ds)]]
    for name, v in sc_.items():
        fp = FP[(FP.source == "UNSW") & (FP.seed == 221) & (FP.split == split) & (FP.dataset == DSN[ds]) & (FP.column == name)].iloc[0]
        r = dict(split=split, network=ds, score=name, n=len(v), auc_live=float(roc_auc_score(live_y[(split, ds)], v)), auc_paper=fp.auc,
                 auc_diff=abs(roc_auc_score(live_y[(split, ds)], v) - fp.auc), mean_diff=abs(float(v.mean()) - fp["mean"]))
        if ref_df is not None:
            diff = np.abs(v - ref_df["score_" + name].values); r.update(max_abs_diff_vs_stored=diff.max(), share_identical=(diff == 0).mean())
        rows.append(r)
REPRO = pd.DataFrame(rows); display(REPRO.round(7))
REPRO.to_csv(RES / "p1_retrain_check_unsw221.csv", index=False)
print("Max |AUC live - AUC paper| over all", len(REPRO), "score vectors:", REPRO.auc_diff.max())
assert REPRO.auc_diff.max() < 1e-4 and REPRO.mean_diff.max() < 1e-4

# %% [markdown]
# **Result.** The live retraining reproduces the earlier scores `[measured]`: AUC and mean score agree with the paper run to the digits shown (and, where the earlier score files are present, element by element, see `share_identical`). Differences below 1e-6 are float rounding in the parallel tree sum.
#
# ## 1.4 Score tables for all 15 units
# `common.load_cache` reads each (source, seed) score table once and keeps the source's validation split and the test split of all three networks, sorted by row index so that the same flow is compared across models. **Missing score files are trained here** (resumable: finished units are skipped on the next run). Every unit is then checked against the AUC/mean fingerprints of the paper run (`reference/score_fingerprints.csv`).

# %%
# a unit is "available" if its score table OR its compact metrics cache (cache/metrics_cache/<src>_<seed>.npz, shipped, holds everything the later steps use) exists
missing = [(a, s_) for a in SRCS for s_ in SEEDS if common.score_file(a, s_) is None and not (CACHE / "metrics_cache" / f"{a}_{s_}.npz").exists()]
print(f"{15 - len(missing)} of 15 score tables found; {len(missing)} to train" + (" (about 2.5 h in total on 4 cores; you can stop and re-run, finished units are kept)" if len(missing) > 4 else ""))
for a, s_ in missing:
    print(f"--- training source={a} seed={s_}", flush=True); t0 = time.time()
    train_scores.make_all(a, s_, CACHE / "scores", log=lambda m: print(m, flush=True)); print(f"    done in {time.time()-t0:.0f}s")
# %%
t0 = time.time()
SC = {(a, s): load_cache(a, s) for a in SRCS for s in SEEDS}
print(f"loaded {len(SC)} (source, seed) units in {time.time()-t0:.0f}s")
def sc(a, s, split, d, col): return SC[(a, s)][f"{split}_{d}_{col}"]
def yy(a, s, split, d): return SC[(a, s)][f"{split}_{d}_y"].astype(np.int8)
COL = {"rf": "score_rf", "if": "score_if"}
print("example: ToN->UNSW seed 221, #target test flows:", len(yy("ToN", 221, "test", "UNSW")))
# fingerprint check of all 15 units (AUC of every score vector on every test split vs. the paper run)
t0 = time.time(); rows = []
for (a_, s_), d_ in SC.items():
    for tg in SRCS:
        for col in common.COLS:
            fp = FP[(FP.source == a_) & (FP.seed == s_) & (FP.split == "test") & (FP.dataset == DSN[tg]) & (FP.column == col.replace("score_", ""))].iloc[0]
            v = d_[f"test_{tg}_{col}"]; rows.append(dict(source=a_, seed=s_, target=tg, score=col, auc_diff=abs(roc_auc_score(d_[f"test_{tg}_y"], v) - fp.auc)))
FPCHK = pd.DataFrame(rows)
print(f"fingerprint check of {len(FPCHK)} score vectors in {time.time()-t0:.0f}s: max |AUC - AUC of paper run| = {FPCHK.auc_diff.max():.2e}")
assert FPCHK.auc_diff.max() < 1e-4, "scores differ from the paper run; check package versions (requirements.txt) and the clean data"

# %% [markdown]
# ## 1.5 Alert-budget questions (AB1-AB3)
# **Simple.** Take a detector tuned on network A so that it raises false alarms on 1% of A's normal flows. Move it to network B *without touching the dial*. Three questions: **AB1** does it still catch as many attacks? **AB2** is it still within the 1% false-alarm budget? **AB3** is the damage the same moving A->B as B->A?
#
# **Technical.** For source A, model m, budget b:
# * Budget threshold `t_b` = the smallest benign-validation score such that at most floor(b·n) benign validation flows score above it (ties are resolved *inside* the budget). Alert iff score > t.
# * AB1: `miss_rate` = FNR on B-test at `t_b`; compared with A's own test (`miss_rate_src_own`). The rise is split with the **oracle threshold** t* (the smallest threshold that meets the budget *on B*):
#   `ranking_loss = FNR_B(t*) - FNR_A(t_b)` (even a perfect re-tune cannot recover it; needs retraining) and `threshold_drift = FNR_B(t_b) - FNR_B(t*)` (recoverable by re-tuning). They add up to the rise. Drift is *negative* when `t_b` overspends B's budget (extra attacks are caught by breaking the promise).
# * AB2: `fpr_over_budget = FPR_B(t_b) / b` and alerts per million benign flows. **AB1 is never reported without AB2.**
# * AB3: the A->B value minus the B->A value, on the same bootstrap resamples (paired).
#
# Point estimates below are recomputed from scratch from the stored scores for all 5 seeds and checked against the earlier pipeline output.

# %%
def budget_threshold(sb, b):
    """sb: benign scores. Smallest observed t with #(sb > t) <= floor(b*n) (ties stay inside the budget)."""
    sb = np.sort(sb); n = len(sb); m = int(np.floor(b * n + 1e-9)); return float(sb[n - 1 - m])
def fnr_fpr(s, y, t):
    return float((s[y == 1] <= t).mean()), float((s[y == 0] > t).mean())
def ab_point(A, B, m, b, seed):
    col = COL[m]
    t = budget_threshold(sc(A, seed, "val", A, col)[yy(A, seed, "val", A) == 0], b)             # from source validation only
    sB, yB = sc(A, seed, "test", B, col), yy(A, seed, "test", B)
    sA, yA = sc(A, seed, "test", A, col), yy(A, seed, "test", A)
    fnr_T, fpr_T = fnr_fpr(sB, yB, t); fnr_S, fpr_S = fnr_fpr(sA, yA, t)
    t_star = budget_threshold(sB[yB == 0], b); fnr_O, fpr_O = fnr_fpr(sB, yB, t_star)       # oracle threshold on the target
    return dict(source=A, target=B, model=m, budget=b, seed=seed, t_b=t, miss_rate=fnr_T, miss_rate_src_own=fnr_S, oracle_miss_rate=fnr_O,
                fpr=fpr_T, oracle_fpr=fpr_O, fpr_over_budget=fpr_T / b, alerts_per_million_benign=fpr_T * 1e6,
                rise=fnr_T - fnr_S, ranking_loss=fnr_O - fnr_S, threshold_drift=fnr_T - fnr_O)
t0 = time.time()
AB = pd.DataFrame([ab_point(A, B, m, b, s) for A in SRCS for B in SRCS for m in ("rf", "if") for b in (.01, .001) for s in SEEDS])
print(f"AB point estimates: {len(AB)} rows in {time.time()-t0:.0f}s")
MEASURES = ["miss_rate", "miss_rate_src_own", "oracle_miss_rate", "fpr", "oracle_fpr", "fpr_over_budget", "alerts_per_million_benign", "rise", "ranking_loss", "threshold_drift"]
ABM = AB.groupby(["source", "target", "model", "budget"])[MEASURES].mean().reset_index()
AB_SD = AB.groupby(["source", "target", "model", "budget"])[MEASURES].std().reset_index()
AB_RNG = AB.groupby(["source", "target", "model", "budget"])[MEASURES].agg(["min", "max"])
# --- verify against the earlier pipeline's aggregated file (point estimates must agree) ---
saved_ab = pd.read_csv(REF / "metrics/ab1_ab2_cells.csv")
long = ABM.melt(id_vars=["source", "target", "model", "budget"], var_name="measure", value_name="mine")
cmp = long.merge(saved_ab[["source", "target", "model", "budget", "measure", "est"]], on=["source", "target", "model", "budget", "measure"])
cmp["abs_diff"] = (cmp.mine - cmp.est).abs()
cmp["rel_diff"] = cmp.abs_diff / np.maximum(cmp.est.abs(), 1e-12)
# the stored file was rounded to ~7 significant digits, so allow differences at that level
print(f"compared {len(cmp)} cells with saved ab1_ab2_cells.csv: max |diff| = {cmp.abs_diff.max():.2e}, max relative diff (cells > 1e-3) = {cmp[cmp.est.abs() > 1e-3].rel_diff.max():.1e}")
assert np.allclose(cmp.mine, cmp.est, rtol=1e-5, atol=2e-6)

# %%
# ---- headline table: b = 1%, mean over 5 seeds, seed range in brackets ----
def fmt(df_row_mean, lo, hi, pct=False, d=3):
    return f"{df_row_mean:.{d}f} [{lo:.{d}f}-{hi:.{d}f}]"
rows = []
for (A, B) in [(a, b) for a in SRCS for b in SRCS]:
    for m in ("rf", "if"):
        q = AB[(AB.source == A) & (AB.target == B) & (AB.model == m) & (AB.budget == .01)]
        r = {"source": A, "target": B, "model": m.upper()}
        for k in ("miss_rate", "fpr_over_budget", "ranking_loss", "threshold_drift"):
            r[k] = fmt(q[k].mean(), q[k].min(), q[k].max(), d=2 if k == "fpr_over_budget" else 3)
        r["miss_at_home"] = f"{q.miss_rate_src_own.mean():.3f}"; rows.append(r)
HEAD = pd.DataFrame(rows); HEAD["cell"] = np.where(HEAD.source == HEAD.target, "home", "cross")
print("Budget b = 1%.  Mean over 5 seeds [min-max over seeds].  fpr_over_budget: 1 = budget kept.")
display(HEAD[HEAD.cell == "cross"].drop(columns="cell").set_index(["source", "target", "model"]))
HEAD.to_csv(RES / "p1_ab_headline_b1.csv", index=False)
ab_out = ABM.merge(saved_ab[saved_ab.measure == "miss_rate"][["source", "target", "model", "budget", "ci_lo", "ci_hi", "seed_sd"]].rename(columns={"ci_lo": "miss_ci_lo", "ci_hi": "miss_ci_hi", "seed_sd": "miss_seed_sd"}),
                   on=["source", "target", "model", "budget"], how="left")
ab_out.to_csv(RES / "ab1_ab2_point_estimates_by_cell.csv", index=False)

# %%
def grid(df, model, measure, budget=.01):
    q = df[(df.model == model) & (df.budget == budget)].pivot(index="source", columns="target", values=measure)
    return q.loc[SRCS, SRCS]
fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
specs = [("miss_rate", "AB1  miss rate (share of attacks missed)", "viridis_r", (0, 1), "{:.2f}"),
         ("fpr_over_budget", "AB2  budget use (realised FPR / 1%)", "RdBu_r", None, "{:.1f}x"),
         ("ranking_loss", "AB1  ranking loss (needs retraining)", "Blues", (0, 1), "{:.2f}")]
for i, m in enumerate(("rf", "if")):
    for j, (meas, title, cmap, lim, f) in enumerate(specs):
        g = grid(ABM, m, meas); ax = axes[i, j]
        if meas == "fpr_over_budget":
            im = ax.imshow(np.log10(g.values.clip(.05, 100)), cmap=cmap, vmin=-1.3, vmax=1.3)
        else:
            im = ax.imshow(g.values, cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_xticks(range(3), SRCS); ax.set_yticks(range(3), SRCS); ax.grid(False); ax.set_xlabel("test network"); ax.set_ylabel("train network")
        for (r, c), v in np.ndenumerate(g.values): ax.text(c, r, f.format(v), ha="center", va="center", fontsize=9, color="white" if (meas != "fpr_over_budget" and (v > .6 if meas != "ranking_loss" else v > .5)) or (meas == "fpr_over_budget" and (v > 8 or v < .2)) else "black")
        ax.set_title(f"{m.upper()}: {title}", fontsize=9)
plt.tight_layout(); savefig("p1_grids_ab")

# %% [markdown]
# **Reading the grids** (rows = where the model was trained and tuned, columns = where it is tested; the diagonal is the home test). `[measured]`
# * **Miss rate**: at home RF misses 11-13% of attacks at the 1% budget; away from home it misses 39-100%. IF is weak even at home on ToN and UNSW (it misses about 95%+), so it has little to lose.
# * **Budget use**: CSE-trained models spend ~30x (RF) of the budget on ToN and UNSW; ToN->UNSW RF raises *zero* alerts (0x, "within budget" only because it is silent).
# * **Ranking loss** is large (0.78-0.89) for RF in all six directions; see the stacked split next.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=False)
lab = [f"{a}->{b}" for a, b in PAIRS]
for ax, m in zip(axes, ("rf", "if")):
    q = ABM[(ABM.model == m) & (ABM.budget == .01) & (ABM.source != ABM.target)].set_index(["source", "target"]).loc[PAIRS]
    rl, td = q.ranking_loss.values, q.threshold_drift.values
    x = np.arange(6)
    ax.bar(x, rl, color=C_RF, label="ranking loss (retrain)")
    ax.bar(x, td, bottom=np.where(td >= 0, rl, 0), color=C_IF, label="threshold drift (re-tune)")
    ax.plot(x, q.rise.values, "k_", ms=18, mew=2, label="total rise in miss rate")
    ax.axhline(0, color="k", lw=.7); ax.set_xticks(x, lab, rotation=20); ax.set_title(f"{m.upper()}: where does the rise in missed attacks come from? (b = 1%)")
    ax.set_ylabel("rise in miss rate vs. home")
axes[0].legend(loc="upper right", fontsize=8); plt.tight_layout(); savefig("p1_ranking_vs_drift")
print("Ranking loss > |threshold drift| in how many of the 5 seeds, per direction (b=1%)?")
dom = AB[(AB.budget == .01) & (AB.source != AB.target)].assign(rank_dominates=lambda d: d.ranking_loss > d.threshold_drift.abs())
display(dom.groupby(["source", "target", "model"]).rank_dominates.sum().unstack("model").loc[PAIRS])

# %% [markdown]
# **Decision rule from the proposal.** Ranking loss dominant -> retrain; drift dominant -> re-tune the threshold. For **RF, ranking loss is larger than the threshold drift in every direction (seed-averaged; the per-seed counts are in Part 4.7)** `[measured]`: the model sorts the new network's flows in the wrong order, so no threshold helps. For **IF** the split depends on direction; but IF trained on ToN or UNSW misses 95%+ at home, so its ranking loss is capped by `1 - home miss` and "drift dominates" there is largely forced by that ceiling.
#
# ### AB2 in alerts per million benign flows, and the 0.1% budget

# %%
q = ABM[(ABM.source != ABM.target)].set_index(["source", "target"])
tab = pd.concat({f"{m.upper()} b={b:g}": q[(q.model == m) & (q.budget == b)][["fpr_over_budget", "alerts_per_million_benign"]].loc[PAIRS] for m in ("rf", "if") for b in (.01, .001)}, axis=1)
display(tab)
fig, ax = plt.subplots(figsize=(9, 3.4)); x = np.arange(6); w = .2
for k, (m, b, col, hatch) in enumerate([("rf", .01, C_RF, None), ("rf", .001, C_RF, "//"), ("if", .01, C_IF, None), ("if", .001, C_IF, "//")]):
    v = q[(q.model == m) & (q.budget == b)].loc[PAIRS].fpr_over_budget.values
    ax.bar(x + (k - 1.5) * w, np.maximum(v, 1e-2), w, color=col, hatch=hatch, label=f"{m.upper()} b={b:g}", alpha=.9 if hatch is None else .55)
ax.set_yscale("log"); ax.axhline(1, color="k", lw=1, ls="--"); ax.set_xticks(x, lab); ax.set_ylabel("budget use (log; 1x = kept)")
ax.set_title("AB2: false-alarm budget use at b = 1% and 0.1%  (bars at the floor = silent detector)"); ax.legend(ncol=4, fontsize=8)
plt.tight_layout(); savefig("p1_ab2_budget_use")

# %% [markdown]
# ## 1.6 AB3 and paired bootstrap confidence intervals
# **Simple.** A single test sample could be lucky or unlucky. The *bootstrap* re-draws the test flows with replacement 1,000 times, recomputes everything each time and uses the 2.5th-97.5th percentile spread as a 95% interval. For comparisons (RF vs IF; A->B vs B->A) both sides are computed on **the same re-draws**, so the interval is for the *difference*. We call a difference real only if its interval excludes 0.
#
# **Technical.** The thresholds are fixed on source validation (never resampled); on each resample of the target test set, `t*` and the target's best-cost threshold are re-derived. Per (target, seed) a numba kernel (`pipeline/common.py::sweep`) sorts scores once and, for a vector of multinomial weights, returns FNR/FPR at all required thresholds in one pass. Replicate 0 is the full test set. The estimate is the mean over 5 seeds; the interval is the percentile interval of the **seed-averaged** replicate (replicate r of every seed averaged), resamples being independent across seeds.
#
# **Verification here.** (i) We re-run the bootstrap for seed 221 with R = 200 replicates and check it is bit-identical to the first 200 stored replicates. (ii) We rebuild the 5-seed, 1,000-replicate aggregates from the stored per-replicate arrays and check them against the stored CI tables.

# %%
import importlib
import make_thresholds, run_unit
R_LIVE = 200
t0 = time.time()
os.makedirs(RES / "replication", exist_ok=True)
for a in SRCS: make_thresholds.main(a, 221)
for dtg in SRCS: run_unit.main(dtg, 221, R_LIVE)
print(f"live bootstrap (seed 221, R={R_LIVE}) done in {time.time()-t0:.0f}s")
bad = 0; nchk = 0
for dtg in SRCS:
    mine = np.load(RES / f"replication/raw/unit_D={dtg}_seed=221.npz"); ref = np.load(REF / f"metrics/raw/unit_D={dtg}_seed=221.npz")
    for k in mine.files:
        if k in ("pi_T", "n_test", "R"): continue
        nchk += 1; bad += not np.allclose(mine[k][:R_LIVE + 1], ref[k][:R_LIVE + 1], atol=1e-12)
print(f"{nchk} arrays compared against the stored raw bootstrap; mismatches: {bad}")
assert bad == 0

# %%
# (ii) rebuild aggregates (5 seeds x 1000 replicates) from the stored per-replicate arrays
RAW = {(d, s): dict(np.load(REF / f"metrics/raw/unit_D={d}_seed={s}.npz")) for d in SRCS for s in SEEDS}
R = int(RAW[("UNSW", 221)]["R"])
def raw(A, D, m, q): return np.stack([RAW[(D, s)][f"{A}__{m}__{q}"] for s in SEEDS])         # (seeds, R+1[,2])
def summarise(a):                                    # a: (seeds, R+1)
    est = a[:, 0].mean(); lo, hi = np.percentile(a[:, 1:].mean(0), [2.5, 97.5]); return est, lo, hi, a[:, 0].std(ddof=1)
def ab_arrays(A, B, m, bn):
    b = BUDGETS[bn]; T, S, O = raw(A, B, m, f"tb_{bn}"), raw(A, A, m, f"tb_{bn}"), raw(A, B, m, f"orc_{bn}")
    return dict(miss_rate=T[..., 0], rise=T[..., 0] - S[..., 0], ranking_loss=O[..., 0] - S[..., 0], threshold_drift=T[..., 0] - O[..., 0], fpr_over_budget=T[..., 1] / b)
rows = []
for A, B, m, bn in itertools.product(SRCS, SRCS, ("rf", "if"), BUDGETS):
    for k, a in ab_arrays(A, B, m, bn).items():
        e, lo, hi, sd = summarise(a); rows.append(dict(source=A, target=B, model=m, budget=BUDGETS[bn], measure=k, est=e, ci_lo=lo, ci_hi=hi, seed_sd=sd))
BOOT = pd.DataFrame(rows)
chk = BOOT.merge(saved_ab, on=["source", "target", "model", "budget", "measure"], suffixes=("", "_saved"))
print("rebuilt vs stored CI table: max |est diff| %.1e, max |lo diff| %.1e, max |hi diff| %.1e (n=%d cells)" %
      ((chk.est - chk.est_saved).abs().max(), (chk.ci_lo - chk.ci_lo_saved).abs().max(), (chk.ci_hi - chk.ci_hi_saved).abs().max(), len(chk)))
# stored tables were rounded to ~7 significant digits, so compare with a relative tolerance
for a_, b_ in (("est", "est_saved"), ("ci_lo", "ci_lo_saved"), ("ci_hi", "ci_hi_saved")): assert np.allclose(chk[a_], chk[b_], rtol=1e-5, atol=1e-8), a_

# %%
# AB3: A->B minus B->A, paired on the same resamples (A < B alphabetically, as in the stored table)
rows = []
for (A, B), m, bn in itertools.product([("CSE", "ToN"), ("CSE", "UNSW"), ("ToN", "UNSW")], ("rf", "if"), BUDGETS):
    x, y = ab_arrays(A, B, m, bn), ab_arrays(B, A, m, bn)
    for k in ("miss_rate", "rise", "ranking_loss", "threshold_drift", "fpr_over_budget"):
        e, lo, hi, sd = summarise(x[k] - y[k])
        # seeds in which the sign agrees with the mean
        same = int((np.sign(x[k][:, 0] - y[k][:, 0]) == np.sign(e)).sum())
        rows.append(dict(pair=f"{A}->{B} minus {B}->{A}", model=m, budget=BUDGETS[bn], measure=k, est=e, ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0), seeds_same_sign=same))
AB3 = pd.DataFrame(rows)
sv = pd.read_csv(REF / "metrics/ab3_asymmetry.csv"); mm = AB3.merge(sv, on=["pair", "model", "budget", "measure"], suffixes=("", "_s"))
print("AB3 vs stored: max |est diff| = %.1e over %d rows" % ((mm.est - mm.est_s).abs().max(), len(mm)))
AB3.to_csv(RES / "ab3_asymmetry_b1_b01.csv", index=False)
d = AB3[(AB3.budget == .01) & AB3.measure.isin(["miss_rate", "fpr_over_budget"])]
display(d.pivot_table(index=["pair", "measure"], columns="model", values=["est", "seeds_same_sign"]).round(3))
fig, ax = plt.subplots(figsize=(8.5, 3.6)); y0 = 0
for m, col in (("rf", C_RF), ("if", C_IF)):
    z = AB3[(AB3.budget == .01) & (AB3.measure == "fpr_over_budget") & (AB3.model == m)]
    pos = np.arange(3) + (0 if m == "rf" else .28)
    ax.errorbar(z.est, pos, xerr=[z.est - z.ci_lo, z.ci_hi - z.est], fmt="o", color=col, label=m.upper(), capsize=3)
ax.set_yticks(np.arange(3) + .14, [p.split(" minus")[0] + "  minus  reverse" for p in AB3.pair.unique()]); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("difference in budget use (x of budget), A->B minus B->A (95% paired bootstrap CI)"); ax.set_title("AB3: damage is asymmetric, mostly in budget use (b = 1%)"); ax.legend()
plt.tight_layout(); savefig("p1_ab3")

# %% [markdown]
# **AB3 finding.** `[measured]` For the same two networks, one direction overspends and the other does not: RF CSE->ToN uses ~32x its budget but ToN->CSE ~2x. For the RF pairs involving CSE the direction that overspends also *misses fewer attacks* (CSE->ToN 39% vs ToN->CSE 99.6%; CSE->UNSW 87% vs UNSW->CSE 99.9%), and `[inference]` this is largely because the overspent budget lets more flows through. The pattern is not universal: for RF ToN vs UNSW, UNSW->ToN overspends 11x and ToN->UNSW 0x, yet both miss about 100%; for IF the overspending direction (ToN->UNSW 23x) misses 63% vs 98%. Differences are large relative to bootstrap CIs; the seed range is the more honest error bar (Part 2.1).
#
# ### RF vs IF (paired, b = 1%)

# %%
rows = []
for A, B in PAIRS:
    for k in ("miss_rate", "fpr_over_budget", "ranking_loss"):
        a, b_ = ab_arrays(A, B, "rf", "b1")[k], ab_arrays(A, B, "if", "b1")[k]
        e, lo, hi, sd = summarise(a - b_)
        rows.append(dict(direction=f"{A}->{B}", measure=k, rf_minus_if=e, ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0),
                         seeds_rf_lower=int((a[:, 0] < b_[:, 0]).sum())))
RFIF = pd.DataFrame(rows); RFIF.to_csv(RES / "rf_vs_if_paired_b1.csv", index=False)
display(RFIF.pivot(index="direction", columns="measure", values=["rf_minus_if", "excludes_zero", "seeds_rf_lower"]).round(3))

# %% [markdown]
# ## 1.7 Cost questions (C1-C3)
# **Simple.** Missing one attack costs more than one false alarm; the question is how much more. We price a miss at **c = 10, 100 or 1,000 false alarms** and assume attacks are **1% of flows** on every network. *Normalised expected cost* (NEC, 0 = perfect, 1 = every flow wrong) is a weighted average of the two mistakes. Two lazy rules are the yardstick: *alert on everything* and *alert on nothing*; a detector is worth deploying only if it is cheaper than both. *Regret* = the extra cost of the source-chosen threshold compared with the best threshold available on the target.
#
# **Technical.** `NEC(t) = [c·π·FNR(t) + (1-π)·FPR(t)] / [c·π + (1-π)]`, π = 0.01. `alert-all` costs (1-π)/den, `alert-none` costs cπ/den. `regret = NEC_B(t_c) - min_t NEC_B(t)` (minimum over all thresholds of the *same score function* on the target test set, i.e. an oracle). RF strategies:
# * **A** class weight c, cutoff 0.5 (no tuning: the weight is supposed to do it);
# * **B** isotonic-calibrated vote share, prior-shifted from the validation attack share to π (Elkan 2001), alert iff calibrated probability >= 1/(1+c). We use the paper's in-sample version (calibration on all source validation data; this is almost the in-sample NEC minimiser, so B ≈ C by construction) and a held-out half-split variant;
# * **C** data-tuned: the threshold minimising NEC on source validation. **IF** uses C only (no calibration is possible without labels).
#
# Below, strategies are recomputed from scratch for all seeds and compared to the stored result file.

# %%
def roc_arrays(s, y):
    """Thresholds and (FNR, FPR) at every legal cut: alert iff score > t. Index 0 = alert-all (t=-inf)."""
    o = np.argsort(s, kind="stable"); ss, ys = s[o], y[o]; n = len(s)
    cumA = np.concatenate([[0], np.cumsum(ys)]).astype(np.float64); cumB = np.concatenate([[0], np.cumsum(1 - ys)]).astype(np.float64)
    legal = np.ones(n + 1, bool); legal[1:n] = ss[1:] != ss[:-1]
    thr = np.concatenate([[-np.inf], ss]).astype(np.float64)
    return thr[legal], (cumA / cumA[-1])[legal], (1 - cumB / cumB[-1])[legal]
def nec(fnr, fpr, c, pi):
    den = c * pi + 1 - pi; return (c * pi * fnr + (1 - pi) * fpr) / den
def best_cost_threshold(s, y, c, pi):
    thr, fnr, fpr = roc_arrays(s, y); v = nec(fnr, fpr, c, pi); i = int(np.argmin(v)); return float(thr[i]), float(v[i])
from sklearn.isotonic import IsotonicRegression
def cost_point(A, B, seed, c, pi=.01):
    """All strategies for one (source A, target B, seed, c). Returns dict strategy -> (nec, regret, fnr, fpr)."""
    yv = yy(A, seed, "val", A); yT = yy(A, seed, "test", B); out = {}
    ref = {}
    for key in ("rf", "if", f"rf_w{c}"):
        col = {"rf": "score_rf", "if": "score_if"}.get(key, f"score_rf_w{c}")
        _, f1, f2 = roc_arrays(sc(A, seed, "test", B, col), yT); ref[key] = float(nec(f1, f2, c, pi).min())
    def ev(col, t, key):
        fnr, fpr = fnr_fpr(sc(A, seed, "test", B, col), yT, t); v = nec(fnr, fpr, c, pi); out[key] = dict(nec=v, regret=np.nan, fnr=fnr, fpr=fpr)
    # C: data-tuned on source validation
    t, _ = best_cost_threshold(sc(A, seed, "val", A, "score_rf"), yv, c, pi); ev("score_rf", t, "RF-C"); out["RF-C"]["regret"] = out["RF-C"]["nec"] - ref["rf"]
    t, _ = best_cost_threshold(sc(A, seed, "val", A, "score_if"), yv, c, pi); ev("score_if", t, "IF-C"); out["IF-C"]["regret"] = out["IF-C"]["nec"] - ref["if"]
    # A: class-weighted forest, cutoff 0.5
    ev(f"score_rf_w{c}", .5, "RF-A"); out["RF-A"]["regret"] = out["RF-A"]["nec"] - ref[f"rf_w{c}"]
    # B: isotonic calibration of the vote share on source validation (in-sample), prior shift, Elkan cut 1/(1+c)
    sv_ = sc(A, seed, "val", A, "score_rf"); iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(sv_, yv)
    pc = iso.predict(sc(A, seed, "test", B, "score_rf")); pv = yv.mean()
    odds = pc / np.clip(1 - pc, 1e-300, None) * (pi / (1 - pi)) / (pv / (1 - pv)); pp = np.where(pc >= 1, 1., odds / (1 + odds))
    alert = pp >= 1 / (1 + c); fnr = float((~alert[yT == 1]).mean()); fpr = float(alert[yT == 0].mean()); v = nec(fnr, fpr, c, pi)
    out["RF-B"] = dict(nec=v, regret=v - ref["rf"], fnr=fnr, fpr=fpr)
    out["_lazy"] = dict(alert_all=(1 - pi) / (c * pi + 1 - pi), alert_none=c * pi / (c * pi + 1 - pi))
    return out
t0 = time.time(); rows = []
for A, B in itertools.product(SRCS, SRCS):
    for c in CS:
        for s in SEEDS:
            o = cost_point(A, B, s, c); lz = o.pop("_lazy")
            for k, v in o.items(): rows.append(dict(source=A, target=B, c=c, seed=s, strategy=k, **v, **lz))
COST = pd.DataFrame(rows); print(f"cost point estimates: {len(COST)} rows in {time.time()-t0:.0f}s")
COSTM = COST.groupby(["source", "target", "c", "strategy"])[["nec", "regret", "fnr", "fpr", "alert_all", "alert_none"]].mean().reset_index()
sv = pd.read_csv(REF / "metrics/c1_c2_c3_cells.csv"); sv = sv[sv.prior == "main"]
chk = []
for meas in ("nec", "regret"):
    m_ = COSTM.melt(id_vars=["source", "target", "c", "strategy"], value_vars=[meas], var_name="measure", value_name="mine")
    chk.append(m_.merge(sv[sv.measure == meas][["source", "target", "c", "strategy", "measure", "est"]], on=["source", "target", "c", "strategy", "measure"]))
chk = pd.concat(chk); chk["d"] = (chk.mine - chk.est).abs()
print("vs stored c1_c2_c3 (prior main): n=%d, max |diff| nec/regret = %.1e (RF-B here is the in-sample version)" % (len(chk), chk.d.max()))
print(chk.groupby(["strategy", "measure"]).d.max().round(8).to_string())

# %%
# C1: regret of the source-tuned (data-tuned, RF-C) threshold, and whether it beats the lazy rules
q = COSTM[(COSTM.strategy == "RF-C") & (COSTM.source != COSTM.target)].copy()
q["lazy_best"] = np.minimum(q.alert_all, q.alert_none); q["beats_lazy"] = q.nec < q.lazy_best
c1 = q.pivot_table(index=["source", "target"], columns="c", values=["nec", "regret", "beats_lazy"]).loc[PAIRS]
print("C1  RF-C: normalised expected cost, regret vs target-best threshold, and whether it is cheaper than both lazy rules (pi = 1%)")
display(c1.round(3)); c1.to_csv(RES / "c1_rf_regret.csv")
lz = pd.DataFrame({"c": CS, "alert_all": [(.99) / (c*.01+.99) for c in CS], "alert_none": [c*.01/(c*.01+.99) for c in CS]}).set_index("c")
print("lazy rules at pi=1%:"); display(lz.round(3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for ax, c in zip(axes, CS):
    for j, (m, col) in enumerate((("RF-C", C_RF), ("IF-C", C_IF))):
        v = COSTM[(COSTM.strategy == m) & (COSTM.c == c) & (COSTM.source != COSTM.target)].set_index(["source", "target"]).loc[PAIRS].regret.values
        ax.bar(np.arange(6) + (j - .5) * .38, v, .38, color=col, label=m)
    ax.set_xticks(range(6), lab, rotation=25); ax.set_title(f"C1/C3 regret at c = {c} (miss = {c} false alarms)")
axes[0].set_ylabel("regret (extra normalised cost)"); axes[0].legend(); plt.tight_layout(); savefig("p1_c1_regret")

# %% [markdown]
# **Reading C1.** `[measured]` The small regrets at c = 10 and c = 1,000 are **not** good news: at π = 1% the lazy rules are already cheap there (0.09), so the best option on the target is itself close to "alert on nothing/everything" and there is little to regret. The informative setting is **c = 100**, where both lazy rules cost 0.50 and a detector has room to prove itself. There the source-tuned RF threshold adds 0.16-0.31 of regret in the five directions where it fails to beat both lazy rules (CSE->UNSW 0.28, ToN->CSE 0.23, ToN->UNSW 0.29, UNSW->CSE 0.31, UNSW->ToN 0.16); CSE->ToN is the exception (regret 0.04, cost 0.35 vs 0.50).
#
# ### C2: RF strategies A vs B vs C (paired differences, from the stored paired bootstrap)

# %%
cc = pd.read_csv(REF / "metrics/c2_c3_contrasts.csv")
sel = cc[(cc.prior == "main") & (cc.measure == "nec") & (cc.family == "c2") & (cc.source != cc.target) &
         cc.contrast.isin(["RF-B-insample minus RF-A", "RF-C minus RF-A", "RF-B-heldout minus RF-A", "RF-C minus RF-B-insample"])]
t = sel.assign(cell=sel.source + "->" + sel.target).pivot_table(index=["contrast", "c"], columns="cell", values="est")[[f"{a}->{b}" for a, b in PAIRS]]
print("Difference in NEC (negative = first strategy cheaper), mean over seeds; * = 95% paired CI excludes 0 in the stored table")
display(t.round(3))
ex = sel.assign(cell=sel.source + "->" + sel.target).pivot_table(index=["contrast", "c"], columns="cell", values="excludes_zero", aggfunc="first")
print("share of the 6 directions in which the CI excludes 0:"); display(ex.mean(axis=1).unstack("c"))

# %% [markdown]
# **Reading C2.** `[measured]` Strategy A (class weight, fixed 0.5 cutoff) is cheaper than B/C in two of six directions at c = 100 (CSE->UNSW by 0.11, UNSW->CSE by 0.06), practically tied in ToN->UNSW, and dearer in the other three (by 0.06 to 0.13); the sign changes with the direction, `[inference]` plausibly because a vote-share cutoff of 0.5 does not translate into the cost-optimal operating point when the target's score distribution differs. B (calibrate + Elkan cut) and C (tune on validation) are nearly the same *by construction* when both use the same validation data (B-in-sample is almost the in-sample optimum). The held-out B, which splits validation in half, shows whether calibration generalises; it does not beat the simple data-tuned threshold. `[inference: the paper should state that B is not an independent replication of C]`
#
# ### C3: IF vs RF with the same data-tuned strategy

# %%
c3 = cc[(cc.prior == "main") & (cc.measure == "nec") & (cc.contrast == "IF-C minus RF-C") & (cc.source != cc.target)].copy()
c3["cell"] = c3.source + "->" + c3.target
display(c3.pivot_table(index="c", columns="cell", values=["est", "excludes_zero"], aggfunc="first")[[("est", f"{a}->{b}") for a, b in PAIRS]].round(3))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
for ax, c in zip(axes, CS):
    z = c3[c3.c == c].set_index("cell").loc[[f"{a}->{b}" for a, b in PAIRS]]
    ax.errorbar(z.est, np.arange(6), xerr=[z.est - z.ci_lo, z.ci_hi - z.est], fmt="o", color="k", capsize=3)
    ax.axvline(0, color=C_GREY, lw=1); ax.set_yticks(range(6), z.index); ax.set_title(f"IF-C minus RF-C, c={c}"); ax.invert_yaxis()
axes[1].set_xlabel("difference in normalised cost (negative = IF cheaper), 95% paired CI"); plt.tight_layout(); savefig("p1_c3_if_vs_rf")

# %% [markdown]
# ### Cost curves (Drummond & Holte 2006)
# A *cost curve* plots the cost of a fixed detector against the **probability-cost factor** `pcf = cπ / (cπ + 1 - π)` (how much a miss weighs relative to a false alarm, on a 0-1 axis). The two lazy rules are the straight lines from (0, 1-π) down to 0 and from (0,0) up to 1; any useful detector must lie below both. Thick = the threshold chosen at c = 100 on the source and *evaluated at every pcf* on the target; dotted = the best threshold for each pcf on the target (lower envelope).

# %%
cur = pd.read_csv(REF / "metrics/cost_curves.csv")
print(cur.columns.tolist(), cur.series.unique()[:8])
fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True, sharey=True)
for ax, (A, B) in zip(axes.ravel(), PAIRS):
    d = cur[(cur.source == A) & (cur.target == B)] if "source" in cur.columns else None
    for ser, col, ls, lw, lbl in [("RF-C@c100", C_RF, "-", 2.2, "RF, threshold from source (c=100)"), ("IF-C@c100", C_IF, "-", 2.2, "IF, threshold from source (c=100)"),
                                   ("target_best_RF", C_RF, ":", 1.4, "RF best on target"), ("target_best_IF", C_IF, ":", 1.4, "IF best on target"),
                                   ("alert_all", C_GREY, "--", 1, "alert all"), ("alert_none", C_GREY, "--", 1, "alert none")]:
        z = d[d.series == ser].sort_values("pcf"); ax.plot(z.pcf, z.nec, color=col, ls=ls, lw=lw, label=lbl)
    ax.set_title(f"{A} -> {B}"); ax.set_ylim(0, .55); ax.set_xlim(0, 1)
    ax.axvline(100 * .01 / (100 * .01 + .99), color="k", lw=.5, alpha=.5)
for ax in axes[1]: ax.set_xlabel("probability-cost factor pcf")
for ax in axes[:, 0]: ax.set_ylabel("normalised expected cost")
axes[0, 0].legend(fontsize=6.5, loc="upper right"); plt.tight_layout(); savefig("p1_cost_curves")

# %% [markdown]
# ## 1.8 Export of the Part-1 results and summary by research question
# Tables for the paper are written to `results/`: `ab1_ab2_point_estimates_by_cell.csv`, `ab3_asymmetry_b1_b01.csv`, `rf_vs_if_paired_b1.csv`, `c1_rf_regret.csv`, `p1_cost_strategies_by_cell.csv`; stored 5-seed x 1000-replicate CI tables are copied alongside as `*_saved_ci.csv`.

# %%
import shutil
COSTM.to_csv(RES / "p1_cost_strategies_by_cell.csv", index=False)
for f in ("ab1_ab2_cells", "ab3_asymmetry", "ab_rf_vs_if", "c1_c2_c3_cells", "c2_c3_contrasts", "c_asymmetry", "auc_cells", "cost_curves", "val_checks"):
    shutil.copy(REF / f"metrics/{f}.csv", RES / f"{f}_saved_ci.csv")
rf1 = ABM[(ABM.budget == .01) & (ABM.model == "rf") & (ABM.source != ABM.target)].set_index(["source", "target"]).loc[PAIRS]
if1 = ABM[(ABM.budget == .01) & (ABM.model == "if") & (ABM.source != ABM.target)].set_index(["source", "target"]).loc[PAIRS]
home = ABM[(ABM.budget == .01) & (ABM.source == ABM.target)].pivot(index="source", columns="model", values="miss_rate")
KEY = {"rf_home_miss_b1": home["rf"].round(3).to_dict(), "if_home_miss_b1": home["if"].round(3).to_dict(),
       "rf_cross_miss_b1": {f"{a}->{b}": round(float(v), 3) for (a, b), v in rf1.miss_rate.items()},
       "rf_cross_budget_use_b1": {f"{a}->{b}": round(float(v), 2) for (a, b), v in rf1.fpr_over_budget.items()},
       "rf_cross_oracle_miss_b1": {f"{a}->{b}": round(float(v), 3) for (a, b), v in rf1.oracle_miss_rate.items()},
       "rf_cross_ranking_loss_b1": {f"{a}->{b}": round(float(v), 3) for (a, b), v in rf1.ranking_loss.items()},
       "if_cross_budget_use_b1": {f"{a}->{b}": round(float(v), 2) for (a, b), v in if1.fpr_over_budget.items()}}
json.dump(KEY, open(RES / "key_numbers_part1.json", "w"), indent=1); print(json.dumps(KEY, indent=1)[:1800])

# %% [markdown]
# ### Answers to the research questions (Part 1 only)
# | Question | Answer from the data | Evidence strength |
# |---|---|---|
# | **AB1** Do misses rise on a new network? | Yes for RF in all six directions (39-100% missed vs 11-13% at home). Ranking loss (0.78-0.89) is far larger than the threshold drift in every direction (seed-averaged). IF is weak at home on ToN/UNSW (95-97% missed), so its rise is measured from a low base. | RF: high; IF: medium |
# | **AB2** Is the false-alarm budget kept? | Rarely. RF from CSE spends 29-32x its 1% budget on ToN and UNSW; RF ToN->UNSW is silent (0.0x); IF overspends 5-23x in four directions. At 0.1% overspends grow (up to ~234x). | high |
# | **AB3** Is the damage symmetric? | No, and the asymmetry depends on the model. For RF, leaving CSE spends 27-30x more budget than entering CSE; for ToN vs UNSW the direction flips between models (RF: UNSW->ToN overspends 11x; IF: ToN->UNSW 21x). 11 of the 12 contrasts of miss rate and budget use at 1% keep their sign in 5 of 5 seeds (the exception is the IF miss rate CSE/ToN, 4 of 5). | direction: high for RF; reason: low-medium |
# | **C1** Does the cost-optimal threshold transfer? | At c = 100 (the only setting where both lazy rules cost about 0.5) the copied RF threshold is no cheaper than a lazy rule in 5 of 6 directions; regret is 0.16-0.31 in those five (0.04 in CSE->ToN, the one direction where it wins). | high at c=100 |
# | **C2** Do cost-aware strategies help? | Mixed. At c = 100 across networks, RF-A is cheaper than RF-B/C in two directions (CSE->UNSW, UNSW->CSE) and dearer in four (by up to 0.13 cost units); RF-B and RF-C are identical in these cells. None repairs a wrong ranking. | medium |
# | **C3** IF vs RF | At c = 100 IF-C is cheaper than RF-C in 5 of 6 directions (all except CSE->ToN) with lower regret (0.001-0.07 vs 0.04-0.31), but its cost (0.14-0.38) is still not far below the 0.5 of a lazy rule, because IF detects little even at home. `[inference]` its advantage is partly a weaker ranking with less to lose. | medium |
#
# **Caveat that applies to every row.** The bootstrap CIs are narrow because test sets are huge (up to 1.77M flows) and only resample test flows. Retraining with a different seed moves cross-network results a median 28x more than the bootstrap width (Part 2.1; middle half 13-50x). Claims therefore rest on effects that are large relative to the seed range.
