"""Train RF (leaf tuned), class-weighted RFs and Isolation Forest on one source network and one seed, and write the
score table (source validation + test of all three networks). Identical algorithm to the earlier pipeline
(run_ton.py / run.py); fixed seeds everywhere, no network access."""
import time, json
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import prep

COSTS = (10, 100, 1000)

def miss_at_1pct(s, y):
    t = np.quantile(s[y == 0], 0.99)
    return float((s[y == 1] <= t).mean())

def train_and_score(src, seed, eval_targets=None, leaves=(1, 5, 20), costs=COSTS, n_jobs=4, log=print):
    """src/eval_targets are dataset *codes* ('CSE','ToN','UNSW'). Returns (scores, meta, row_index, labels)
    where scores[(split, code)][name] is a float32 vector aligned with row_index[(split, code)]."""
    DSN = {"CSE": "NF-CSE-CIC-IDS2018-v2", "ToN": "NF-ToN-IoT-v2", "UNSW": "NF-UNSW-NB15-v2"}
    eval_targets = list(DSN) if eval_targets is None else eval_targets
    t0 = time.time()
    d = prep.load(DSN[src]); F = prep.features(d); tr, va, te = prep.split(DSN[src], seed)
    med = float(d.iloc[tr]["FLOW_DURATION_MILLISECONDS"].median())
    P = lambda df, ix: prep.prep(df.iloc[ix][F], med)
    Xtr, ytr = P(d, tr), d.Label.values[tr]
    sets = {("val", src): (P(d, va), d.Label.values[va], va)}
    for t in eval_targets:
        if t == src:
            sets[("test", t)] = (P(d, te), d.Label.values[te], te)
        else:
            dt = prep.load(DSN[t]); _, _, t2 = prep.split(DSN[t], seed)
            sets[("test", t)] = (P(dt, t2), dt.Label.values[t2], t2); del dt
    del d
    log(f"  [{time.time()-t0:5.0f}s] data ready: train {Xtr.shape}")
    Xv, yv, _ = sets[("val", src)]
    out = {k: {} for k in sets}; meta = {"val_miss_at_1pct_fpr": {}, "median_duration": med, "n_train": int(len(tr)), "n_train_benign": int((ytr == 0).sum())}
    best = None
    for leaf in leaves:
        rf = RandomForestClassifier(300, min_samples_leaf=leaf, n_jobs=n_jobs, random_state=seed).fit(Xtr, ytr)
        mr = miss_at_1pct(rf.predict_proba(Xv)[:, 1], yv); meta["val_miss_at_1pct_fpr"][leaf] = mr
        log(f"  [{time.time()-t0:5.0f}s] RF leaf={leaf}: validation miss at 1% FPR = {mr:.4f}")
        if best is None or mr < best[0]:
            best = (mr, leaf, rf)
        else:
            del rf
    meta["leaf"] = best[1]
    for k, (X, y, ix) in sets.items():
        out[k]["rf"] = best[2].predict_proba(X)[:, 1].astype("float32")
    del best
    for c in costs:
        r = RandomForestClassifier(300, min_samples_leaf=meta["leaf"], class_weight={0: 1, 1: c}, n_jobs=n_jobs, random_state=seed).fit(Xtr, ytr)
        for k, (X, y, ix) in sets.items():
            out[k][f"rf_w{c}"] = r.predict_proba(X)[:, 1].astype("float32")
        log(f"  [{time.time()-t0:5.0f}s] RF class weight {c} done"); del r
    iso = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=n_jobs).fit(Xtr[ytr == 0])
    for k, (X, y, ix) in sets.items():
        out[k]["if"] = (-iso.score_samples(X)).astype("float32")
    log(f"  [{time.time()-t0:5.0f}s] Isolation Forest done")
    meta["seconds"] = time.time() - t0
    meta["versions"] = {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    return out, meta, {k: v[2] for k, v in sets.items()}, {k: v[1] for k, v in sets.items()}

def write_scores(path, seed, out, ix, y):
    DSN = {"CSE": "NF-CSE-CIC-IDS2018-v2", "ToN": "NF-ToN-IoT-v2", "UNSW": "NF-UNSW-NB15-v2"}
    rows = []
    for (sp, ds), sc in out.items():
        df = pd.DataFrame({"seed": np.int16(seed), "split": sp, "dataset": DSN[ds], "row_idx": ix[(sp, ds)].astype("int32"), "label": y[(sp, ds)].astype("int8")})
        for n, v in sc.items():
            df[f"score_{n}"] = v
        rows.append(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(path, index=False)

def make_all(src, seed, outdir, n_jobs=4, log=print):
    """Train + write  <outdir>/src=<src>/scores_seed<seed>.parquet  (+ meta json). Skips nothing: caller checks existence."""
    out, meta, ix, y = train_and_score(src, seed, n_jobs=n_jobs, log=log)
    p = Path(outdir) / f"src={src}" / f"scores_seed{seed}.parquet"
    write_scores(p, seed, out, ix, y)
    json.dump({"seed": seed, **meta}, open(p.with_suffix(".meta.json"), "w", encoding="utf-8"), indent=1)
    return p
