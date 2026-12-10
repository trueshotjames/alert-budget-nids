"""Data, splits and the paper's per-model preprocessing (Sec. II-B).  Offline, cross-platform (pathlib only).

Folders come from environment variables that the notebook sets before importing this module:
  AB_DATA   folder with the cleaned files  NF-*__clean_part-*.parquet   (King's PC: Mini-project/data_clean)
  AB_SPLITS folder where the 60/20/20 split indices are stored (created on first use, ~45 MB)
"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(os.environ.get("AB_DATA", "data_clean"))
SPLITS = Path(os.environ.get("AB_SPLITS", "cache/splits"))
DS = ["NF-ToN-IoT-v2", "NF-CSE-CIC-IDS2018-v2", "NF-UNSW-NB15-v2"]
SEEDS = [221, 222, 223, 224, 225]
CAP = 1_000_000   # training part is capped at 1M flows (second stratified draw); val/test are never capped

def parts(ds):
    return sorted(glob.glob(str(DATA / f"{ds}__clean_part-*.parquet")))

def load(ds, columns=None):
    """Concatenate the clean parts. Row i of the result == index i in the split files."""
    fs = parts(ds)
    if not fs:
        raise FileNotFoundError(f"no {ds}__clean_part-*.parquet in {DATA}")
    return pd.concat((pd.read_parquet(f, columns=columns) for f in fs), ignore_index=True)

def labels(ds):
    return load(ds, columns=["Label", "Attack"])

def make_split(y, seed, cap=CAP):
    """Stratified 60/20/20 split. Returns sorted int32 index arrays (train, val, test)."""
    idx = np.arange(len(y), dtype=np.int32)
    tr, rest = train_test_split(idx, train_size=0.6, stratify=y, random_state=seed)
    va, te = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=seed)
    if len(tr) > cap:
        tr, _ = train_test_split(tr, train_size=cap, stratify=y[tr], random_state=seed)
    return [np.sort(a).astype(np.int32) for a in (tr, va, te)]

def split(ds, seed):
    """(train, val, test) indices; read from SPLITS, or generated (deterministic) and saved on first use."""
    f = SPLITS / f"{ds}__seed{seed}.npz"
    if not f.exists():
        SPLITS.mkdir(parents=True, exist_ok=True)
        tr, va, te = make_split(labels(ds).Label.values, seed)
        np.savez_compressed(f, train=tr, val=va, test=te)
    z = np.load(f)
    return z["train"], z["val"], z["test"]

def features(df):
    return [c for c in df.columns if c not in ("Label", "Attack")]

def prep(X, median_duration=None):
    """Cap at 1e12; log1p the byte/rate columns; fill missing duration with the SOURCE-train median
    (pass median_duration = X_source_train['FLOW_DURATION_MILLISECONDS'].median(); same value for val/target)."""
    X = X.copy()
    X = X.clip(upper=1e12)
    for c in X.columns:
        if "BYTES" in c or "THROUGHPUT" in c:
            X[c] = np.log1p(X[c])
    if median_duration is not None:
        X["FLOW_DURATION_MILLISECONDS"] = X["FLOW_DURATION_MILLISECONDS"].fillna(median_duration)
    return X.astype("float32")
