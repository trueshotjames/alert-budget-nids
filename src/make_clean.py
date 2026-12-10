"""Cleaned dataset: ONLY the proposal's uncontroversial steps. No cap/log, no splits, no thresholds.
Steps: drop IP/port/TTL columns; duration >= 4,294,000 ms -> NaN; ToN-IoT drop MITM + XSS on DNS;
de-duplicate on the cleaned feature vector (keep first); drop vectors carrying both labels."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parent; SRC = ROOT / "data_parquet"; OUT = ROOT / "data_clean"; OUT.mkdir(exist_ok=True)
DROPCOLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "MIN_TTL", "MAX_TTL"]
DUR = "FLOW_DURATION_MILLISECONDS"; LIMIT = 19 * 2**20
def prep(df, ds):
    if ds == "NF-ToN-IoT-v2":
        dns = (df.L4_DST_PORT == 53) | (np.floor(df.L7_PROTO) == 5)
        df = df[~(df.Attack.eq("mitm") | (df.Attack.eq("xss") & dns))]
    df = df.drop(columns=DROPCOLS).copy()
    df.loc[df[DUR] >= 4_294_000, DUR] = np.nan
    return df
man = {"steps_applied": ["drop IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_SRC_PORT, L4_DST_PORT, MIN_TTL, MAX_TTL",
        "FLOW_DURATION_MILLISECONDS >= 4,294,000 set to missing (NaN); no flag column added",
        "NF-ToN-IoT-v2 only: drop all 'mitm' rows and 'xss' rows on DNS (dst port 53 or L7_PROTO 5)",
        "de-duplicate on all 37 remaining flow features (exact, 128-bit row key) (keep first occurrence, original order)",
        "drop every feature vector that appears with both Label 0 and 1"],
        "not_applied": ["capping / log transforms", "train/val/test split", "thresholds", "scaling or imputation", "any feature selection"],
        "columns": "37 flow features + Label (int8) + Attack (string); numeric columns float64"}
for ds in ["NF-ToN-IoT-v2", "NF-CSE-CIC-IDS2018-v2", "NF-UNSW-NB15-v2"]:
    pf = pq.ParquetFile(SRC / f"{ds}.parquet"); H1, H2, Y = [], [], []
    for b in pf.iter_batches(batch_size=1_000_000):
        d = prep(b.to_pandas(), ds); feat = d.drop(columns=["Label", "Attack"])
        H1.append(pd.util.hash_pandas_object(feat, index=False).to_numpy())
        H2.append(pd.util.hash_pandas_object(feat[feat.columns[::-1]], index=False).to_numpy()); Y.append(d.Label.to_numpy())
    K = pd.DataFrame({"a": np.concatenate(H1), "b": np.concatenate(H2), "y": np.concatenate(Y)}); del H1, H2, Y
    h = K.a.to_numpy()   # (a,b) = 128-bit row key; a single 64-bit pandas row hash collides ~0.006% of the time
    gb = K.groupby(["a", "b"]).y
    conf = (gb.transform("min") != gb.transform("max")).to_numpy()
    bad = K[conf].drop_duplicates(["a", "b"])
    first = (~K.duplicated(["a", "b"]).to_numpy()) & ~conf
    print(ds, "rows after drops", len(h), "unique", len(K.drop_duplicates(["a", "b"])), "conflicting vectors", len(bad), "kept", int(first.sum()), flush=True)
    del K
    # pass 2: write kept rows in fixed-size parts
    n_kept = int(first.sum()); rows_per = {"NF-ToN-IoT-v2": 1_000_000, "NF-CSE-CIC-IDS2018-v2": 500_000, "NF-UNSW-NB15-v2": 240_000}[ds]
    for old in OUT.glob(f"{ds}__clean_part-*.parquet"): old.unlink()
    pos = 0; parts = []; pend = None
    def write(df):
        nm = f"{ds}__clean_part-{len(parts):04d}.parquet"
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), OUT / nm, compression="zstd", compression_level=9, row_group_size=200_000); parts.append(nm)
    for b in pf.iter_batches(batch_size=1_000_000):
        d = prep(b.to_pandas(), ds); m = first[pos:pos + len(d)]; pos += len(d); d = d[m]
        pend = d if pend is None else pd.concat([pend, d], ignore_index=True)
        while len(pend) >= rows_per:
            write(pend.iloc[:rows_per]); pend = pend.iloc[rows_per:].reset_index(drop=True)
    if pend is not None and len(pend): write(pend)
    info = []
    for nm in parts:
        f = OUT / nm; assert f.stat().st_size < LIMIT, (nm, f.stat().st_size)
        info.append({"file": nm, "rows": pq.ParquetFile(f).metadata.num_rows, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    assert sum(i["rows"] for i in info) == n_kept
    man[ds] = {"rows_raw": pf.metadata.num_rows, "rows_after_drop_rule": int(len(h)), "conflicting_vectors_dropped": len(bad),
               "rows_clean": n_kept, "n_parts": len(info), "parts": info}
    print(ds, n_kept, len(info), "parts, max MiB", round(max(i["bytes"] for i in info) / 2**20, 1), flush=True)
(OUT / "manifest.json").write_text(json.dumps(man, indent=1))
(OUT / "RELOAD.md").write_text('''# Cleaned NetFlow v2 datasets (proposal cleaning only)
See manifest.json for the steps applied and NOT applied. Concatenate parts in sorted-name order.
```python
import glob, pandas as pd
def load(ds, d="."):
    return pd.concat((pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/{ds}__clean_part-*.parquet"))), ignore_index=True)
df = load("NF-UNSW-NB15-v2")   # expect 236,911 rows; verify against manifest.json
```
''')
