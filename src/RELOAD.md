# Cleaned NetFlow v2 datasets (proposal cleaning only)
See manifest.json for the steps applied and NOT applied. Concatenate parts in sorted-name order.
```python
import glob, pandas as pd
def load(ds, d="."):
    return pd.concat((pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/{ds}__clean_part-*.parquet"))), ignore_index=True)
df = load("NF-UNSW-NB15-v2")   # expect 236,911 rows; verify against manifest.json
```
