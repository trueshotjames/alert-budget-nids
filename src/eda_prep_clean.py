"""Second streaming pass: apply the proposal's cleaning rules and count what survives.

Cleaning (proposal): drop IPs/ports/TTL columns; mark 32-bit duration overflow missing;
drop ToN-IoT MITM and the DNS part of XSS (Raskovalov 2022); de-duplicate on the cleaned
feature vector; drop vectors that carry both labels. Then 60/20/20 stratified split sizes.
Writes eda_cache/<dataset>/clean_summary.json, clean_by_class.csv, uniform_sample.parquet.
Run:  python eda_prep_clean.py   (datasets whose CSV is absent are skipped)
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "eda_cache"
PATTERNS = {"NF-ToN-IoT-v2": "NF-ToN-IoT-v2/*/*/data/NF-ToN-IoT-v2.csv",
            "NF-CSE-CIC-IDS2018-v2": "NF-CSE-CIC-IDS2018-v2/**/NF-CSE-CIC-IDS2018-v2.csv",
            "NF-UNSW-NB15-v2": "NF-UNSW-NB15-v2/*/*/data/NF-UNSW-NB15-v2.csv"}
META = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "Label", "Attack"]
TTL = ["MIN_TTL", "MAX_TTL"]
DUR = "FLOW_DURATION_MILLISECONDS"
OVERFLOW = 4_294_000
CHUNK = 500_000
UNIFORM_FRAC = {"NF-ToN-IoT-v2": 0.015, "NF-CSE-CIC-IDS2018-v2": 0.0135, "NF-UNSW-NB15-v2": 0.1}


def run(name, path):
    out = CACHE / name; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(221)
    hashes, hashes2, labels, attacks, samples = [], [], [], [], []
    raw_by_class = {}; dropped = {}; n_rows = 0; n_overflow_kept = 0
    for df in pd.read_csv(path, chunksize=CHUNK, low_memory=False, float_precision="round_trip"):
        n_rows += len(df)
        feat = [c for c in df.columns if c not in META]
        drop = pd.Series(False, index=df.index)
        if name == "NF-ToN-IoT-v2":
            dns = (df["L4_DST_PORT"] == 53) | (np.floor(df["L7_PROTO"]) == 5)
            m_mitm = df["Attack"].eq("mitm"); m_xdns = df["Attack"].eq("xss") & dns
            drop = m_mitm | m_xdns
            dropped["mitm"] = dropped.get("mitm", 0) + int(m_mitm.sum())
            dropped["xss_dns"] = dropped.get("xss_dns", 0) + int(m_xdns.sum())
            dropped["xss_total"] = dropped.get("xss_total", 0) + int(df["Attack"].eq("xss").sum())
            dropped["xss_port53_only"] = dropped.get("xss_port53_only", 0) + int((df["Attack"].eq("xss") & (df["L4_DST_PORT"] == 53)).sum())
        k = df.loc[~drop]
        cols = [c for c in feat if c not in TTL]
        kk = k[cols].copy()
        ov = kk[DUR] >= OVERFLOW; n_overflow_kept += int(ov.sum())
        kk.loc[ov, DUR] = np.nan                     # overflow -> missing
        hashes.append(pd.util.hash_pandas_object(kk, index=False).to_numpy())
        hashes2.append(pd.util.hash_pandas_object(kk[kk.columns[::-1]], index=False).to_numpy())  # 2nd independent hash -> 128-bit key
        labels.append(k["Label"].to_numpy(np.int8)); attacks.append(k["Attack"].to_numpy())
        s = k.sample(frac=UNIFORM_FRAC[name], random_state=int(rng.integers(1 << 31)))
        samples.append(s[feat + ["Label", "Attack"]])
        print(f"  {name}: {n_rows:,} ({time.time()-t0:.0f}s)", flush=True)
    h = np.concatenate(hashes); y = np.concatenate(labels); a = np.concatenate(attacks)
    d = pd.DataFrame({"h": h, "h2": np.concatenate(hashes2), "y": y, "a": a})
    g = d.groupby(["h", "h2"])["y"].agg(["min", "max", "size"])
    conflict = g[g["min"] != g["max"]]
    keep = g[g["min"] == g["max"]]
    first = d.drop_duplicates(["h", "h2"]).set_index(["h", "h2"])
    uniq = first.loc[keep.index]
    by_class = pd.DataFrame({"rows_after_drops": d.groupby("a").size(),
                             "unique_vectors": uniq.groupby("a").size()}).fillna(0).astype(int)
    nb = int((uniq.y == 0).sum()); na = int((uniq.y == 1).sum())
    summ = {"n_rows_raw": n_rows, "dropped_rules": dropped, "rows_after_drops": int(len(d)),
            "duration_overflow_rows_kept_marked_missing": n_overflow_kept,
            "unique_vectors_total": int(len(g)), "dup_rows_removed": int(len(d) - len(g)),
            "conflicting_vectors": int(len(conflict)), "rows_in_conflicting_vectors": int(conflict["size"].sum()),
            "clean_benign": nb, "clean_attack": na, "clean_total": nb + na,
            "clean_attack_share": na / (nb + na),
            "val_benign": int(round(nb * 0.2)), "test_benign": int(round(nb * 0.2)),
            "train_benign": int(round(nb * 0.6)), "val_attack": int(round(na * 0.2)),
            "test_attack": int(round(na * 0.2)), "train_total": int(round((nb + na) * 0.6)),
            "train_capped_1M": int(min(1_000_000, round((nb + na) * 0.6))), "seconds": round(time.time() - t0)}
    (out / "clean_summary.json").write_text(json.dumps(summ, indent=2))
    by_class.to_csv(out / "clean_by_class.csv")
    pd.concat(samples).to_parquet(out / "uniform_sample.parquet")
    print(name, "done", summ)


if __name__ == "__main__":
    for name, pat in PATTERNS.items():
        f = next(ROOT.glob(pat), None)
        if f is None: print(name, "csv not found, skipped"); continue
        if (CACHE / name / "clean_summary.json").exists(): print(name, "cached"); continue
        run(name, f)
