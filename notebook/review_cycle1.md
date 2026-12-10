# Notebook review, cycle 1 (runs + numbers)

**Run:** full top-to-bottom re-execution (Linux, 4 cores, pinned `requirements.txt` installed fresh, Python 3.13): 0 errors, ~7.5 min (scores read from `results/scores`; `cache/metrics_cache` present). All built-in checks passed: 15/15 splits bit-identical (SHA), 225 score fingerprints (max AUC diff 1e-16), bootstrap replay 531 arrays 0 mismatches, AB/C tables vs stored (max rel diff <1e-5), cost strategies vs stored (max 6e-6). Cell outputs equal the previous run except timings/print order.

**Numbers:** `results/key_numbers_part1.json` agrees with the Part 1 markdown claims I spot-checked (RF home miss 11-13%; cross miss 39-100%; budget use 31.8x/28.6x CSE->ToN/UNSW, ToN->UNSW 0x; ranking loss 0.78-0.89; IF overspend 5-23x in 4 directions; AB3 asymmetries 27-30x; cleaning removes 53-90%; 0.1% budget k = 1661/121/40).

**Methods vs proposal:** match: budget threshold = benign-val quantile (floor(b*n) benign above t, ties inside budget); oracle t* on target; ranking loss = FNR_T(t*)-FNR_S(tb), drift = FNR_T(tb)-FNR_T(t*); NEC formula, pi=1%, lazy rules, regret; RF 300 trees, leaf {1,5,20} by val miss at 1% FPR; IF 200 trees/256 samples benign-only, built-in threshold unused; bootstrap 1000 resamples, paired for RF-vs-IF and A->B vs B->A. Seeds fixed everywhere (train_test_split, RF, IF, default_rng).
Caveats (documented, not bugs): RF-B is the in-sample isotonic version so B~C by construction; bootstrap resamples the test set only (seed spread is larger, Part 2.1); only seed 221 is live-retrained in-notebook, the other 14 units come from cache.

**Fixed:**
1. Step 1.4 would retrain all 15 units (~2.5 h) whenever `cache/scores` was empty, even though the shipped `cache/metrics_cache/*.npz` already hold what Parts 1-4 use. Now skipped if the npz exists (src/p1.py). *Not tested without `results/scores` present.*
2. README/markdown said scores were shipped in `cache/scores` (it is empty) and mentioned "cleaned CSVs" (they are parquet). Corrected, with the real run time.
3. `jupyterlab` pinned (4.6.6); README notes `jupytext` is needed only for `src/build.py`.
4. Rebuilt notebook from `src/p*.py` (so source and .ipynb stay in sync), re-executed, regenerated the .html.

**Not verified:** actual run on Windows (paths use pathlib/os.pathsep, UTF-8 file I/O, no absolute paths found by grep); bit-exact scores on other CPUs/library versions (the notebook warns on version mismatch and fingerprint checks would stop it).
**For cycle 2:** read Parts 2-5 markdown for clarity and consistency with Part 1 numbers; test the no-`results/scores` path.
