# Notebook review, cycle 2 (reasoning, clarity, offline path)

**Offline path test (from cycle 1 to-do).** Fresh copy of the notebook in a separate folder: no `ROOT/results/scores`, empty `cache/scores/`, empty `results/`, no `cache/zoo` or sample cache; only `cache/metrics_cache/` + `cache/splits/` + data. Full run: 0 errors, 22.6 min (Parts 2-4 recomputed from scratch). Part 1: all checks passed (splits SHA, fingerprints, bootstrap replay, stored tables); 15-unit training correctly skipped. Of 45 CSVs, 38 match the shipped ones within rtol 1e-5. Differences:
- `p1_retrain_check_unsw221.csv`: two columns (`max_abs_diff_vs_stored`, `share_identical`) absent, as designed when earlier score files are missing. AUC/mean checks pass.
- 6 diagnostic CSVs (Parts 2.6, 3, 4.4) differ by at most 0.0003 in miss rate and 0.018 in budget use (plus timing columns). Cause: float rounding in parallel tree training. No number quoted in the markdown changes at its printed precision. This is now stated in Part 5, step 4.

**Reasoning checks (Parts 2-5).** I spot-checked the claims against the CSVs (zoo summary: cross oracle miss 0.905-1.00, IF cross AUC 0.76 vs RF 0.50, drift signs). They are supported. Every mechanism claim carries an `[inference]` tag (29 tags). Diagnostic numbers (100 trees, seed 221) are labelled in each Part and never mixed into Part 1 tables.

**Fixed:**
1. Part 3.1b: the sentence about drift being "negative for every model ... and positive only for contaminated IF" was confusing. I split it and defined negative drift in plain words.
2. Part 5 AB2 row: said "92-98% missed" and "a few hundred flows", but Part 4.3 gives 93-98% and 1.3x at 300 / 1.1x at 1,000. Now aligned.
3. Part 5 re-run note: replaced the vague "small differences possible" with the measured size of the differences.
4. Rebuilt from `src/`, re-executed in place (8.5 min, 0 errors) and regenerated the HTML.

**Not verified:** Windows run; other CPUs/library versions.
