# Running the notebook offline

`AB_experiments_notebook.ipynb` runs on one PC with no internet. Seeds are fixed, paths are relative, and there are no network calls.

## 1. Setup (once; needs internet only for `pip install`)
```
python -m venv .venv
.venv\Scripts\activate          (Windows)
pip install -r requirements.txt
```
Python 3.11–3.13. Packages are pinned to the versions used for the paper.

## 2. Data
Place the cleaned parquet files (`*__clean_part-*.parquet`, 21 files) under `Mini-project\data_clean\` (the folder that contains `notebook\`). If the data sits elsewhere, set `MINIPROJECT_DIR` to the folder that contains `data_clean\`.

## 3. Run
- Interactive: `jupyter lab`, open `AB_experiments_notebook.ipynb`, Run All.
- Batch: `python src\build.py` rebuilds the notebook from `src\p*.py` and executes it (developer only: needs `pip install jupytext`).

## 4. What to expect
- With the shipped `cache\metrics_cache\` (1.1 GB; `cache\scores\` is empty), Part 1 reloads the cached scores after checking fingerprints against `reference\`; the full run (Parts 1-5) took 7.5 minutes on 4 cores in the cycle-1 test run (Linux).
- If `cache\metrics_cache` and `cache\scores` are both absent, Part 1 retrains all models (RF 300 trees, IF 200 trees, 5 seeds × 3 datasets): about 2.5 hours on 4 cores. It is resumable.
- Splits are regenerated from seeds 221–225 and checked against stored SHA hashes. The bootstrap (1000 resamples) is checked bit-identical.
- Stored CSVs are rounded to about 7 significant digits, so checks use a relative tolerance.

## 5. Outputs
`results\` (CSV/JSON, index in `results\README.md`), `figures\` (PNG).
Parts 2–4 are diagnostics: 100-tree models on one seed-221 sample. Do not mix their numbers with Part 1 headline numbers.
