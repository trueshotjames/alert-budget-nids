# Does an Alert Budget Survive a New Network?

**Cost-aware cross-network evaluation of Random Forest and Isolation Forest on NetFlow data**

King James B. Villasin · AI 221 Classical Machine Learning · University of the Philippines Diliman · Instructor: Dr. Karl Pilario · December 2026

📄 **Paper:** [`paper/alert_budget_cross_network_paper.pdf`](paper/alert_budget_cross_network_paper.pdf)

## Question

Intrusion detectors score near 100% on lab datasets, but a security team can only read a limited number of alerts (an **alert budget**), and a detector trained on one network often fails on another. This study asks: **if you set an alarm threshold on one network, does it still keep its alert budget (or cost target) on a different network?**

## Setup

- **Data:** three public NetFlow v2 datasets: NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2, NF-UNSW-NB15-v2. They were cleaned of identifying fields (IPs, ports, TTL), impossible values, label errors and duplicates, then split 60/20/20 (stratified).
- **Models:** Random Forest (supervised, 300 trees) and Isolation Forest (unsupervised, trained on benign flows only).
- **Thresholds:** set on the source network's validation data, at false-alarm budgets of 1% and 0.1% and at miss costs of 10×, 100× and 1,000× a false alarm. They were then applied unchanged to the other networks.
- **Design:** 6 cross-network directions plus 3 same-network baselines, × 5 seeds, with 95% bootstrap intervals.
- **Measures:** miss rate, realised false-alarm rate vs. budget, and cost regret. Each rise in misses is split into **ranking loss** vs. **threshold drift**.

## Key findings

- At a 1% budget, the Random Forest missed **11–13%** of attacks on its own network but **87–100%** in 5 of 6 cross-network directions.
- Copied thresholds **overspent the alert budget by up to 32×**, or raised no alerts at all.
- Almost all of the extra misses came from **worse ranking**, not threshold drift. Re-tuning the threshold fixed the alert volume but not detection. A few thousand labelled flows from the new network did restore it (single-seed exploratory check).
- Isolation Forest was weaker on its own network but lost less when moved, and had lower regret.

![Ranking loss vs threshold drift](paper/figures/p1_ranking_vs_drift.png)

## Repository layout

```
paper/            LaTeX source, compiled PDF, figures
notebook/         AB_experiments_notebook.ipynb: all experiments (splits, RF/IF training, alert-budget
                  and cost analyses, bootstrap CIs, diagnostics, exploratory checks)
  pipeline/         training and threshold code used by the notebook
  src/              p1–p5.py, the notebook's source parts (build.py rebuilds the .ipynb)
  results/          every number in the paper as CSV/JSON (index in results/README.md)
  figures/          notebook figures
  reference/        split hashes, score fingerprints and stored metrics the notebook checks itself against
eda/              EDA_NetFlow_v2.ipynb: exploratory data analysis of the three datasets
src/              make_clean.py (cleaning), eda_prep_clean.py (EDA prep), RELOAD.md (loading cleaned parquet)
figure_scripts/   scripts + result CSVs that regenerate every paper figure (see its README)
```

## Reproducing

1. Download the three NetFlow v2 datasets from the [University of Queensland NIDS datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/). They are not included here because of their size and licence.
2. Convert them to parquet and run `src/make_clean.py`. Put the 21 cleaned `*__clean_part-*.parquet` files in `data_clean/` at the repo root.
3. `pip install -r notebook/requirements.txt` (pinned versions), then open `notebook/AB_experiments_notebook.ipynb` and Run All. A full retrain of all models (5 seeds × 3 datasets) takes about 2.5 hours on 4 cores and is resumable. The notebook checks splits, scores and bootstrap results against `notebook/reference/`. See [`notebook/README.md`](notebook/README.md).
4. `eda/EDA_NetFlow_v2.ipynb` has the exploratory analysis. The `figure_scripts/` scripts regenerate the paper figures.

Environment used: Python 3.11–3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Numba 0.68.1, PyArrow 26.0.1.

## AI use

Claude (Anthropic) was used extensively for research, code and drafting. The full declaration is in the paper's appendix.
