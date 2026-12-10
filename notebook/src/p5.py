# %% [markdown]
# ---
# # PART 5: What the exploration adds
# Parts 2-4 are **diagnostics**: smaller samples (seed 221), 100-tree forests, one or two seeds. They explain and probe the Part-1 results; they do not replace them. Every number in the table below is read back from the exported CSV files, not typed in by hand.

# %%
import json
R = lambda f: pd.read_csv(RES / f)
K = {}
r21 = R("p2_seed_vs_bootstrap.csv").ratio
K["seed_vs_bootstrap_width_ratio"] = dict(median=float(r21.median()), q25=float(r21.quantile(.25)), q75=float(r21.quantile(.75)), max=float(r21.max()), n=int(len(r21)))
zs = R("p3_model_zoo_summary.csv").set_index("model")
K["zoo_11_models"] = dict(n_models=int(len(zs)), min_cross_miss_oracle=float(zs.cross_miss_oracle.min()), max_cross_miss_oracle=float(zs.cross_miss_oracle.max()),
                          models_with_budget_use_above_17x_in_some_cell=int((R("p3_model_zoo_cells.csv").query("source != target").groupby("model").fpr_over_budget.max() > 17).sum()))
rc = R("p4_recalibration_summary.csv"); rb = rc[rc.variant == "benign"].groupby("N").use.mean()
K["recalibration_benign"] = dict(first_N_with_mean_budget_use_below_1p5=int(rb[rb < 1.5].index.min()),
                                 miss_no_recal=rc[rc.variant == "none"].set_index("model").miss.round(3).to_dict(), miss_oracle=rc[rc.variant == "oracle"].set_index("model").miss.round(3).to_dict())
fs = R("p4_fewshot_retraining.csv").groupby(["variant", "k"]).miss.mean().round(3)
K["fewshot_miss"] = {f"{v}_{k}": float(x) for (v, k), x in fs.items()}
st = R("p4_seed_stability_of_findings.csv").set_index(["source", "target"])
K["seed_stability_cells_at_5of5_or_0of5"] = int(((st == 5) | (st == 0)).values.sum()); K["seed_stability_cells_total"] = int(st.size)
json.dump(K, open(RES / "key_numbers_exploration.json", "w"), indent=1); print(json.dumps(K, indent=1))

# %% [markdown]
# ### Answers by research question, with what Parts 2-4 add
# | Question | Part 1 (required, reproducible) | What the exploration adds | Strength |
# |---|---|---|---|
# | **AB1** Do misses rise on a new network? | RF: yes, in all six directions; ranking loss dominates. | The loss is a **ranking** problem: a 3-question tree reproduces the inverted ranking of UNSW->CSE/ToN (2.5); eleven model types all miss 90-100% of target attacks *even with the budget kept* (3.1); ten RF and eight IF settings do not change it (3.2); more or pooled source data does not help (2.6, 4.5); a few hundred to a few thousand labelled target flows do (4.4). | measured (diagnostic models, one seed); mechanism = inference |
# | **AB2** Is the false-alarm budget kept? | Rarely; CSE-trained RF spends ~30x. | The overspend sits in TCP flows (2.2), is not repaired by re-weighting the source's traffic mix (2.3), appears at every budget from 0.1% to 10% (4.1), and is largely repaired by a few hundred to a thousand *normal* target flows (4.3: 1.3x at 300, 1.1x at 1,000), at the price of showing that detection then falls to the oracle level (93-98% missed). | measured |
# | **AB3** Is the damage symmetric? | No for RF; for ToN vs UNSW the direction depends on the model. | Directional statements about leaving CSE are stable in 5/5 seeds; others are not (4.7). | direction: measured; reason: weak |
# | **C1** Does the cost-optimal threshold transfer? | Not at c = 100 (5 of 6 directions). | The conclusion holds over pi in {0.1%, 1%, 5%, 20%} and c in {10, 100, 1000} for RF-C; RF-C never beats the lazy rules in more than 1 of 6 cells (4.2). | measured (2 seeds) |
# | **C2** Do cost-aware strategies help? | Mixed, sign depends on direction. | Not re-examined; recalibration (4.3) is the cost-neutral way to repair the threshold, not the ranking. | measured (Part 1) |
# | **C3** IF vs RF | IF cheaper at c = 100 in 5 of 6 directions. | IF's ranking is the most stable across networks (AUC 0.76 vs ~0.50) but it detects little at home (3.1); its cost advantage is not explained by better detection. | measured; reason = inference |
#
# ### Limits of the exploration (honest list)
# * **One seed and one sample.** Parts 2.2-2.7, 3 and 4.3-4.6 use seed 221 and a stratified sample of at most 150k/60k/100k flows per network and split. The seed-to-bootstrap ratio (2.1, median 28x) says that differences smaller than the seed range should not be read as real; Part 4.7 counts the stable ones.
# * **Diagnostic forests have 100 trees**, Part 1 has 300. Diagnostic and headline numbers are never mixed in a table.
# * **Several readings are inferences**, tagged `[inference]`: the coverage explanation for the ranking inversion (2.5), the "TCP learned as attack" story (2.2), the reason ToN's threshold is high (2.4), and why IF's cost advantage arises (C3, 4.2).
# * **Family grouping** in 2.7 is ours, not the dataset authors'.
# * **No tuning on the test sets.** All thresholds come from the source validation split (or, in 4.3-4.4, from the target data stated there).
# * **Not covered:** deep models, other feature sets, time-ordered splits, adversarial traffic, labelled-data cost.

# %% [markdown]
# ### Export index
# Every table written by the notebook, with a one-line description. The same index is saved as `results/README.md`.

# %%
DESC = {"p1_": "Part 1 tables (cleaning, splits, retrain check, AB headline, cost strategies)", "ab1_ab2": "AB1/AB2 per cell: point estimates / stored 5-seed x 1000-bootstrap CIs",
        "ab3_": "AB3 asymmetry contrasts", "ab_rf_vs_if": "paired RF vs IF contrast", "auc_cells": "AUC per cell with CIs", "c1_": "C1 regret tables", "c2_c3": "C2/C3 paired contrasts with CIs",
        "c_asymmetry": "cost asymmetry contrasts", "cost_curves": "cost curves with CIs", "val_checks": "validation checks of the stored pipeline", "rf_vs_if": "RF vs IF paired differences",
        "key_numbers_part1": "headline Part-1 numbers (JSON)", "key_numbers_exploration": "headline Part 2-4 numbers (JSON)",
        "p2_": "Part 2 diagnostics (seed vs bootstrap, protocol mix, re-weighting, score shift, ranking inversion, size, families)", "p3_": "Part 3 other models and RF/IF settings",
        "p4_": "Part 4 budgets, priors, recalibration, few-shot, pooling, rescaling, seed stability"}
def describe(name):
    for k, v in DESC.items():
        if name.startswith(k): return v
    return ""
IDX = pd.DataFrame([dict(file=f.name, kB=round(f.stat().st_size / 1024, 1), description=describe(f.name)) for f in sorted(RES.iterdir()) if f.is_file() and f.name != "README.md"])
display(IDX)
lines = ["# Results folder", "", "Written by `AB_experiments_notebook.ipynb`. Delete a file and re-run the notebook to recompute it. Stored CSVs are rounded to about 7 significant digits.", "", "| file | kB | description |", "|---|---|---|"]
lines += [f"| `{r.file}` | {r.kB} | {r.description} |" for r in IDX.itertuples()]
(RES / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("figures:", len(list(FIG.glob("*.png"))) if "FIG" in globals() else "see figures/")

# %% [markdown]
# ### If you re-run it yourself
# 1. Install the pinned packages (`requirements.txt`), keep `data_clean/` next to the `notebook/` folder (or set `MINIPROJECT_DIR`).
# 2. Run all cells. First run: about 2.5 h on 4 cores if the 15 score files are missing (cached in `cache/scores`, resumable), plus about 25 min for Parts 2-4. Later runs reuse the caches in `cache/` and the CSVs in `results/` and take minutes.
# 3. Part 1 stops with an error if the splits, a retrained score file, the bootstrap rebuild or a saved table differs from the paper's run beyond rounding. If it finishes, you have the same numbers.
# 4. Parts 2-4 are checked only by their fixed seeds. In a test re-run from an empty `results/` and `cache/scores/` (cycle-2 review), their retrained diagnostic models matched the shipped CSVs to within 0.0003 in miss rate and 0.02 in budget use (float rounding in parallel tree training), which does not change any number quoted in the text. The Part-1 checks are the ones that guarantee the paper's numbers exactly.
