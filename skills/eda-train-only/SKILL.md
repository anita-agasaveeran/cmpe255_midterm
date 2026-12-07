---
name: eda-train-only
description: Exploratory data analysis on the training split only — distributions, missingness patterns, outliers, feature-target relationships, correlations — producing figures and hypotheses for feature engineering. Use after the hold-out split exists; never on the full dataset.
---

# EDA (training split only)

## Inputs
`dataset`, `run_dir`, `profile.md`. Get data with `load_train(X, y, RUN_DIR)`. Never use the full `X`.

## Procedure
Write and run `runs/<dataset>/02_eda.py`. Save figures to `runs/<dataset>/figures/` (PNG, labeled axes, titles).
1. **Univariate:** histograms or KDEs for numerics, sorted bar charts for categoricals. Note skew
   (log-transform candidates) and heavy tails (e.g. Adult `capital-gain`).
2. **Missingness:** which columns, how much, and whether missingness relates to the target
   (e.g. Titanic `cabin`). Missingness can carry signal, so keep it as an indicator. Don't silently drop it.
3. **Target relationships:** positive rate by category level (with counts), and numeric
   distributions split by class. Rank features by mutual information (`mutual_info_classif`
   on the training split only).
4. **Correlation / redundancy:** numeric correlation heatmap. Note redundant pairs
   (e.g. Adult `education` vs `education-num`).
5. **Outliers:** IQR / z-score counts per numeric column. Decide whether each is an error
   (to fix) or real (to keep, maybe clip *inside the pipeline*).
6. **Leakage smell test:** any single feature that separates the classes almost perfectly is
   a suspect. List it for the auditor rather than celebrating it.
7. Write `eda.md`: key findings with figure links, and a **numbered list of feature hypotheses**
   for the feature-engineer (each with the evidence behind it).

## Hard rules
- Do not impute, scale, encode or drop rows here and save the result for modeling. Every
  transform is re-created inside the sklearn Pipeline by the feature-engineer.
- Report effect sizes with counts. Small categories (n < 30) get a caveat.

## Verdict → `verdicts/02_eda.json`
`go` with the hypothesis list; `fix-first` if the figures or the hypotheses are missing; `stop` if a leak suspect is found
that the profiler didn't catch (and add it to the reasons).
