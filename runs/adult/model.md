# Adult: model selection (stage 4, training split only)

**Code:**
- `04_model.py`, run with `PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/04_model.py` (about 17 min on 14 cores).
- `selected_model.py`, where `build_selected_pipeline()` returns the unfitted selected pipeline from `selection.json`.

**Data:** the 39,032-row training split (positive rate 0.2394). The hold-out was never loaded: no `load_test_features`, no `evaluate_on_holdout`, and no reads of `test_idx`.

**CV:** `stratified_cv(42)`, which is 5-fold StratifiedKFold with shuffle and seed 42. Every row of `cv_results.csv` and every RandomizedSearchCV uses these same folds. The primary metric is ROC-AUC; PR-AUC is reported alongside.

## Selection rule (fixed in the `04_model.py` docstring before any stage-4 score was computed; not changed)
- **R1.** Find the eligible row with the best CV ROC-AUC. The floor is that row's mean minus its std. Eligible means role baseline or candidate, excluding the dummy. Ablation rows are never eligible.
- **R2.** Of the rows at or above the floor, keep the **simplest family**: logreg (1) < random forest (4) < HistGB (5). The two LR variants share level 1.
- **R3.** Within that pool, rows within 0.0005 of the top mean count as tied. Ties are broken by the smallest overfit gap (train − CV ROC-AUC), then the highest CV PR-AUC, then the name.
- **R4.** The pick must beat the dummy by more than its own CV std.

## Selected model
| field | value |
|---|---|
| selected_model | **`baseline_logreg`** (the dsagents baseline) |
| pipeline | `features.make_features()` ("full": in-fold capital bands, age/hours splines, no fnlwgt/education) → `dsagents.build_preprocessor()` (median impute + scale; one-hot with `max_categories=20`) → `LogisticRegression(max_iter=2000, random_state=42)`, i.e. L2 with C=1 |
| design matrix | 114 columns. The run's own `make_preprocessor` gives 136, because `min_frequency=10` keeps more native-country levels. |
| CV ROC-AUC | **0.9282 ± 0.0032** (train 0.9297, gap **0.0015**) |
| CV PR-AUC | **0.8267 ± 0.0057** |
| other CV metrics at a 0.5 cut | accuracy 0.872, balanced accuracy 0.794, precision 0.783, recall 0.644, F1 0.707, Brier 0.0883, log-loss 0.278 |
| threshold | **0.39** from `select_threshold_oof` (max OOF F1 = 0.7287, training split only) |
| vs dummy | +0.4282 (dummy 0.5000 ± 0.0000), about 134 CV SDs. R4 passes. |
| honest estimates | fresh 5×3 folds (seed 2026): 0.9280 ± 0.0031. Nested CV of the whole rule: 0.9285 ± 0.0030. |
| conservative / ablation | no_capital 0.8934 / PR 0.7141; no_sex_race 0.9272 / PR 0.8255 |

## Candidates (69 rows in `cv_results.csv`, all from `cross_validate_models`, none dropped)
**Roles.** The `role` column marks 2 baseline rows, 59 candidate rows and 8 ablation rows. The `stage` column marks baseline, default, random_search and ablation rows. The selected row has `selected=True`.

**Baselines.** `baseline_dummy_prior` and `baseline_logreg` come from `dsagents.baseline_models(features=features.make_features(), seed=42)`.

**Untuned defaults on the run's preprocessor** (`make_preprocessor`, scaled for LR and unscaled for trees):
- LR on base, full, full_bands_only and full_unsupervised;
- HistGB on base, full and full_unsupervised;
- RF (400 trees) on base and full.

**RandomizedSearchCV** (`cv=stratified_cv(42)`, ROC-AUC, `random_state=42`, `n_jobs=-1`):
- **LR**: 20 iterations on full. C ~ logU(1e-3, 1e2), class_weight ∈ {None, balanced}.
- **HistGB**: 20 iterations. The feature set ∈ {base, full} is searched, because stage 3 found trees indifferent. Space: learning_rate ~ logU(0.02, 0.3), max_iter {200, 400, 800} with early stopping on, max_leaf_nodes {15, 31, 63}, min_samples_leaf {20, 50, 100}, l2 ~ logU(1e-3, 10), max_features {0.5, 1}.
- **RF**: 10 iterations, base or full, 300 trees. Space: max_depth {None, 16, 24}, min_samples_leaf {1, 3, 5, 10, 20}, max_features {sqrt, 0.2, 0.35, 0.5}, class_weight {None, balanced_subsample}.

**Search reproduction.** All 50 search rows were re-scored in the table. The maximum difference from the search's own score is 1.65e-5, and the largest ones are on LR rows: lbfgs/BLAS floating-point differences between worker and main process. The script asserts the difference is < 1e-4.

**Not tried:** SVC and kNN. On about 39k rows they are slow, stage 3 gave no reason to expect a gain over LR or HistGB, and no subsampled reference rows were run.

### Compact CV table (stratified_cv(42); full table in `cv_results.csv`)
| model | role | features | ROC-AUC | train | gap | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| baseline_dummy_prior | baseline | – | 0.5000 ± 0.0000 | 0.5000 | 0.000 | 0.2394 | 0.1821 |
| **baseline_logreg** (selected) | baseline | full | **0.9282 ± 0.0032** | 0.9297 | 0.0015 | 0.8267 | 0.0883 |
| logreg_default__base | candidate | base | 0.9072 ± 0.0028 | 0.9086 | 0.0014 | 0.7680 | 0.1016 |
| logreg_default__full | candidate | full | 0.9282 ± 0.0031 | 0.9299 | 0.0018 | 0.8266 | 0.0883 |
| logreg_default__full_bands_only | candidate | full_bands_only | 0.9281 ± 0.0031 | 0.9298 | 0.0018 | 0.8268 | 0.0884 |
| logreg_default__full_unsupervised | candidate | full_unsupervised | 0.9212 ± 0.0033 | 0.9230 | 0.0018 | 0.8111 | 0.0925 |
| logreg_rs15__full (C=73.9), best LR | candidate | full | 0.9285 ± 0.0031 | 0.9306 | 0.0021 | 0.8271 | 0.0882 |
| logreg search, 20 rows | candidate | full | 0.9027 – 0.9285 | | 0.0014 – 0.0021 | | |
| **hist_gb_default__full**, best overall | candidate | full | **0.9301 ± 0.0033** | 0.9445 | 0.0145 | 0.8323 | 0.0872 |
| hist_gb_rs19__full (lr .035, 15 leaves), best search | candidate | full | 0.9301 ± 0.0035 | 0.9390 | 0.0089 | 0.8321 | 0.0871 |
| hist_gb_default__base | candidate | base | 0.9294 ± 0.0029 | 0.9435 | 0.0141 | 0.8315 | 0.0873 |
| hist_gb_default__full_unsupervised | candidate | full_unsupervised | 0.9291 ± 0.0031 | 0.9444 | 0.0153 | 0.8310 | 0.0875 |
| hist_gb search, 20 rows | candidate | base / full | 0.9248 – 0.9301 | | 0.009 – 0.03 | | |
| random_forest_default__full (400 trees) | candidate | full | 0.9011 ± 0.0036 | 0.9976 | **0.0965** | 0.7686 | 0.1027 |
| random_forest_default__base | candidate | base | 0.8957 ± 0.0029 | 0.9974 | **0.1017** | 0.7514 | 0.1072 |
| random_forest_rs07__base (depth 16, leaf 3, mf 0.2, balanced), best RF | candidate | base | 0.9198 ± 0.0034 | 0.9454 | 0.0256 | 0.8083 | 0.1131 |
| random_forest search, 10 rows | candidate | base / full | 0.9111 – 0.9198 | | 0.020 – 0.045 | | |
| baseline_logreg__ABL_no_capital | **ablation** | no_capital | 0.8934 ± 0.0027 | 0.8948 | 0.0015 | 0.7141 | 0.1094 |
| baseline_logreg__ABL_no_sex_race | **ablation** | no_sex_race | 0.9272 ± 0.0034 | 0.9287 | 0.0015 | 0.8255 | 0.0887 |
| logreg_rs15__full__ABL_no_capital / no_sex_race | **ablation** | | 0.8933 / 0.9276 | | | 0.7129 / 0.8259 | |
| hist_gb_default__full__ABL_no_capital / no_sex_race | **ablation** | | 0.8943 / 0.9295 | | 0.018 / 0.014 | 0.7194 / 0.8311 | |
| random_forest_rs07__base__ABL_no_capital / no_sex_race | **ablation** | | 0.8897 / 0.9203 | | | 0.7109 / 0.8116 | |

**Feature sets:**
- **LR.** full beats base by +0.021 ROC and +0.059 PR. Bands-only ties full. The y-free full_unsupervised costs −0.007, so the stage-3 capital bands carry the LR gain.
- **HistGB** is indifferent: full 0.9301, base 0.9294, unsupervised 0.9291, all within 1/4 SD.
- **RF.** Tuned, base and full are tied (0.9198 vs 0.9194). Untuned, full is better (0.9011 vs 0.8957).
- **Ablations.** Removing capital-gain/loss costs about 0.035 ROC and 0.11 PR in every family; this is the conservative figure for the auditor. Removing sex/race costs 0.0006–0.0010 ROC, which is below one SD.

## Why `baseline_logreg` was selected
1. **R1.** The top CV ROC-AUC is `hist_gb_default__full` at 0.9301 ± 0.0033, so the floor is **0.9268**.
2. **R2.** 31 eligible rows clear the floor: 20 HistGB, 10 LR on the run preprocessor and 1 LR on the shared preprocessor. No RF row clears it. Logistic regression is the simplest family in the band, which leaves a pool of 11 LR rows with a top of 0.9285.
3. **R3.** 9 LR rows lie within 0.0005 of 0.9285, with ROC-AUC from 0.9281 to 0.9285. The smallest overfit gap among them is `baseline_logreg` (0.0015, against 0.0017–0.0021 for the others), so it is selected.
4. **R4.** It beats the dummy by 0.428, about 134 SDs, and it trivially "matches or beats `baseline_logreg`", as the plan requires.

The selected model also has these properties:
- It is the most stable model in the table: train/CV gap 0.0015, against 0.009–0.015 for the best HistGB.
- It is cheap: 0.2 s per fit, against 3–4 s.
- Its coefficients can be read directly, which matters for the plan's "which attributes drive the prediction" goal.

### Where the rule's pick is debatable (recorded, not acted on)
- **HistGB is consistently, if slightly, better.**
  - Fresh paired folds (5×3, seed 2026): `hist_gb_default__full` beats the selected LR on **15/15 folds**, by +0.0017 ± 0.0009 ROC-AUC and **+0.0052 PR-AUC**.
  - Nested CV: HistGB 0.9301 vs tuned LR 0.9285.
  - HistGB's Brier score is also slightly better (0.0872 vs 0.0883).
  - The gap is below one unpaired CV SD (0.0031), so the rule correctly calls it a "simpler model within 1 SD". But it is a real, systematic difference, not noise. If a later stage cares mostly about PR-AUC, HistGB is the defensible alternative. The pick stays LR because the rule was fixed first.
- **The R3 tie-break is decided by noise.** The overfit gaps of the 9 tied LR rows differ by ≤ 0.0006. As a result the winner uses the shared dsagents preprocessor (`max_categories=20`) instead of the run's `make_preprocessor` (`min_frequency=10`), which is what stage 3 recommended. The two are numerically interchangeable:
  - `baseline_logreg` 0.92816 vs `logreg_default__full` 0.92815 ROC-AUC;
  - PR-AUC 0.8267 vs 0.8266;
  - identical Brier score.

  The practical difference is how rare native-country levels are grouped: the top 19 levels + infrequent, against levels with ≥ 10 rows + infrequent. Unseen levels map to "infrequent" in both.
- **Tuning LR did not help.** The best search row, C = 73.9 (very weak regularisation), gains +0.0003 ± 0.0003 over C=1 on fresh folds. That is within the tie tolerance.

## Overfitting notes
- **LR.** The train−CV gap is 0.0014–0.0021 on every LR row. There is no overfitting, and the model is capacity-limited rather than variance-limited.
- **HistGB.** The gap is 0.009–0.03. Early stopping and a small leaf count (rs19: 15 leaves, lr 0.035) cut it to 0.009 with no loss of CV score.
- **RF.** The untuned forests memorise the training folds (train 0.997, gap about 0.10) and score only 0.896–0.901. Tuning (depth 16, leaf 3, max_features 0.2) cuts the gap to 0.026 and lifts CV to 0.920, still about 0.01 below LR and HistGB. RF is the weakest family here.
- **Leakage check.** Nothing comes near the plan's 0.95 leakage alarm. The highest score is 0.9301.

## How optimistic is the selection?
- **Nested CV** (`nested_cv.csv`). The outer loop is `stratified_cv(42)`. In each outer-training part, all three searches are re-run with inner `stratified_cv(42)`, and R1/R2 are applied at family level.

  | family | inner best (mean) | outer (mean ± sd) | optimism | outer PR-AUC |
  |---|---|---|---|---|
  | logreg (tuned) | 0.9276 | 0.9285 ± 0.0030 | −0.0009 | 0.8268 |
  | HistGB (tuned) | 0.9292 | 0.9301 ± 0.0035 | −0.0009 | 0.8321 |
  | RF (tuned) | 0.9193 | 0.9197 | −0.0005 | 0.809 |
  | **whole rule** | – | **0.9285 ± 0.0030** | – | 0.8268 |

  The rule picked logreg in **5/5** outer folds, so the selection is stable. The optimism is about zero: inner scores are slightly *below* outer scores, because the inner models train on 64% of the data rather than 80%.
- **Fresh folds** (`cv_finalists_repeated.csv`, 5×3 RepeatedStratifiedKFold, seed 2026):

  | model | ROC-AUC | PR-AUC | Δ ROC vs selected (paired) | folds better |
  |---|---|---|---|---|
  | hist_gb_default__full | 0.9297 ± 0.0031 | 0.8318 | +0.0017 ± 0.0009 | 15/15 |
  | logreg_rs15__full | 0.9283 ± 0.0030 | 0.8273 | +0.0003 ± 0.0003 | 13/15 |
  | **baseline_logreg** (selected) | 0.9280 ± 0.0031 | 0.8266 | reference | – |
  | random_forest_rs07__base | 0.9201 ± 0.0036 | 0.8089 | −0.0078 ± 0.0015 | 0/15 |

  The selected model scores 0.9282 on the selection folds and 0.9280 on fresh folds, so there is no measurable winner's-curse effect. It is also an untuned model.
- **Caveats.**
  - The nested loop does not re-run the stage-3 feature choices: the capital band count/leaf floor and min_frequency, which were picked on repeated CV of this same training split. The plateau in `features_ablation.csv` (the next settings are within 0.0002) suggests this costs ≤ about 0.001.
  - The nested loop also does not include the untuned default rows or the R3 tie-break, but neither changes the estimate materially.
- **Expected hold-out.** About 0.928 ROC-AUC, normally within ±0.006 (2 SD), and the plan treats ±0.01 as normal. If the hold-out exceeds about 0.94 or falls below about 0.915, that warrants investigation.

## Reproduction
- `selected_model.build_selected_pipeline()` reproduces the table row exactly: 0.928164 vs 0.928164. The script asserts this from the written `selection.json`.
- After the run, only the *wording* of `selection.json["reason"]` was corrected. It had named "logreg_sharedprep" as the pool's family, but the pool is complexity level 1, i.e. both LR variants. The template in `04_model.py` was fixed to match. No number, rule or selection changed.

Artifacts: `04_model.py`, `selected_model.py`, `selection.json`, `cv_results.csv`, `nested_cv.csv`, `cv_finalists_repeated.csv`, `search_summary.json`, `model.md`, `verdicts/04_model.json`.
