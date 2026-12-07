# Model card: Adult income >50K (`baseline_logreg`)

**Model.** Logistic regression (L2, C=1, `max_iter=2000`, seed 42) on the stage-3 "full" feature set, built as one sklearn Pipeline: `features.make_features()` → `dsagents.build_preprocessor()` → `LogisticRegression`.
- "full" means in-fold supervised capital-gain/loss bands, in-fold age and hours splines, and no `fnlwgt` or `education` string.
- Decision threshold: **0.39** (maximum out-of-fold F1, 0.7287, on the training split).
- Rebuild with `selected_model.build_selected_pipeline()`. *(selection.json, model.md)*

**Intended use.** Benchmarking and teaching only. It shows how well 1994 census demographic and employment attributes rank people by income above $50K. **It is not for decisions about individuals** (credit, hiring, benefits or similar). *(00_plan.md)*

**Data.** OpenML `adult` v2 (1994 US Census extract).
- 48,842 raw rows; 52 exact duplicates removed, leaving 48,790. 23.94% are positive. *(data_meta.json)*
- Stratified 80/20 split, seed 42: 39,032 train / 9,758 test. test_hash `89339050…`. *(split.json)*
- Missing values (workclass, occupation, native-country) are kept as their own level.

**Metrics (hold-out, n = 9,758, used once).** *(holdout_metrics.json, holdout_summary.json)*

| metric | value |
|---|---|
| ROC-AUC (primary) | **0.9241** (95% CI 0.9184–0.9298); CV 0.9282 ± 0.0032 |
| PR-AUC | **0.8139** (95% CI 0.7997–0.8279); CV 0.8267 ± 0.0057 |
| at threshold 0.39 | accuracy 0.8603, balanced accuracy 0.8158, precision 0.6995, recall 0.7303, F1 0.7146 |
| calibration | Brier 0.0913, log-loss 0.2867 |
| dummy baseline | ROC-AUC 0.5000, PR-AUC 0.2394 |
| **conservative, no capital-gain/loss** | ROC-AUC **0.8901**, PR-AUC **0.7027** |

The post-audit attributes the small drop from CV to hold-out to sampling variation (audit_post.md).

**Limitations.** *(holdout.md, holdout_groups.json, eda.md, audit_pre.md, audit_post.md)*
- **Capital-gain/loss are near-target proxies.** They are components of the income being predicted, and the 99,999 top-code is 202/202 positive in training. Read 0.8901 as the demographics-and-employment-only score.
- **HistGB was passed over by a simplicity rule.** It is slightly better on hold-out: +0.0026 ROC-AUC (CI +0.0010 to +0.0042) and +0.0068 PR-AUC.
- **The rule's timing is not provable.** The files cannot show that the selection rule was fixed before the CV results.
- **Per-group recall differs at the single threshold.** It is Female 0.634 vs Male 0.747, and Black 0.630 vs White 0.737. This is reported descriptively, with no causal claim. Amer-Indian-Eskimo and Other have too few positives (9 and 10) to interpret.
- **Removing sex would not remove the information.** Sex is recoverable from the other features (AUC 0.936).
- **The data is three decades old.** It is 1994 census data and reflects the social and economic patterns of that time. The model is not valid for current populations.
