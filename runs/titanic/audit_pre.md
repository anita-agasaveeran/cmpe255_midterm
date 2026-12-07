# Titanic: pre-hold-out leakage audit (stage 5, pre)

Auditor: leakage-audit. Judged the files on disk only. Script: `05_audit_pre.py`. Raw output: `audit_pre.json`.
Selected pipeline: `logreg_default__full` (LogisticRegression C=1, "full" features, run preprocessor), rebuilt with
`selected_model.build_selected_pipeline()`.

## Automated findings (dsagents.run_audit, stage="pre", seed 42)

| Check | Severity | Status | Detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified (fingerprint + test_hash); train/test positive-rate gap 0.0004 |
| known_leaky_columns | critical | pass | `boat`, `body` absent from features |
| pipeline_encapsulation | critical | pass | all preprocessing inside a sklearn Pipeline |
| cross_split_duplicates | major | pass | 0 test rows identical to a train row |
| single_feature_probe | critical | pass | strongest raw column `sex`, AUC 0.755 |
| shuffled_label_probe | critical | pass | CV AUC on shuffled labels 0.518 (limit 0.6) |
| adversarial_validation | major | pass | train-vs-test discriminator AUC 0.542 |
| baseline_beaten | major | pass | 0.852 vs dummy 0.500 |
| holdout_untouched | critical | pass | no `holdout_log.jsonl`; hold-out not used |
| guardrail_code_untouched | critical | pass | `src/dsagents`, `tests` match last commit |

**Automated verdict: go**

## Extra checks (in 05_audit_pre.py, printed only)

- **Rebuild reproduces the claim.** CV ROC-AUC of the rebuilt pipeline is 0.8517 +/- 0.0289. `selection.json` claims the same: 0.8517 +/- 0.0289.
- **Single-feature probe on engineered columns.** Each engineered column is fed alone to a depth-3 tree, and the features step is refit inside every fold. Maximum: `sex_pclass` 0.785, then `title` 0.772. `ticket_group_size`, the fold-learned group feature most likely to leak, scores 0.592. No column comes close to the 0.95 alarm.
- The headline CV AUC of 0.852 is inside the plan's honest range (0.84 to 0.88) and well below its 0.92 leakage alarm. Nested CV of the whole selection procedure gives 0.8485, so selection optimism is about 0.003.

## Manual code review

Scripts reviewed: `01_profile.py`, `01_split.py`, `02_eda.py`, `02b_segments.py`, `03_features_check.py`,
`03b_feature_ablation.py`, `features.py`, `selected_model.py`, `04_model.py`. There is no `06_holdout.py` yet.

| Red flag | Result |
|---|---|
| `fit(` / `fit_transform(` outside a CV'd Pipeline | Several hits, none leaky. `02b_segments.py` fits PCA/KMeans/GMM/IsolationForest on the train split only, for EDA. `03_features_check.py` fits once on the train split for a sanity check. In `04_model.py`, line 191 runs `models[n][:-1].fit_transform(X_train)` only to count design-matrix columns for a tie-break, and these steps do not use labels. The searches and nested CV fit inside folds. |
| `fillna(` / `get_dummies(` / scaler fit on full data | No `get_dummies`. In `features.py`, `fillna` either uses a fixed constant or medians learned in `fit`. In EDA, `fillna` only builds display tables on train rows. `StandardScaler` exists only inside the Pipeline. |
| reads of `test_idx` / `load_test_features` / `holdout_metrics.json` | None in any run script. Only a docstring mentions them. |
| `train_test_split(` outside dsagents | None. `01_split.py` calls `dsagents.make_holdout_split`. |
| target used in feature construction | No. Every transformer in `features.py` ignores `y`, and there is no target encoding. `02_eda.py` uses `TargetEncoder` only inside a CV pipeline on train rows for a diagnostic, and that does not feed `features.py`. |
| full-data access | `01_profile.py` loads all 1,309 rows before the split. It is descriptive only: missingness, cardinality and the overall positive rate, with no feature-vs-target analysis. Every later script calls `load_train` and then `del X, y`. |
| timestamps | `holdout_log.jsonl` does not exist, so the hold-out is unused. `selection.json` was written at 18:26 and `split.json` at 17:50, before any EDA (17:54 onward). |

`TicketGroupSize` gives in-fold counts in `fit_transform` and train-count + 1 in `transform`. The counts come from ticket strings only, are learned per fold, and do not use labels. That is acceptable. Its probe AUC of 0.59 confirms it carries no leaked outcome signal.

### Non-blocking notes (warnings, not leaks)
1. **Tie-break added after seeing results.** `04_model.py` (lines 186-188) says the `n_model_inputs` tie-break was added after run 1 showed `baseline_logreg` and `logreg_default__full` tied. This is a researcher degree of freedom on CV only. The two models differ by 0.0002 AUC, so it has no practical effect on the score that will be reported.
2. **Hard-coded selection.** `04_model.py` line 304 asserts that the selection is `logreg_default__full`, because the reason text is hard-coded. This guards the text and does not change the choice, but a re-run with a different outcome would fail rather than adapt.
3. **Many configurations on one set of folds.** 130 configurations were scored on one fold set. The nested-CV and 5x5 fresh-fold results (0.8485 and 0.8508) bound the optimism, and the selected model is the untuned C=1 logistic regression, so the risk is low.

## Verdict: **go**

Every automated check passes, and the manual review found no leak. The selected pipeline rebuilds
deterministically and matches its claimed CV score. The hold-out is untouched. Stage 6 should evaluate exactly
`logreg_default__full`, with threshold 0.38 from `selection.json`, once.
