# Adult: post-hold-out audit (stage 7)

Auditor judged the files on disk only. Hold-out labels were not read: `07_audit_post.py` passes `y` only to
`run_audit` / `load_train` (split fingerprint + training rows) and uses `load_test_features` (features only) for the
test rows. All hold-out numbers below come from `holdout_metrics.json`, `holdout_groups.json` and `holdout_summary.json`.

**Verdict: go**

## Automated checks (`run_audit(stage="post")` -> `audit_post.json`)

| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified; train/test positive-rate gap 0.0000; test_hash 89339050... (= split.json = audit_pre.json = holdout log) |
| known_leaky_columns | critical | pass | no known post-outcome columns |
| pipeline_encapsulation | critical | pass | preprocessing inside the sklearn Pipeline |
| cross_split_duplicates | major | warn | 2 test rows (0.02%) identical to a train row (same as pre-audit; negligible) |
| single_feature_probe | critical | pass | strongest raw column `relationship` AUC 0.778 |
| shuffled_label_probe | critical | pass | 0.498 (<= 0.6) |
| adversarial_validation | major | pass | train-vs-test AUC 0.499 |
| baseline_beaten | major | pass | baseline_logreg CV 0.928 vs dummy 0.500 |
| holdout_used_once | critical | pass | exactly one log entry; final model on test = CV selection |
| guardrail_code_untouched | critical | pass | `src/dsagents`, `tests` match last commit |

## Extra checks (`07_audit_post.py`, printed only)

| # | check | result |
|---|---|---|
| E1 | Single use and chronology | 1 log line. lock == log == metrics header. final_model `baseline_logreg` and threshold 0.39 equal selection.json. models_scored = {baseline_logreg, baseline_dummy_prior, ref_no_capital, ref_hist_gb_default__full}. File ages relative to the call (04:33:37 UTC): selection.json -491 s, cv_results.csv -887 s, selected_model.py -1768 s, features.py -2250 s, split.json -4092 s, 06_holdout.py -42 s, audit_pre.json -289 s. **selection.json predates the hold-out log.** |
| E2 | 06_holdout.py static review | One `= evaluate_on_holdout(` call site. `FINAL` and `THRESH` assigned once, from selection.json, guarded by asserts (`holdout_used is False`). No write to selection.json; no `to_csv` / `np.save`. Post-call code only recomputes metrics in memory on the same fitted models and asserts they equal the guardrail's output (tol 1e-12). Dry mode splits training fold 0 only and refuses to write to runs/adult. Real mode refuses to write elsewhere. |
| E3 | Rebuild of the selected model | `build_selected_pipeline()` gives LogisticRegression with hyperparameters equal to selection.json. Training-only `select_threshold_oof` reproduces **threshold 0.39, OOF F1 0.7287**. Pooled OOF ROC-AUC 0.9282 / PR-AUC 0.8267 equals the CV figures. |
| E4 | Hold-out metrics internally consistent | For all 4 models, confusion counts sum to 9,758 with 2,336 positives (= split positive rate x n_test). Precision, recall and accuracy recompute exactly from the counts. The selected model is at 0.39; the others are at 0.5, as `evaluate_on_holdout` defines. |
| E5 | Per-group metrics | Group sizes match counts from test features. Across sex and race, positives sum to 2,336, TP to 1,706 and predicted positives to 2,439, all equal to the overall confusion. Per-group precision and positive-prediction rate are consistent. Amer-Indian-Eskimo (9 positives) and Other (10) are flagged as small. |
| E6 | Plausibility vs CV | Training-only sampling SD for a 9,758-row test set (bootstrap of OOF predictions): ROC-AUC 0.0028, PR-AUC 0.0066. Selected model: ROC gap -0.0041 (z = -1.33), PR gap -0.0128 (z = -1.81), both inside 2 SD. All three non-dummy models drop together (dROC -0.0033 to -0.0041, dPR -0.0113 to -0.0128, dBrier +0.002 to +0.003). |
| E7 | No labels on disk | No per-row arrays, CSVs of 1,000+ rows, pickles, npy or parquet files in runs/adult. split.json holds indices and aggregate rates only, as written by the guardrail. No stray holdout_log/lock/metrics files or copies of the adult run dir were found in /tmp, the scratch area or the course folders. |

## Manual review

- **The hold-out was used exactly once, for the selection.json model and threshold.** The guardrail lock exists, the log has a single line, and its timestamp equals that of holdout_metrics.json. selection.json (20:25:26 local) and 06_holdout.py (20:32:55) are older than the call (20:33:37). split.json, features.py and selected_model.py were not modified after the call.
- **No re-selection or threshold change.** The threshold came from training OOF and reproduces (E3). The selected model is the dsagents `baseline_logreg` configuration; 06 asserts max |dp| = 0 against the CV object.
- **Reference models.** `ref_no_capital` and `ref_hist_gb_default__full` were scored in the same single call. They are labelled "reference only" in holdout.md, the figures, the role table and verdicts/06_holdout.json. HGB beats the selected LR on hold-out (+0.0026 ROC-AUC, paired bootstrap CI +0.0010 to +0.0042). That is the same direction and size as in CV (+0.0019), and it is explicitly not acted on. Switching to HGB now would be test-set selection. Any future change of model would require a fresh run with a new hold-out, not this split.
- **Is the hold-out result plausible against CV?** Yes. Nothing beyond sampling variation is needed to explain it:
  - *Direction.* The hold-out is below CV. Leakage, test peeking or selection optimism push scores up, not down.
  - *Size.* Against a test-size sampling SD estimated from training data, the gaps are -1.33 SD (ROC-AUC) and -1.81 SD (PR-AUC). The ±2-SD PR-AUC "miss" in holdout_summary.json uses the 5-fold SD, which is the spread of individual fold scores, not the sampling SD of a 9.8k-row test sample.
  - *Shared drop.* The two reference models, which nothing was selected on, fall by nearly the same amounts. That points to a slightly harder test sample, not to optimism specific to the pick.
  - *Selection optimism ruled out.* Nested CV of the whole rule gives 0.9285 ± 0.0030 and fresh folds 0.9280. The pick is the untuned default LR.
  - *Distribution shift ruled out.* Adversarial AUC is 0.499, and the test and train positive rates are 0.23939 vs 0.23942.
  - *Training size cannot explain it.* The final model was trained on all 39,032 rows, vs 31.2k per CV fold, which would push the hold-out up if anything.
  - *Duplicates.* The 2 cross-split duplicate rows are negligible and could only inflate the score.
- **Per-group metrics** are computed on the same rows the guardrail scored, so stage-6 metric equality was asserted in code. They reconcile with the overall confusion (E5) and are presented as descriptive only, with small-group flags. Nothing was tuned on them.
- **Test labels** were used only in memory, by the guardrail and 06's descriptive post-call analysis (figures, groups, bootstrap). Nothing at row level was written (E7).

### Minor notes (non-blocking)

1. **holdout.md was hand-edited after the run.** It was written by 06 at about +7 s, but its mtime is +48 s, the same second as verdicts/06_holdout.json. The added section is "Interpretation (written after the single call; nothing was changed because of it)". It is disclosed in the text, its numbers match the JSONs, and the generated sections match the 06 template. This is a provenance note, not a leak.
2. **The 2-SD flag in holdout_summary.json is computed against the fold-level CV SD.** The E6 sampling SD is the more appropriate yardstick, and under it both gaps are within 2 SD. Reporting should headline the hold-out values (ROC-AUC 0.9241, PR-AUC 0.8139), not CV, as holdout.md already says.
3. **One causal phrase overreaches.** Interpretation item 7 ("those distributions reflect the 1994 pay gaps") goes beyond what descriptive per-group metrics show. The recall gaps at one global threshold are an observation, not a causal finding. Per-group ROC-AUC for the 9- and 10-positive race groups is as noisy as their recall and precision.
4. **selection.json still reads `"holdout_used": false`.** That is by design, since 06 must not edit it. holdout_lock.json and holdout_log.jsonl are the authoritative record.
5. **Optional fitted-model pickle.** 06_holdout.py has an optional `ADULT06_FITTED_PICKLE` env path that pickles fitted models (no labels). No such file exists in runs/adult.
6. **Carried over from the pre-audit.** That the selection rule was fixed before the results cannot be proven from disk, since runs/adult is untracked. Re-applying the rule gives the same, less flattering pick.

## Verdict

**go.** All automated checks pass (one known 0.02% duplicate warn). The hold-out was used once, after selection, for the selected model and the training-derived threshold. Nothing was re-selected, and no labels are on disk. The CV-to-hold-out drop is small, downward, shared by the unselected reference models, and consistent with sampling variation.
