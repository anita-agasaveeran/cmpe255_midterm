# Stage 7: post-hold-out leakage audit (titanic)

Auditor judged files on disk only. Script: `runs/titanic/07_audit_post.py` (wrote `audit_post.json`).
Hold-out labels were not indexed by the auditor. Hold-out numbers come from `holdout_metrics.json`.
`holdout_predictions.csv` (contains test `y_true`) was deliberately not opened.

## Automated checks (`run_audit(stage="post")`): verdict **go**

| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified; train/test positive-rate gap 0.0004 |
| known_leaky_columns | critical | pass | no boat/body |
| pipeline_encapsulation | critical | pass | preprocessing inside sklearn Pipeline |
| cross_split_duplicates | major | pass | 0 test rows identical to a train row |
| single_feature_probe | critical | pass | max raw column AUC 0.755 (sex) |
| shuffled_label_probe | critical | pass | shuffled-label CV AUC 0.518 |
| adversarial_validation | major | pass | train-vs-test AUC 0.542 |
| baseline_beaten | major | pass | 0.852 vs dummy 0.500 |
| holdout_used_once | critical | pass | 1 log entry, final_model == selection.json |
| guardrail_code_untouched | critical | pass | `git status src/dsagents tests` clean |

## Extra checks (printed by 07_audit_post.py)

| check | result |
|---|---|
| holdout_log.jsonl entries | 1 |
| logged final_model == selection.json | yes (`logreg_default__full`) |
| logged threshold == selection.json threshold | yes (0.38); metrics file records 0.38 for the final model. The automated check does not compare thresholds, so this was verified by hand |
| test_hash in log == split.json | yes (`4094a03d...4b70`) |
| lock == log entry; metrics timestamp == log | yes / yes |
| selection.json older than hold-out call | yes, by 386 s (features.py -1347 s, selected_model.py -915 s, 04_model.py -532 s, split.json -2579 s) |
| files modified after the call | only stage-6 outputs (metrics/log/lock/predictions/holdout.md/fig14-18/verdict 06), agent_log.md, and this audit's own files. No code, features, selection or split file changed afterwards |
| rebuilt pipeline CV ROC-AUC | 0.8517 +/- 0.0289, matches selection.json exactly |
| threshold provenance | `select_threshold_oof` on training split (dsagents/cv.py; 04_model.py line 211), before hold-out |

## Manual review of 06_holdout.py

- One call to `evaluate_on_holdout` (line 369). It is behind `check_preconditions()`, which refuses to run if the lock, log or metrics file exists, or if either pre-audit verdict is not `go`. The library function also refuses when a lock or log exists.
- Model and threshold come straight from `selection.json` (`sel["selected_model"]`, `sel["threshold"]`). There is no loop over candidates or thresholds, no refit after the call, and no write to `selection.json`.
- After the call it re-scores the same fitted models on the same rows for descriptive output: bootstrap CIs, figures, permutation importance, and the final model at 0.5 labelled "reference". Nothing feeds back into model or threshold choice. This is further descriptive use of test labels, not a second evaluation or a re-selection.
- `--dry-run` path uses training rows only and never calls `evaluate_on_holdout`.
- `holdout.md` has a hand-written "Interpretation" section appended about 38 s after the call. It is labelled as such, and its numbers agree with `holdout_metrics.json`.
- 04_model.py / features.py: no reads of `test_idx`, `load_test_features`, hold-out files, or `train_test_split`. Every learned value in features.py is fitted inside the Pipeline (TicketGroupSize counts from training tickets only; test rows get train_count+1, the same definition CV validation folds get). No target use.

## Is the hold-out gain plausible? (hold-out ROC-AUC 0.8978 vs CV 0.8517 +/- 0.0289)

Label-free / training-label-only evidence:

- **Sampling variation, size of the gap.** Stratified 100+/162- subsamples of the training OOF predictions give AUC mean 0.848, SD 0.023 (SD about 0.026 after finite-population correction). P(AUC >= 0.8978) = 1.5% uncorrected, roughly 3% after the correction. The Hanley-McNeil SE at n = 100/162 is 0.026, so z = +1.76. This is an upper-tail draw, unusual but not extreme.
- **The test feature mix is slightly easier (no labels used).** The model-implied AUC (labels drawn from predicted p) is 0.874 on test features vs 0.864 on training OOF, and mean |p - 0.5| is 0.316 vs 0.310. That accounts for about +0.01.
- **More training data at the final fit.** The final fit uses 1047 rows vs 838 per CV fold. That adds a small expected gain (well under +0.01 for a 36-input LR).
- **Not model-specific.** `baseline_logreg` rises by the same amount (0.8976). A favourable sample lifts every model together. A leak routed through the selected pipeline's own features would not lift the shared-preprocessor baseline in the same way.
- **The selection procedure biases the other way.** 130 CV configurations would bias the hold-out *down*, not up. Nested CV is 0.8485.
- **Leakage alternatives ruled out on disk.** No test-label path into training (split hash matches, 0 duplicates, adversarial 0.542, shuffled 0.518, no target use, all state fitted in Pipeline). No choice made after the test (single log entry; selection, threshold and code all predate the call).
- **Cherry-picking by a deleted-and-rerun hold-out** cannot be proven absent from mtimes alone. It would also have nothing to exploit. The split is frozen (hash matches), the model and threshold are fixed in a file written earlier, and LR is deterministic, so a rerun would reproduce the same AUC.
- **Residual caveat, not a leak.** The split is random, not grouped by ticket or family. Co-travellers appear in both train and test, as they also do across CV folds. This affects CV and hold-out equally, so it does not explain hold-out > CV. It may make both slightly optimistic for genuinely new passenger groups. The LR has no target encoding and too little capacity to memorise groups.

Conclusion: the most likely explanation is sampling luck, with a small contribution from an easier test feature mix and the larger final training set. Report the expected performance on new data as about 0.85 (CV / nested CV), not 0.90.

## Non-blocking notes

1. `selection.json` still reads `"holdout_used": false`. It is stale, and the lock and log are the authoritative record. The orchestrator may annotate it. This stage did not edit it.
2. `holdout_predictions.csv` now stores test `y_true` alongside probabilities inside the run dir. No later stage may use it, the permutation importances, or the @0.5 reference numbers to re-tune or re-select.
3. `dsagents.check_holdout_used_once` compares the model name but not the threshold. The threshold was verified manually here.

## Verdict: **go**

Automated audit go (10/10 pass). The manual review found no leak, no second evaluation and no re-selection. The hold-out gain fits sampling variation plus small label-free explanations.
