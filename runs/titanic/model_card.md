# Model card: `logreg_default__full` (Titanic survival)

**Model.** `make_features()` ("full") → `make_preprocessor(scale=True)` → `LogisticRegression(max_iter=2000, random_state=42)`: L2 with C=1, 36 inputs, decision threshold 0.38 (`selection.json`, `model.md`). It is rebuilt by `selected_model.build_selected_pipeline()`.

**Intended use.** Teaching and benchmarking only. It shows which passenger attributes known at boarding predicted survival on the RMS Titanic (`00_plan.md`). **Not for use** in any real decision about people, such as insurance, evacuation or triage. It encodes the 1912 "women and children first" norm and class-based access.

**Data.** OpenML `titanic` v1: 1,309 passengers, 0 duplicates, and the post-outcome columns `boat` and `body` dropped. The positive rate is 0.382 (`data_meta.json`). Stratified 80/20 split with seed 42: 1,047 train / 262 test, test_hash `4094a03d…4b70` (`split.json`). Features: title, sex × class, log fare, family size and bucket, deck (rare levels grouped), ticket group size, title-median age plus a missing flag, and embarked. All are fitted inside the Pipeline, with no target encoding (`features.md`).

**Metrics** (primary ROC-AUC; `cv_results.csv`, `selection.json`, `holdout.md`):

| | ROC-AUC | PR-AUC | Brier | accuracy | recall | precision |
|---|---|---|---|---|---|---|
| CV, 5-fold (threshold 0.5) | 0.8517 ± 0.0289 | 0.8274 | 0.1403 | 0.7956 | 0.6550 | 0.7803 |
| Hold-out, n=262 (threshold 0.38) | 0.8978 [0.851, 0.936] | 0.8681 | 0.1157 | 0.8397 | 0.8200 | 0.7736 |
| `baseline_logreg` hold-out (threshold 0.5) | 0.8976 | 0.8673 | 0.1157 | 0.8473 | 0.7800 | 0.8125 |
| `baseline_dummy_prior` hold-out | 0.5000 | 0.3817 | 0.2360 | 0.6183 | 0.0000 | 0.0000 |

**Expected performance on new data: ROC-AUC about 0.85** (nested CV 0.8485, fresh 5×5 folds 0.8508). The hold-out score is above CV (+1.60 SD, inside the 2-SD band). The auditor attributes this to an easier test sample (`audit_post.md`).

**Limitations.**
- The model **ties `baseline_logreg`** (paired bootstrap ΔAUC 95% CI [-0.0005, +0.0012]), so it adds nothing over the baseline.
- The selection tie-break was added after the first CV results. It changed only which name was picked (`model.md`).
- The split is random, not grouped by ticket or family, so the estimates may be slightly optimistic for unseen travel groups (`audit_post.md`).
- `sex` and `pclass` are the dominant predictors. Per-group error rates are not reported in any artifact.
- The test set is small (262 rows).
- Both audits returned **go** (10/10 checks each; `audit_pre.json`, `audit_post.json`).
