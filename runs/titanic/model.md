# Titanic: model selection (stage 4, training split only)

**Code:** `04_model.py` (run with `PYTHONPATH=src .venv/bin/python runs/titanic/04_model.py`, about 4 min) and
`selected_model.py` (`build_selected_pipeline()` returns the unfitted selected pipeline from `selection.json`).
**Data:** the 1,047-row training split (positive rate 0.382). The hold-out was never loaded: no
`load_test_features`, no `evaluate_on_holdout`, and no reads of `test_idx`.
**CV:** `stratified_cv(42)`, which is 5-fold StratifiedKFold with shuffle and seed 42. It is the same folds for every row of
`cv_results.csv` and for every RandomizedSearchCV. Primary metric is ROC-AUC (from `00_plan.md`).

## Selected model
| field | value |
|---|---|
| selected_model | `logreg_default__full` |
| pipeline | `make_features()` ("full") -> `make_preprocessor(scale=True)` -> `LogisticRegression(max_iter=2000, random_state=42)` (L2, C=1) |
| design matrix | 36 columns |
| CV ROC-AUC | **0.8517 ± 0.0289** (train 0.8705, gap 0.019) |
| other CV metrics (threshold 0.5) | accuracy 0.796, balanced accuracy 0.769, precision 0.780, recall 0.655, F1 0.711, PR-AUC 0.827, Brier 0.1403, log-loss 0.445 |
| threshold | **0.38** from `select_threshold_oof` (max OOF F1 = 0.753 on the training split) |
| honest estimates | 25 fresh folds (5×5 repeated, different seeds): 0.8508 ± 0.0232. Nested CV of the whole "tune 5 families, pick best" procedure: 0.8485 ± 0.0263 |
| vs dummy | +0.352 (dummy 0.500 ± 0.000), about 12 CV SDs |
| vs baseline_logreg | −0.0002 at CV; paired on 25 fresh folds −0.0000 ± 0.0005, i.e. identical |

## Candidates tried (130 configurations, all in `cv_results.csv`)
- **Baselines** (`dsagents.baseline_models(features=make_features(), seed=42)`, shared preprocessor):
  `baseline_dummy_prior`, `baseline_logreg`.
- **Untuned defaults on the run's own preprocessor**: `logreg_default__{base,core,full}` (the fair counterpart
  of `baseline_logreg`), `random_forest_default__full` (400 trees), `hist_gb_default__full`,
  `svc_rbf_default__{full,base}` (base is included because stage 3 found untuned SVC slightly better on base),
  and `knn15_default__full`.
- **RandomizedSearchCV** (`cv=stratified_cv(42)`, `scoring="roc_auc"`, `random_state=42`). The feature set
  (base/core/full) was searched jointly with the hyperparameters in every family, because the stage-3 ablation showed
  that the best set depends on the model:
  - logreg: 20 iterations. C ~ logU(1e-3, 1e2), class_weight ∈ {None, balanced}.
  - kNN: 20 iterations. k ∈ [3, 60], weights, p ∈ {1, 2}.
  - SVC (RBF, probability=True): 25 iterations. C ~ logU(0.05, 50), gamma ~ logU(1e-3, 0.5).
  - random forest: 25 iterations. n_estimators {300, 500}, max_depth {None, 4, 6, 8, 12}, min_samples_leaf {1, 2, 4, 8},
    max_features {sqrt, 0.3, 0.5}, class_weight {None, balanced_subsample}.
  - HistGB: 30 iterations. learning_rate ~ logU(0.01, 0.3), max_iter {100, 200, 400}, max_leaf_nodes {7, 15, 31},
    max_depth {None, 3, 5}, min_samples_leaf {10, 20, 40}, l2 ~ logU(1e-3, 10).
- Every search candidate was re-scored with `cross_validate_models`, so all 120 search rows have the full metric set.
  The script asserts that the table reproduces each search score exactly (max deviation 0.0). No rows were dropped.

### Best per family (stratified_cv(42); fresh 5×5 folds; nested CV of the family's tuning)
| family | best config | features | CV ROC-AUC | gap | fresh 5×5 | Δ vs selected (paired, 25 folds) | nested CV (tuning procedure) |
|---|---|---|---|---|---|---|---|
| HistGB | `hist_gb_rs19__full` | full | 0.8601 ± 0.0270 | 0.067 | 0.8528 ± 0.0201 | +0.0020 ± 0.0126 (15/25) | 0.8459 ± 0.0330 |
| random forest | `random_forest_rs24__core` | core | 0.8581 ± 0.0314 | 0.063 | 0.8549 ± 0.0217 | +0.0040 ± 0.0134 (17/25) | 0.8514 ± 0.0340 |
| logreg (shared prep) | `baseline_logreg` | full | 0.8519 ± 0.0286 | 0.019 | 0.8509 ± 0.0231 | +0.0000 ± 0.0005 (11/25) | n/a (untuned) |
| **logreg (run prep)** | **`logreg_default__full`** | full | **0.8517 ± 0.0289** | **0.019** | **0.8508 ± 0.0232** | reference | 0.8488 ± 0.0264 (tuned LR) |
| kNN | `knn_rs11__full` (k=39, p=1, uniform) | full | 0.8446 ± 0.0271 | 0.016 | 0.8422 ± 0.0200 | −0.0086 ± 0.0131 (5/25) | 0.8427 ± 0.0337 |
| SVC RBF | `svc_rbf_rs15__full` (C=0.17, γ=0.011) | full | 0.8432 ± 0.0237 | 0.007 | 0.8444 ± 0.0202 | −0.0065 ± 0.0119 (9/25) | 0.8266 ± 0.0357 |
| dummy | `baseline_dummy_prior` | n/a | 0.5000 ± 0.0000 | 0 | n/a | n/a | n/a |

**Feature sets per family** (best row per set): LR full 0.8517 > core 0.8497 > base 0.8433, and kNN full 0.8446 > core 0.8398 >
base 0.8173. Both confirm the stage-3 finding that the engineered features help distance and linear models. For SVC, tuning
reverses the untuned stage-3 result (full 0.8432 > base 0.8364). The tree models are indifferent: RF core 0.8581, base 0.8553,
full 0.8529; HistGB full 0.8601, base 0.8551, core 0.8539. The spread is well inside one SD.

## Why logistic regression wins
1. **One-SD rule.** The top CV score is HistGB at 0.8601 ± 0.0270, so the band is ≥ 0.8331. **91 of the 129 non-dummy
   configurations fall in that band**, covering every family. The ranking among them is not resolvable on 1,047 rows. The
   pre-stated rule (prefer the simpler model when the difference is under one SD) therefore selects the simplest family in
   the band, which is logistic regression. The gap to the best tree model (0.008 at CV, 0.002–0.004 on fresh folds) is
   a fraction of the SD.
2. **The tie-breakers point the same way.** LR has the smallest train-vs-CV gap among competitive models (0.019, against
   0.063–0.085 for the top RF/HistGB configurations). Its calibration is on par with the best (Brier 0.1403 vs the minimum
   0.1398 for `hist_gb_rs26`; log-loss 0.445 vs 0.443). It is also the most stable choice under tuning: in nested CV the
   tuned LR family has optimism +0.002, against +0.004 for HistGB and +0.016 for SVC.
3. **Tuning did not help LR.** The best of the 20 searched LR configurations is 0.8512 (C = 2.6, balanced), below the
   untuned C = 1 (0.8517). The selected model therefore carries no hyperparameter-selection optimism of its own.
4. **Choosing within LR.** `baseline_logreg` (shared preprocessor) and `logreg_default__full` (run preprocessor) tie: 0.8519
   vs 0.8517, both 0.852 at 3 decimals, with a paired fresh-fold delta of 0.0000 ± 0.0005. With the full feature set,
   fare and age are already imputed inside the feature step. The two pipelines then differ only in deck encoding.
   The shared preprocessor keeps one-hot columns for decks G and T (n ≤ 3), giving 37 inputs. The run preprocessor groups
   them as "infrequent", giving 36 inputs. The tie-break is "fewer model inputs", then CV std, then gap.
   **Disclosure:** the first run of the script broke this tie on CV std (0.0286 vs 0.0289) and picked `baseline_logreg`.
   I added the "fewer inputs" key after seeing that the two differed by 0.0003 in std. That difference is meaningless, and
   the run preprocessor is the one stage 3 validated (probes, rare-level grouping). The change has no effect on the expected
   score, because the paired delta is 0.0000.
5. **Plan criteria (`00_plan.md`).** The model beats the dummy by a wide margin (+0.35) and matches `baseline_logreg`.
   CV 0.852 is inside the credible 0.84–0.88 range and far below the 0.92 leakage alarm.

**Runner-up, if a reviewer wants the maximum AUC:** `random_forest_rs24__core` is the most consistent challenger: +0.004
on fresh folds, better on 17/25 folds, and the best nested family (0.851). The edge is under one SD and comes with a 3× larger
overfit gap and a less interpretable model, so it does not clear the bar for the more complex model.

## Overfitting notes
- **LR:** train 0.871 vs CV 0.852 (gap 0.019). Strong regularisation (C ≤ 0.01) shrinks the gap to 0.004–0.008 but costs AUC
  (for example `logreg_rs04__full`, C = 0.0013: 0.8147). C = 1 is near the flat top of the curve.
- **Trees:** the untuned defaults overfit badly. `random_forest_default__full` has train 0.986, CV 0.841, gap 0.144.
  `hist_gb_default__full` has train 0.970, CV 0.844, gap 0.126. Tuning moved both towards shallower and more regularised
  settings (min_samples_leaf 8 and 40) and raised CV AUC by about 0.016, but the gaps remain 0.06–0.09.
- **kNN:** small k or distance weighting memorises the training fold (train AUC 0.999, gap up to 0.19). Those rows also have
  log-loss > 1, because they output probabilities of exactly 0 or 1. The search preferred k = 39 with uniform weights.
- **SVC:** at threshold 0.5, two search rows (`svc_rbf_rs03`, `rs13`) have accuracy 0.618 = the majority rate.
  `SVC.predict` uses the decision function, not the Platt probabilities, so these heavily regularised settings predict
  "died" for everyone even though their ROC-AUC is 0.82–0.83. This does not affect the ROC-AUC-based selection.
- **Nested-CV instability:** the hyperparameters and feature set chosen inside each outer fold change from fold to fold
  (`nested_cv.csv`). LR's C ranges over 0.09–2.6, and HistGB and RF switch between base, core and full. That is what a flat
  objective looks like. It is another reason not to trust a 0.008 CV lead.

## How optimistic is the selection?
130 configurations were scored on the same 5 folds, so the maximum of the table is biased upward:
| quantity | top-of-table HistGB | selected LR |
|---|---|---|
| score on `stratified_cv(42)` (selection folds) | 0.8601 | 0.8517 |
| same configuration on 25 fresh folds | 0.8528 (−0.007) | 0.8508 (−0.001) |
| nested CV of the family's tuning procedure | 0.8459 (−0.014) | 0.8488 (tuned LR, −0.003) |
| nested CV of "tune all 5 families, pick best inner score" | 0.8485 ± 0.0263 | n/a |

- Taking the table maximum would have overstated performance by about 0.007–0.014. The selected LR is barely optimistic
  (about 0.001–0.003), because it is an untuned default that was compared, not searched for.
- In the cross-family nested simulation, the inner "best" scores averaged 0.8528, while those picks scored 0.8485 on their
  outer folds. That is an optimism of about 0.004 for the procedure as a whole. The procedure picked RF in 3 of 5 outer folds,
  LR in 1 and HistGB in 1, so even the winning family is not stable.
- The stage-3 feature choices (about 20 variants) add a further optimism of ≤ 0.006, as noted in `features.md`.
- **Expected hold-out ROC-AUC:** about 0.85. A single 262-row hold-out has its own sampling SD of about 0.025, so the plan's
  "within 2 CV SDs" check corresponds to roughly 0.79–0.91. A hold-out above 0.92 would be a leakage alarm.

## Artifacts
`cv_results.csv` (130 rows: every metric's mean and std, train scores, overfit gap, plus family / feature_set / preprocessor /
stage / hyperparameters / search_rank columns), `nested_cv.csv`, `cv_finalists_repeated.csv`, `search_summary.json`,
`selection.json`, `selected_model.py`, `04_model.py`, `verdicts/04_model.json`.

## Full CV table (all 130 configurations, sorted by CV ROC-AUC, threshold 0.5 for acc/F1)
Hyperparameters show the non-fixed constructor arguments. All models use random_state = 42 where applicable, LR uses
max_iter 2000 (defaults) or 5000 (search), and SVC uses probability = True.

| # | model | family | features | stage | CV ROC-AUC | train AUC | gap | acc | F1 | PR-AUC | Brier | log-loss | hyperparameters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | hist_gb_rs19__full | hist_gb | full | random_search | 0.8601 ± 0.0270 | 0.9274 | 0.0673 | 0.8032 | 0.7244 | 0.8323 | 0.1404 | 0.4431 | l2_regularization=0.262, learning_rate=0.0627, max_depth=None, max_iter=100, max_leaf_nodes=31, min_samples_leaf=40 |
| 2 | hist_gb_rs16__full | hist_gb | full | random_search | 0.8598 ± 0.0217 | 0.9449 | 0.0851 | 0.8032 | 0.7284 | 0.8335 | 0.1427 | 0.4512 | l2_regularization=0.00301, learning_rate=0.113, max_depth=None, max_iter=100, max_leaf_nodes=15, min_samples_leaf=40 |
| 3 | random_forest_rs24__core | random_forest | core | random_search | 0.8581 ± 0.0314 | 0.9209 | 0.0628 | 0.7985 | 0.7357 | 0.8324 | 0.1450 | 0.4572 | class_weight=balanced_subsample, max_depth=12, max_features=0.5, min_samples_leaf=8, n_estimators=300 |
| 4 | random_forest_rs00__core | random_forest | core | random_search | 0.8556 ± 0.0315 | 0.9185 | 0.0629 | 0.8004 | 0.7164 | 0.8297 | 0.1423 | 0.4475 | class_weight=None, max_depth=12, max_features=sqrt, min_samples_leaf=4, n_estimators=300 |
| 5 | random_forest_rs13__base | random_forest | base | random_search | 0.8553 ± 0.0324 | 0.9233 | 0.0679 | 0.8042 | 0.7238 | 0.8275 | 0.1429 | 0.4500 | class_weight=None, max_depth=12, max_features=sqrt, min_samples_leaf=4, n_estimators=500 |
| 6 | hist_gb_rs13__base | hist_gb | base | random_search | 0.8551 ± 0.0243 | 0.9452 | 0.0900 | 0.7927 | 0.7083 | 0.8261 | 0.1427 | 0.4499 | l2_regularization=0.7, learning_rate=0.147, max_depth=5, max_iter=100, max_leaf_nodes=15, min_samples_leaf=40 |
| 7 | hist_gb_rs14__core | hist_gb | core | random_search | 0.8539 ± 0.0268 | 0.9285 | 0.0747 | 0.7975 | 0.7147 | 0.8219 | 0.1422 | 0.4507 | l2_regularization=0.00291, learning_rate=0.188, max_depth=3, max_iter=100, max_leaf_nodes=31, min_samples_leaf=40 |
| 8 | hist_gb_rs12__base | hist_gb | base | random_search | 0.8538 ± 0.0214 | 0.9716 | 0.1179 | 0.7918 | 0.7142 | 0.8205 | 0.1471 | 0.4677 | l2_regularization=0.00115, learning_rate=0.0422, max_depth=None, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40 |
| 9 | hist_gb_rs23__core | hist_gb | core | random_search | 0.8537 ± 0.0258 | 0.9401 | 0.0864 | 0.7956 | 0.7110 | 0.8258 | 0.1430 | 0.4509 | l2_regularization=0.001, learning_rate=0.0332, max_depth=5, max_iter=400, max_leaf_nodes=15, min_samples_leaf=40 |
| 10 | random_forest_rs20__core | random_forest | core | random_search | 0.8536 ± 0.0337 | 0.9043 | 0.0507 | 0.8023 | 0.7400 | 0.8295 | 0.1465 | 0.4601 | class_weight=balanced_subsample, max_depth=8, max_features=0.3, min_samples_leaf=8, n_estimators=300 |
| 11 | hist_gb_rs10__core | hist_gb | core | random_search | 0.8536 ± 0.0200 | 0.9333 | 0.0796 | 0.8023 | 0.7245 | 0.8272 | 0.1408 | 0.4470 | l2_regularization=0.02, learning_rate=0.0375, max_depth=3, max_iter=400, max_leaf_nodes=7, min_samples_leaf=20 |
| 12 | random_forest_rs16__base | random_forest | base | random_search | 0.8535 ± 0.0292 | 0.8987 | 0.0452 | 0.8023 | 0.7191 | 0.8281 | 0.1432 | 0.4507 | class_weight=None, max_depth=8, max_features=0.3, min_samples_leaf=8, n_estimators=300 |
| 13 | random_forest_rs18__core | random_forest | core | random_search | 0.8534 ± 0.0298 | 0.9806 | 0.1272 | 0.7984 | 0.7177 | 0.8225 | 0.1457 | 0.4714 | class_weight=None, max_depth=None, max_features=0.5, min_samples_leaf=2, n_estimators=500 |
| 14 | hist_gb_rs04__full | hist_gb | full | random_search | 0.8532 ± 0.0194 | 0.9576 | 0.1044 | 0.7909 | 0.7178 | 0.8256 | 0.1495 | 0.4873 | l2_regularization=0.0667, learning_rate=0.144, max_depth=5, max_iter=400, max_leaf_nodes=7, min_samples_leaf=40 |
| 15 | hist_gb_rs26__full | hist_gb | full | random_search | 0.8532 ± 0.0241 | 0.9245 | 0.0713 | 0.8004 | 0.7236 | 0.8295 | 0.1398 | 0.4441 | l2_regularization=0.016, learning_rate=0.0263, max_depth=None, max_iter=400, max_leaf_nodes=7, min_samples_leaf=20 |
| 16 | random_forest_rs21__core | random_forest | core | random_search | 0.8531 ± 0.0289 | 0.8948 | 0.0417 | 0.8071 | 0.7459 | 0.8267 | 0.1484 | 0.4642 | class_weight=balanced_subsample, max_depth=None, max_features=sqrt, min_samples_leaf=8, n_estimators=500 |
| 17 | random_forest_rs23__full | random_forest | full | random_search | 0.8529 ± 0.0328 | 0.9013 | 0.0483 | 0.8013 | 0.7392 | 0.8304 | 0.1457 | 0.4576 | class_weight=balanced_subsample, max_depth=8, max_features=0.3, min_samples_leaf=8, n_estimators=300 |
| 18 | random_forest_rs04__core | random_forest | core | random_search | 0.8529 ± 0.0326 | 0.9357 | 0.0828 | 0.7975 | 0.7333 | 0.8298 | 0.1449 | 0.4573 | class_weight=balanced_subsample, max_depth=8, max_features=0.5, min_samples_leaf=4, n_estimators=500 |
| 19 | random_forest_rs10__full | random_forest | full | random_search | 0.8526 ± 0.0319 | 0.9539 | 0.1014 | 0.8042 | 0.7350 | 0.8273 | 0.1448 | 0.4575 | class_weight=balanced_subsample, max_depth=12, max_features=0.3, min_samples_leaf=2, n_estimators=300 |
| 20 | random_forest_rs14__core | random_forest | core | random_search | 0.8523 ± 0.0328 | 0.9059 | 0.0536 | 0.7946 | 0.7335 | 0.8292 | 0.1454 | 0.4580 | class_weight=balanced_subsample, max_depth=6, max_features=0.5, min_samples_leaf=8, n_estimators=300 |
| 21 | random_forest_rs05__base | random_forest | base | random_search | 0.8522 ± 0.0294 | 0.9285 | 0.0763 | 0.7985 | 0.7162 | 0.8298 | 0.1422 | 0.4472 | class_weight=None, max_depth=6, max_features=0.5, min_samples_leaf=1, n_estimators=500 |
| 22 | hist_gb_rs09__core | hist_gb | core | random_search | 0.8520 ± 0.0234 | 0.9594 | 0.1073 | 0.7937 | 0.7133 | 0.8240 | 0.1449 | 0.4564 | l2_regularization=3.8, learning_rate=0.0764, max_depth=5, max_iter=200, max_leaf_nodes=31, min_samples_leaf=10 |
| 23 | baseline_logreg | logreg_sharedprep | full | baseline | 0.8519 ± 0.0286 | 0.8705 | 0.0187 | 0.7947 | 0.7091 | 0.8277 | 0.1402 | 0.4446 | defaults |
| 24 | **logreg_default__full** | logreg | full | default | 0.8517 ± 0.0289 | 0.8705 | 0.0188 | 0.7956 | 0.7108 | 0.8274 | 0.1403 | 0.4449 | defaults |
| 25 | random_forest_rs19__base | random_forest | base | random_search | 0.8515 ± 0.0324 | 0.9346 | 0.0831 | 0.7994 | 0.7372 | 0.8265 | 0.1458 | 0.4588 | class_weight=balanced_subsample, max_depth=8, max_features=0.5, min_samples_leaf=4, n_estimators=500 |
| 26 | hist_gb_rs02__core | hist_gb | core | random_search | 0.8513 ± 0.0200 | 0.9468 | 0.0955 | 0.7956 | 0.7157 | 0.8226 | 0.1424 | 0.4557 | l2_regularization=0.773, learning_rate=0.243, max_depth=3, max_iter=100, max_leaf_nodes=7, min_samples_leaf=20 |
| 27 | hist_gb_rs28__core | hist_gb | core | random_search | 0.8513 ± 0.0270 | 0.9253 | 0.0740 | 0.7937 | 0.7057 | 0.8208 | 0.1428 | 0.4511 | l2_regularization=0.133, learning_rate=0.0459, max_depth=3, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40 |
| 28 | logreg_rs17__full | logreg | full | random_search | 0.8512 ± 0.0296 | 0.8725 | 0.0213 | 0.8051 | 0.7519 | 0.8269 | 0.1464 | 0.4628 | C=2.61, class_weight=balanced |
| 29 | hist_gb_rs17__full | hist_gb | full | random_search | 0.8511 ± 0.0291 | 0.9175 | 0.0664 | 0.7937 | 0.7121 | 0.8286 | 0.1412 | 0.4464 | l2_regularization=0.0106, learning_rate=0.0115, max_depth=5, max_iter=400, max_leaf_nodes=15, min_samples_leaf=20 |
| 30 | hist_gb_rs03__core | hist_gb | core | random_search | 0.8511 ± 0.0304 | 0.9216 | 0.0705 | 0.7927 | 0.7069 | 0.8269 | 0.1415 | 0.4457 | l2_regularization=0.00107, learning_rate=0.0108, max_depth=5, max_iter=400, max_leaf_nodes=31, min_samples_leaf=20 |
| 31 | hist_gb_rs08__core | hist_gb | core | random_search | 0.8508 ± 0.0297 | 0.9145 | 0.0637 | 0.7908 | 0.7028 | 0.8259 | 0.1420 | 0.4466 | l2_regularization=0.154, learning_rate=0.0188, max_depth=5, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20 |
| 32 | hist_gb_rs05__base | hist_gb | base | random_search | 0.8508 ± 0.0269 | 0.8950 | 0.0443 | 0.7889 | 0.6954 | 0.8233 | 0.1406 | 0.4445 | l2_regularization=0.269, learning_rate=0.0179, max_depth=5, max_iter=200, max_leaf_nodes=7, min_samples_leaf=20 |
| 33 | random_forest_rs06__base | random_forest | base | random_search | 0.8507 ± 0.0285 | 0.8914 | 0.0407 | 0.7966 | 0.7125 | 0.8258 | 0.1438 | 0.4516 | class_weight=None, max_depth=6, max_features=0.3, min_samples_leaf=8, n_estimators=500 |
| 34 | logreg_rs03__full | logreg | full | random_search | 0.8504 ± 0.0241 | 0.8669 | 0.0165 | 0.7928 | 0.7070 | 0.8260 | 0.1403 | 0.4427 | C=0.198, class_weight=None |
| 35 | logreg_rs00__full | logreg | full | random_search | 0.8503 ± 0.0289 | 0.8718 | 0.0215 | 0.7928 | 0.7071 | 0.8258 | 0.1411 | 0.4494 | C=9.61, class_weight=None |
| 36 | random_forest_rs01__core | random_forest | core | random_search | 0.8503 ± 0.0307 | 0.9009 | 0.0507 | 0.7908 | 0.7046 | 0.8287 | 0.1422 | 0.4469 | class_weight=None, max_depth=6, max_features=sqrt, min_samples_leaf=2, n_estimators=300 |
| 37 | logreg_rs10__full | logreg | full | random_search | 0.8503 ± 0.0239 | 0.8667 | 0.0165 | 0.7928 | 0.7070 | 0.8259 | 0.1403 | 0.4427 | C=0.191, class_weight=None |
| 38 | logreg_rs01__full | logreg | full | random_search | 0.8502 ± 0.0288 | 0.8718 | 0.0215 | 0.7928 | 0.7071 | 0.8258 | 0.1411 | 0.4492 | C=7.92, class_weight=None |
| 39 | random_forest_rs03__base | random_forest | base | random_search | 0.8501 ± 0.0294 | 0.8924 | 0.0422 | 0.8042 | 0.7435 | 0.8216 | 0.1497 | 0.4674 | class_weight=balanced_subsample, max_depth=8, max_features=sqrt, min_samples_leaf=8, n_estimators=300 |
| 40 | logreg_rs02__full | logreg | full | random_search | 0.8498 ± 0.0234 | 0.8664 | 0.0166 | 0.7927 | 0.7078 | 0.8252 | 0.1405 | 0.4430 | C=0.169, class_weight=None |
| 41 | random_forest_rs08__core | random_forest | core | random_search | 0.8498 ± 0.0296 | 0.8926 | 0.0429 | 0.8042 | 0.7230 | 0.8276 | 0.1430 | 0.4490 | class_weight=None, max_depth=6, max_features=sqrt, min_samples_leaf=4, n_estimators=300 |
| 42 | logreg_default__core | logreg | core | default | 0.8497 ± 0.0287 | 0.8686 | 0.0189 | 0.8013 | 0.7187 | 0.8247 | 0.1408 | 0.4451 | defaults |
| 43 | hist_gb_rs06__core | hist_gb | core | random_search | 0.8494 ± 0.0303 | 0.8996 | 0.0502 | 0.7994 | 0.7034 | 0.8294 | 0.1407 | 0.4444 | l2_regularization=0.0348, learning_rate=0.0106, max_depth=3, max_iter=400, max_leaf_nodes=31, min_samples_leaf=10 |
| 44 | hist_gb_rs21__core | hist_gb | core | random_search | 0.8493 ± 0.0292 | 0.8955 | 0.0462 | 0.7965 | 0.7004 | 0.8263 | 0.1407 | 0.4443 | l2_regularization=0.067, learning_rate=0.021, max_depth=3, max_iter=200, max_leaf_nodes=31, min_samples_leaf=20 |
| 45 | logreg_rs19__core | logreg | core | random_search | 0.8488 ± 0.0209 | 0.8627 | 0.0139 | 0.7994 | 0.7441 | 0.8224 | 0.1486 | 0.4629 | C=0.0902, class_weight=balanced |
| 46 | random_forest_rs11__core | random_forest | core | random_search | 0.8488 ± 0.0352 | 0.9638 | 0.1151 | 0.7927 | 0.7225 | 0.8243 | 0.1456 | 0.4603 | class_weight=balanced_subsample, max_depth=8, max_features=0.5, min_samples_leaf=1, n_estimators=300 |
| 47 | random_forest_rs15__core | random_forest | core | random_search | 0.8487 ± 0.0334 | 0.9609 | 0.1123 | 0.7956 | 0.7081 | 0.8234 | 0.1438 | 0.4569 | class_weight=None, max_depth=8, max_features=0.5, min_samples_leaf=1, n_estimators=300 |
| 48 | hist_gb_rs24__base | hist_gb | base | random_search | 0.8485 ± 0.0158 | 0.9652 | 0.1167 | 0.7947 | 0.7163 | 0.8164 | 0.1484 | 0.4805 | l2_regularization=0.087, learning_rate=0.105, max_depth=3, max_iter=400, max_leaf_nodes=31, min_samples_leaf=20 |
| 49 | random_forest_rs02__base | random_forest | base | random_search | 0.8482 ± 0.0269 | 0.8842 | 0.0360 | 0.8013 | 0.7241 | 0.8203 | 0.1452 | 0.4558 | class_weight=None, max_depth=6, max_features=sqrt, min_samples_leaf=8, n_estimators=300 |
| 50 | logreg_rs15__core | logreg | core | random_search | 0.8477 ± 0.0296 | 0.8696 | 0.0219 | 0.7975 | 0.7148 | 0.8237 | 0.1417 | 0.4494 | C=11, class_weight=None |
| 51 | logreg_rs14__core | logreg | core | random_search | 0.8475 ± 0.0303 | 0.8708 | 0.0233 | 0.8023 | 0.7478 | 0.8239 | 0.1477 | 0.4660 | C=55.5, class_weight=balanced |
| 52 | hist_gb_rs07__full | hist_gb | full | random_search | 0.8473 ± 0.0289 | 0.9075 | 0.0602 | 0.7994 | 0.7186 | 0.8259 | 0.1405 | 0.4450 | l2_regularization=0.00494, learning_rate=0.0378, max_depth=3, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20 |
| 53 | hist_gb_rs22__full | hist_gb | full | random_search | 0.8465 ± 0.0327 | 0.8788 | 0.0323 | 0.7985 | 0.7047 | 0.8205 | 0.1426 | 0.4510 | l2_regularization=3.84, learning_rate=0.0295, max_depth=None, max_iter=100, max_leaf_nodes=7, min_samples_leaf=40 |
| 54 | hist_gb_rs27__core | hist_gb | core | random_search | 0.8463 ± 0.0321 | 0.9151 | 0.0688 | 0.7898 | 0.6892 | 0.8173 | 0.1540 | 0.4828 | l2_regularization=0.0441, learning_rate=0.0112, max_depth=None, max_iter=100, max_leaf_nodes=31, min_samples_leaf=20 |
| 55 | hist_gb_rs25__base | hist_gb | base | random_search | 0.8452 ± 0.0282 | 0.8851 | 0.0399 | 0.7965 | 0.7030 | 0.8177 | 0.1428 | 0.4512 | l2_regularization=0.0412, learning_rate=0.0125, max_depth=3, max_iter=200, max_leaf_nodes=31, min_samples_leaf=20 |
| 56 | hist_gb_rs00__full | hist_gb | full | random_search | 0.8450 ± 0.0343 | 0.9111 | 0.0661 | 0.8023 | 0.7203 | 0.8191 | 0.1464 | 0.4621 | l2_regularization=1.54, learning_rate=0.0187, max_depth=None, max_iter=100, max_leaf_nodes=31, min_samples_leaf=20 |
| 57 | knn_rs11__full | knn | full | random_search | 0.8446 ± 0.0271 | 0.8609 | 0.0163 | 0.7861 | 0.6840 | 0.8062 | 0.1474 | 0.4619 | n_neighbors=39, p=1, weights=uniform |
| 58 | hist_gb_default__full | hist_gb | full | default | 0.8441 ± 0.0217 | 0.9703 | 0.1262 | 0.7937 | 0.7264 | 0.8175 | 0.1556 | 0.5150 | defaults |
| 59 | logreg_rs08__base | logreg | base | random_search | 0.8433 ± 0.0214 | 0.8567 | 0.0134 | 0.7928 | 0.7195 | 0.8160 | 0.1451 | 0.4560 | C=0.421, class_weight=None |
| 60 | random_forest_rs12__base | random_forest | base | random_search | 0.8433 ± 0.0229 | 0.8737 | 0.0305 | 0.8023 | 0.7279 | 0.8187 | 0.1458 | 0.4575 | class_weight=None, max_depth=4, max_features=0.3, min_samples_leaf=8, n_estimators=500 |
| 61 | svc_rbf_rs15__full | svc_rbf | full | random_search | 0.8432 ± 0.0237 | 0.8505 | 0.0073 | 0.7851 | 0.6861 | 0.8125 | 0.1491 | 0.4624 | C=0.166, gamma=0.0114 |
| 62 | logreg_default__base | logreg | base | default | 0.8429 ± 0.0225 | 0.8574 | 0.0146 | 0.8013 | 0.7338 | 0.8163 | 0.1455 | 0.4574 | defaults |
| 63 | random_forest_rs22__base | random_forest | base | random_search | 0.8425 ± 0.0270 | 0.8783 | 0.0358 | 0.8052 | 0.7321 | 0.8212 | 0.1445 | 0.4544 | class_weight=None, max_depth=4, max_features=0.3, min_samples_leaf=1, n_estimators=500 |
| 64 | knn_rs15__full | knn | full | random_search | 0.8424 ± 0.0292 | 0.9006 | 0.0583 | 0.7927 | 0.7030 | 0.7922 | 0.1486 | 1.1761 | n_neighbors=9, p=2, weights=uniform |
| 65 | random_forest_rs17__full | random_forest | full | random_search | 0.8424 ± 0.0240 | 0.8720 | 0.0297 | 0.8071 | 0.7429 | 0.8226 | 0.1504 | 0.4701 | class_weight=balanced_subsample, max_depth=4, max_features=sqrt, min_samples_leaf=2, n_estimators=500 |
| 66 | random_forest_rs07__base | random_forest | base | random_search | 0.8419 ± 0.0253 | 0.8742 | 0.0323 | 0.8033 | 0.7384 | 0.8157 | 0.1519 | 0.4746 | class_weight=balanced_subsample, max_depth=4, max_features=sqrt, min_samples_leaf=1, n_estimators=500 |
| 67 | random_forest_rs09__core | random_forest | core | random_search | 0.8417 ± 0.0227 | 0.8672 | 0.0255 | 0.8004 | 0.7361 | 0.8187 | 0.1532 | 0.4773 | class_weight=balanced_subsample, max_depth=4, max_features=sqrt, min_samples_leaf=8, n_estimators=300 |
| 68 | logreg_rs06__base | logreg | base | random_search | 0.8415 ± 0.0246 | 0.8579 | 0.0164 | 0.7908 | 0.7400 | 0.8143 | 0.1533 | 0.4740 | C=1.22, class_weight=balanced |
| 69 | logreg_rs18__base | logreg | base | random_search | 0.8414 ± 0.0240 | 0.8583 | 0.0168 | 0.7985 | 0.7318 | 0.8146 | 0.1464 | 0.4600 | C=14.7, class_weight=None |
| 70 | random_forest_default__full | random_forest | full | default | 0.8414 ± 0.0221 | 0.9855 | 0.1441 | 0.7851 | 0.7077 | 0.8034 | 0.1561 | 0.6893 | n_estimators=400 |
| 71 | logreg_rs05__core | logreg | core | random_search | 0.8412 ± 0.0151 | 0.8488 | 0.0077 | 0.7823 | 0.7309 | 0.8090 | 0.1622 | 0.5011 | C=0.0115, class_weight=balanced |
| 72 | knn_rs00__full | knn | full | random_search | 0.8405 ± 0.0287 | 0.8511 | 0.0105 | 0.7794 | 0.6727 | 0.8016 | 0.1502 | 0.4697 | n_neighbors=54, p=1, weights=uniform |
| 73 | hist_gb_rs11__base | hist_gb | base | random_search | 0.8398 ± 0.0250 | 0.9849 | 0.1451 | 0.7851 | 0.7084 | 0.8097 | 0.1573 | 0.5017 | l2_regularization=0.0133, learning_rate=0.0633, max_depth=None, max_iter=100, max_leaf_nodes=31, min_samples_leaf=10 |
| 74 | logreg_rs11__core | logreg | core | random_search | 0.8398 ± 0.0144 | 0.8467 | 0.0069 | 0.7832 | 0.6706 | 0.8079 | 0.1562 | 0.4879 | C=0.00996, class_weight=None |
| 75 | knn_rs07__core | knn | core | random_search | 0.8398 ± 0.0298 | 0.8538 | 0.0141 | 0.7813 | 0.6688 | 0.7996 | 0.1500 | 0.4707 | n_neighbors=46, p=1, weights=uniform |
| 76 | knn_rs01__full | knn | full | random_search | 0.8394 ± 0.0333 | 0.8975 | 0.0581 | 0.7946 | 0.6931 | 0.7891 | 0.1491 | 1.1185 | n_neighbors=10, p=1, weights=uniform |
| 77 | svc_rbf_rs07__full | svc_rbf | full | random_search | 0.8386 ± 0.0184 | 0.8450 | 0.0064 | 0.7784 | 0.6516 | 0.8060 | 0.1509 | 0.4652 | C=0.792, gamma=0.00134 |
| 78 | knn_rs16__full | knn | full | random_search | 0.8376 ± 0.0259 | 0.8588 | 0.0212 | 0.7765 | 0.6695 | 0.7962 | 0.1508 | 0.5349 | n_neighbors=37, p=2, weights=uniform |
| 79 | logreg_rs13__full | logreg | full | random_search | 0.8375 ± 0.0147 | 0.8444 | 0.0069 | 0.7822 | 0.6606 | 0.8045 | 0.1610 | 0.5002 | C=0.00712, class_weight=None |
| 80 | knn_rs03__full | knn | full | random_search | 0.8367 ± 0.0329 | 0.8868 | 0.0501 | 0.7908 | 0.7032 | 0.7940 | 0.1497 | 0.8399 | n_neighbors=13, p=2, weights=uniform |
| 81 | svc_rbf_rs22__base | svc_rbf | base | random_search | 0.8364 ± 0.0255 | 0.8442 | 0.0078 | 0.7803 | 0.7004 | 0.7961 | 0.1571 | 0.4862 | C=0.733, gamma=0.0054 |
| 82 | hist_gb_rs15__core | hist_gb | core | random_search | 0.8364 ± 0.0215 | 0.9787 | 0.1423 | 0.7823 | 0.7044 | 0.8099 | 0.1575 | 0.5269 | l2_regularization=0.02, learning_rate=0.12, max_depth=3, max_iter=400, max_leaf_nodes=31, min_samples_leaf=10 |
| 83 | svc_rbf_rs11__base | svc_rbf | base | random_search | 0.8363 ± 0.0196 | 0.8405 | 0.0042 | 0.7746 | 0.6577 | 0.8017 | 0.1540 | 0.4737 | C=1.12, gamma=0.00109 |
| 84 | hist_gb_rs29__full | hist_gb | full | random_search | 0.8359 ± 0.0205 | 0.9752 | 0.1393 | 0.7775 | 0.7049 | 0.8094 | 0.1647 | 0.5770 | l2_regularization=0.0093, learning_rate=0.154, max_depth=None, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20 |
| 85 | knn15_default__full | knn | full | default | 0.8354 ± 0.0333 | 0.8805 | 0.0451 | 0.7947 | 0.7056 | 0.7977 | 0.1495 | 0.8417 | n_neighbors=15 |
| 86 | knn_rs02__full | knn | full | random_search | 0.8350 ± 0.0283 | 0.8475 | 0.0126 | 0.7755 | 0.6683 | 0.7972 | 0.1518 | 0.4747 | n_neighbors=60, p=1, weights=uniform |
| 87 | svc_rbf_rs04__core | svc_rbf | core | random_search | 0.8350 ± 0.0163 | 0.8393 | 0.0043 | 0.7507 | 0.5328 | 0.7988 | 0.1573 | 0.4801 | C=0.217, gamma=0.0031 |
| 88 | svc_rbf_rs10__base | svc_rbf | base | random_search | 0.8348 ± 0.0261 | 0.8426 | 0.0078 | 0.7765 | 0.6832 | 0.8017 | 0.1527 | 0.4735 | C=0.0689, gamma=0.0436 |
| 89 | svc_rbf_rs16__core | svc_rbf | core | random_search | 0.8341 ± 0.0423 | 0.8556 | 0.0215 | 0.8080 | 0.7354 | 0.7960 | 0.1508 | 0.4744 | C=4.86, gamma=0.00694 |
| 90 | svc_rbf_rs06__base | svc_rbf | base | random_search | 0.8340 ± 0.0321 | 0.8449 | 0.0109 | 0.7803 | 0.6997 | 0.7943 | 0.1587 | 0.4918 | C=0.988, gamma=0.00611 |
| 91 | svc_rbf_rs17__core | svc_rbf | core | random_search | 0.8338 ± 0.0362 | 0.8489 | 0.0150 | 0.7985 | 0.7204 | 0.7985 | 0.1534 | 0.4790 | C=0.21, gamma=0.0341 |
| 92 | hist_gb_rs01__full | hist_gb | full | random_search | 0.8321 ± 0.0226 | 0.9754 | 0.1434 | 0.7775 | 0.6975 | 0.8086 | 0.1601 | 0.5433 | l2_regularization=0.00251, learning_rate=0.0477, max_depth=None, max_iter=400, max_leaf_nodes=15, min_samples_leaf=10 |
| 93 | svc_rbf_rs08__full | svc_rbf | full | random_search | 0.8314 ± 0.0395 | 0.8760 | 0.0446 | 0.7994 | 0.7129 | 0.7968 | 0.1506 | 0.4740 | C=1.17, gamma=0.132 |
| 94 | knn_rs09__full | knn | full | random_search | 0.8312 ± 0.0254 | 0.8432 | 0.0120 | 0.7698 | 0.6586 | 0.7916 | 0.1548 | 0.4829 | n_neighbors=49, p=2, weights=uniform |
| 95 | svc_rbf_default__full | svc_rbf | full | default | 0.8306 ± 0.0367 | 0.8685 | 0.0379 | 0.8023 | 0.7220 | 0.7977 | 0.1506 | 0.4736 | defaults |
| 96 | svc_rbf_rs13__base | svc_rbf | base | random_search | 0.8305 ± 0.0168 | 0.8353 | 0.0048 | 0.6180 | 0.0000 | 0.7866 | 0.1589 | 0.4885 | C=0.0558, gamma=0.0042 |
| 97 | svc_rbf_rs01__base | svc_rbf | base | random_search | 0.8304 ± 0.0485 | 0.8565 | 0.0260 | 0.8052 | 0.7361 | 0.7902 | 0.1513 | 0.4755 | C=3.09, gamma=0.016 |
| 98 | svc_rbf_default__base | svc_rbf | base | default | 0.8299 ± 0.0459 | 0.8755 | 0.0455 | 0.8042 | 0.7307 | 0.7908 | 0.1515 | 0.4758 | defaults |
| 99 | svc_rbf_rs00__full | svc_rbf | full | random_search | 0.8294 ± 0.0409 | 0.8587 | 0.0293 | 0.8080 | 0.7380 | 0.7999 | 0.1507 | 0.4733 | C=12.3, gamma=0.00313 |
| 100 | hist_gb_rs18__base | hist_gb | base | random_search | 0.8292 ± 0.0249 | 0.9915 | 0.1623 | 0.7784 | 0.7026 | 0.7920 | 0.1663 | 0.5701 | l2_regularization=0.00641, learning_rate=0.21, max_depth=None, max_iter=100, max_leaf_nodes=15, min_samples_leaf=10 |
| 101 | knn_rs10__full | knn | full | random_search | 0.8289 ± 0.0229 | 0.8418 | 0.0129 | 0.7736 | 0.6585 | 0.7904 | 0.1564 | 0.4878 | n_neighbors=54, p=2, weights=uniform |
| 102 | svc_rbf_rs02__full | svc_rbf | full | random_search | 0.8286 ± 0.0345 | 0.8534 | 0.0248 | 0.7583 | 0.5869 | 0.7850 | 0.1574 | 0.4865 | C=0.0747, gamma=0.218 |
| 103 | svc_rbf_rs20__full | svc_rbf | full | random_search | 0.8284 ± 0.0419 | 0.8582 | 0.0298 | 0.8061 | 0.7366 | 0.8023 | 0.1510 | 0.4738 | C=29.1, gamma=0.00173 |
| 104 | logreg_rs16__core | logreg | core | random_search | 0.8278 ± 0.0116 | 0.8337 | 0.0059 | 0.7555 | 0.6948 | 0.7916 | 0.1858 | 0.5590 | C=0.00308, class_weight=balanced |
| 105 | hist_gb_rs20__full | hist_gb | full | random_search | 0.8272 ± 0.0205 | 0.9696 | 0.1425 | 0.7756 | 0.6936 | 0.8067 | 0.1620 | 0.5651 | l2_regularization=0.00441, learning_rate=0.236, max_depth=None, max_iter=200, max_leaf_nodes=7, min_samples_leaf=10 |
| 106 | svc_rbf_rs05__base | svc_rbf | base | random_search | 0.8263 ± 0.0440 | 0.8791 | 0.0528 | 0.8080 | 0.7353 | 0.7919 | 0.1486 | 0.4681 | C=3.56, gamma=0.0448 |
| 107 | svc_rbf_rs24__base | svc_rbf | base | random_search | 0.8248 ± 0.0381 | 0.8498 | 0.0250 | 0.7946 | 0.7157 | 0.7772 | 0.1561 | 0.4854 | C=0.132, gamma=0.146 |
| 108 | knn_rs04__full | knn | full | random_search | 0.8246 ± 0.0307 | 0.9121 | 0.0875 | 0.7908 | 0.7056 | 0.7408 | 0.1609 | 1.4853 | n_neighbors=24, p=1, weights=distance |
| 109 | knn_rs19__core | knn | core | random_search | 0.8244 ± 0.0346 | 0.9987 | 0.1744 | 0.7946 | 0.7140 | 0.7341 | 0.1616 | 1.5483 | n_neighbors=31, p=1, weights=distance |
| 110 | knn_rs05__core | knn | core | random_search | 0.8231 ± 0.0325 | 0.9988 | 0.1756 | 0.7918 | 0.7089 | 0.7184 | 0.1616 | 1.4486 | n_neighbors=40, p=2, weights=distance |
| 111 | knn_rs17__core | knn | core | random_search | 0.8229 ± 0.0318 | 0.9988 | 0.1758 | 0.7908 | 0.7073 | 0.7167 | 0.1618 | 1.4185 | n_neighbors=42, p=2, weights=distance |
| 112 | svc_rbf_rs14__full | svc_rbf | full | random_search | 0.8228 ± 0.0372 | 0.8792 | 0.0564 | 0.8052 | 0.7223 | 0.7811 | 0.1491 | 0.4714 | C=5.61, gamma=0.0443 |
| 113 | svc_rbf_rs03__full | svc_rbf | full | random_search | 0.8217 ± 0.0397 | 0.8632 | 0.0415 | 0.6180 | 0.0000 | 0.7335 | 0.1637 | 0.5130 | C=0.0576, gamma=0.415 |
| 114 | knn_rs08__full | knn | full | random_search | 0.8212 ± 0.0280 | 0.8711 | 0.0499 | 0.7851 | 0.6964 | 0.7198 | 0.1637 | 1.2594 | n_neighbors=44, p=2, weights=distance |
| 115 | svc_rbf_rs19__core | svc_rbf | core | random_search | 0.8211 ± 0.0479 | 0.9056 | 0.0845 | 0.7965 | 0.7066 | 0.7620 | 0.1547 | 0.4853 | C=0.766, gamma=0.317 |
| 116 | knn_rs18__core | knn | core | random_search | 0.8194 ± 0.0304 | 0.9981 | 0.1786 | 0.7794 | 0.7011 | 0.7455 | 0.1672 | 2.1196 | n_neighbors=8, p=2, weights=distance |
| 117 | logreg_rs12__base | logreg | base | random_search | 0.8194 ± 0.0095 | 0.8235 | 0.0041 | 0.7220 | 0.4453 | 0.7746 | 0.1957 | 0.5799 | C=0.00171, class_weight=None |
| 118 | logreg_rs09__core | logreg | core | random_search | 0.8193 ± 0.0114 | 0.8253 | 0.0060 | 0.7469 | 0.6782 | 0.7804 | 0.1996 | 0.5897 | C=0.00171, class_weight=balanced |
| 119 | knn_rs14__base | knn | base | random_search | 0.8173 ± 0.0339 | 0.9987 | 0.1815 | 0.7851 | 0.7052 | 0.7133 | 0.1656 | 1.5412 | n_neighbors=28, p=1, weights=distance |
| 120 | svc_rbf_rs09__full | svc_rbf | full | random_search | 0.8169 ± 0.0433 | 0.8820 | 0.0651 | 0.7975 | 0.7188 | 0.7429 | 0.1590 | 0.4961 | C=0.702, gamma=0.451 |
| 121 | logreg_rs04__full | logreg | full | random_search | 0.8147 ± 0.0127 | 0.8200 | 0.0053 | 0.7440 | 0.6701 | 0.7735 | 0.2067 | 0.6049 | C=0.00127, class_weight=balanced |
| 122 | knn_rs06__base | knn | base | random_search | 0.8136 ± 0.0284 | 0.9987 | 0.1852 | 0.7803 | 0.6980 | 0.6973 | 0.1684 | 1.4024 | n_neighbors=35, p=2, weights=distance |
| 123 | logreg_rs07__core | logreg | core | random_search | 0.8115 ± 0.0121 | 0.8168 | 0.0053 | 0.7096 | 0.3939 | 0.7703 | 0.2008 | 0.5907 | C=0.00108, class_weight=None |
| 124 | knn_rs12__base | knn | base | random_search | 0.8111 ± 0.0272 | 0.9987 | 0.1876 | 0.7755 | 0.6963 | 0.7220 | 0.1724 | 1.9023 | n_neighbors=11, p=1, weights=distance |
| 125 | knn_rs13__base | knn | base | random_search | 0.8089 ± 0.0280 | 0.9987 | 0.1898 | 0.7803 | 0.7017 | 0.7141 | 0.1704 | 1.6313 | n_neighbors=16, p=2, weights=distance |
| 126 | svc_rbf_rs21__full | svc_rbf | full | random_search | 0.8064 ± 0.0399 | 0.8899 | 0.0835 | 0.7956 | 0.7176 | 0.7343 | 0.1621 | 0.5036 | C=1.83, gamma=0.393 |
| 127 | svc_rbf_rs18__base | svc_rbf | base | random_search | 0.7955 ± 0.0428 | 0.9287 | 0.1332 | 0.7698 | 0.6820 | 0.7625 | 0.1670 | 0.5130 | C=40.5, gamma=0.124 |
| 128 | svc_rbf_rs23__base | svc_rbf | base | random_search | 0.7939 ± 0.0441 | 0.9194 | 0.1255 | 0.7803 | 0.6963 | 0.7225 | 0.1686 | 0.5182 | C=2.88, gamma=0.403 |
| 129 | svc_rbf_rs12__base | svc_rbf | base | random_search | 0.7904 ± 0.0375 | 0.9305 | 0.1401 | 0.7660 | 0.6771 | 0.7525 | 0.1697 | 0.5200 | C=39.4, gamma=0.152 |
| 130 | baseline_dummy_prior | dummy | full | baseline | 0.5000 ± 0.0000 | 0.5000 | 0.0000 | 0.6180 | 0.0000 | 0.3820 | 0.2361 | 0.6651 | strategy=prior |
