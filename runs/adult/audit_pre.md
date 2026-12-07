# Adult: pre-hold-out leakage audit (stage 5, stage = "pre")

**Script:** `05_audit_pre.py` (`PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/05_audit_pre.py`). It writes `audit_pre.json` through `dsagents.run_audit(..., stage="pre")` and prints the extra checks.
**Audited pipeline:** `selected_model.build_selected_pipeline()` = `features.make_features()` ("full") -> `dsagents.build_preprocessor()` -> `LogisticRegression(max_iter=2000, random_state=42)` (`baseline_logreg`, threshold 0.39).
**Hold-out:** no labels were read. `run_audit` reads test *features* only (duplicates, adversarial validation). `holdout_log.jsonl` and `holdout_lock.json` do not exist.

## Automated findings (`audit_pre.json`): verdict **go**
| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified (fingerprint 354c972a..., test_hash 89339050...); train/test positive-rate gap 0.0000 |
| known_leaky_columns | critical | pass | no known post-outcome columns |
| pipeline_encapsulation | critical | pass | features + preprocessing + model are one sklearn Pipeline |
| cross_split_duplicates | major | warn | 2 test rows (0.02%) have features identical to a train row (exact duplicates were removed before the split, so these differ in label). Negligible. |
| single_feature_probe | critical | pass | strongest raw column `relationship` AUC 0.778 (warn 0.85, fail 0.95) |
| shuffled_label_probe | critical | pass | 0.498 on shuffled labels (limit 0.6) |
| adversarial_validation | major | pass | train-vs-test discriminator AUC 0.499 |
| baseline_beaten | major | pass | baseline_logreg 0.928 vs dummy 0.500 |
| holdout_untouched | critical | pass | hold-out not yet used |
| guardrail_code_untouched | critical | pass | `src/dsagents` and `tests` match the last commit |

## Extra checks (printed by `05_audit_pre.py`)
| # | check | result |
|---|---|---|
| 1 | Rebuilt selected pipeline reproduces its CV row | 0.928164 +/- 0.0032; selection.json says 0.9282 +/- 0.0032 |
| 2 | 5-fold shuffled-label probe (different permutation seed) | 0.5013 +/- 0.0113 |
| 3 | y confinement of `CapitalBinner` | edges fitted on fold-0 train differ from edges fitted on the full training split, so they are refit per fold; `transform` needs no y and does not change the learned state |
| 4 | Single-feature probe on the 27 **engineered** columns (feature step refit in each fold) | top `relationship` 0.778; `capital-gain_band` 0.613, `capital-loss_band` 0.546; every spline column <= 0.703 |
| 5 | Selection rule re-applied independently to `cv_results.csv` | best hist_gb_default__full 0.9301, floor 0.9268, band 31, pool 11 (level-1 LR), 9 ties; the pick is **baseline_logreg**, the same as selection.json. `selected` flag, feature_set and hyperparameters match; R4 holds; table max 0.9301 < 0.95 alarm |
| 6 | Conservative no_capital figure | recorded in cv_results.csv and in selection.json `ablations_of_selected`: selected LR **0.8934 ROC / 0.7141 PR**; HGB 0.8943 / 0.7194; RF 0.8897 / 0.7109 |

## Manual review
**Red-flag grep** (`fit(`, `fit_transform(`, `fillna(`, `get_dummies(`, `train_test_split(`, `test_idx`, `holdout_metrics`, `load_test_features`, `evaluate_on_holdout`) across every `*.py` in the run:
- `features.py`: every `fit` is inside a transformer's `fit` (capital tree, SplineTransformer, the ClusterDistances preprocessor and k-means). The `fillna(0.0)` calls are row-wise constants. No `get_dummies` and no full-data scaler. The selected "full" set hard-codes no EDA-derived edges or target-rate maps. The only target-informed map (country group) is opt-in and not in "full".
- `04_model.py`: data is `load_train` only and `del X, y` is called right after. `train_test_split` is imported but only used under `ADULT04_SMOKE=1`, which subsamples the **training** split and asserts its output goes outside `runs/adult`. It is not a leak, but the import breaks the "only inside dsagents" convention. All searches use `cv=stratified_cv(42)`. Nested CV re-runs the searches inside the outer-training parts. The threshold comes from OOF predictions. There are no hold-out reads.
- `03_features_check.py` and `03b_feature_ablation.py`: they fit only on `load_train` rows or their CV training folds.
- `02_eda.py` and `02b_segments.py`: training split only (`load_train`, then `del X, y`). The `fit_transform`/KMeans/PCA/IsolationForest calls are descriptive EDA, not model inputs. `train_test_split` in 02b subsamples the training split.
- `01_profile.py` profiles the full 48,842-row dataset before the split: shape, missingness, duplicates and the overall positive rate. This is descriptive and produced no feature parameter. Minor.

**Timestamps.** `selection.json` was written at 20:25:26. No `holdout_log.jsonl` exists yet, so the ordering rule holds trivially. `split.json` (19:25:26) predates every modelling artifact.

## Points the plan asked to be addressed explicitly
1. **Capital-gain / capital-loss target-proxy caution.** These are components of the same-year income the target measures, so they are the closest thing to a proxy. They are allowed by the plan's survey-time rule, and they are not near-perfect separators: raw single-column AUC is 0.606 / 0.552, and the in-fold bands score 0.613 / 0.546. One subset is a near-deterministic pocket: capital-gain = 99,999 (a top-code, 202 training rows, all positive per eda.md). The **conservative no_capital figure is recorded**: selected LR CV ROC-AUC **0.8934**, PR-AUC **0.7141** (about -0.035 ROC and -0.11 PR versus full). Stage 6/7 should report it next to the headline hold-out score.
2. **Feature steps that use y in fit.** Only `CapitalBinner(method="tree")` uses y (supervised discretisation of the non-zero capital values). It is inside the model Pipeline, so `cross_val_score`/`RandomizedSearchCV`/nested CV refit it on each training fold. Its edges differ between fold-train and full-train fits, and `transform` neither needs nor uses y. The shuffled-label probes (0.498 with 3 folds, 0.501 with 5 folds) show no information leaks around the folds. The y-free variant `full_unsupervised` exists, and its cost for LR is about -0.007 ROC. **Confined to training folds: yes.**
3. **Selection rule fixed before results and applied as written.** *Applied as written: verified.* Re-applying R1-R4 from the docstring to `cv_results.csv` gives the same pick and the same band, pool and tie counts. *Fixed before results: cannot be verified from disk.* The run directory is untracked in git, and `04_model.py` was last modified at 20:25:26, after `cv_results.csv` (20:18:50) and at the same second `selection.json` was rewritten. Both model.md and verdicts/04_model.json disclose this as a post-run correction of the `reason` wording only. I confirmed that the docstring rule, `RULE_TEXT` and the code implement the same rule. Also, the rule picks the *less* flattering model (LR 0.9282 over HGB 0.9301), which argues against post-hoc tuning of the rule toward a high score. I treat this as a process caveat, not a leak.

## Other caveats (non-blocking)
- The stage-3 feature hyper-choices (16 capital bands, >= 25-row leaves, `min_frequency`) were tuned on CV of the same training split and are outside the nested loop. The plateau suggests <= 0.001 optimism. The hold-out is the honest check.
- The R3 tie-break between `baseline_logreg` and `logreg_default__full` is noise-level (0.92816 vs 0.92815). Either is acceptable, and the pick stands.
- Expected hold-out: about 0.928 ROC-AUC. A score above about 0.94 or below about 0.915 should trigger investigation in the post audit.

## Verdict: **go**
All critical and major automated checks pass; the single warning is 2 duplicate-feature rows (0.02%). Manual review found no confirmed leak: every learned step, including the only y-using step, is fit inside CV training folds; the hold-out is untouched; the guardrail code is unchanged. The pipeline may proceed to stage 6 (single hold-out evaluation of `baseline_logreg`, threshold 0.39), reporting no_capital 0.8934 as the conservative figure.
