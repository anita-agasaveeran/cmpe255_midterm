---
name: model-selection-cv
description: Compare a dummy baseline, a simple logistic regression and stronger models using stratified K-fold cross-validation on the training split, with multiple metrics, then select one model and a decision threshold without touching the hold-out set. Use for model comparison, hyperparameter tuning and threshold selection.
---

# Model Selection by Stratified CV

## Inputs
`features.py` (`make_features()`), the primary metric from `00_plan.md`, and the training split.

## Procedure
Write and run `runs/<dataset>/04_model.py`:
1. Candidates. Always include the baselines:
   ```python
   models = baseline_models(features=make_features(), seed=SEED)   # dummy + logistic regression
   models["random_forest"] = make_model_pipeline(RandomForestClassifier(n_estimators=400, random_state=SEED), features=make_features())
   models["hist_gb"]       = make_model_pipeline(HistGradientBoostingClassifier(random_state=SEED), features=make_features())
   # optional: SVC(probability=True), KNN, a stacking ensemble (all inside pipelines)
   ```
2. `cv = cross_validate_models(models, X_train, y_train, seed=SEED, out_path=RUN_DIR/"cv_results.csv")`.
   This uses 5-fold stratified CV and reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC,
   PR-AUC, Brier score and log-loss, with the standard deviation and the train-vs-CV gap.
3. Tuning (optional): use `RandomizedSearchCV` / `GridSearchCV` with `cv=stratified_cv(SEED)` on
   the training split only. Then re-run step 2 for the tuned model so it sits in the same table.
   Use an **outer** CV (nested) when the tuning grid is large.
4. Select **one** model by the primary metric. Use the standard deviation and the overfit gap to break ties, and prefer
   the simpler model when the difference is under one standard deviation.
5. Threshold: `t, f1 = select_threshold_oof(best_model, X_train, y_train, seed=SEED)`. The threshold
   comes from out-of-fold predictions, not the test set.
6. Write `selection.json` **before** any hold-out evaluation:
   ```json
   {"selected_model": "hist_gb", "primary_metric": "roc_auc", "threshold": 0.41,
    "cv_primary_mean": 0.87, "cv_primary_std": 0.01, "reason": "..."}
   ```
7. Write `model.md` covering the full CV table (every model tried), why the winner won, and the overfitting notes.

## Hard rules
- The hold-out set is not used for any decision. You have no access to it, and that is by design.
- The dummy baseline must stay in `cv_results.csv`. If the winner can't beat it, the verdict is `stop`.
- Don't drop "bad" runs from the table. Every configuration tried gets a row.

## Verdict → `verdicts/04_model.json`
`go` if `selection.json` exists and the winner beats the dummy by a margin larger than its CV
standard deviation. Otherwise `fix-first`.
