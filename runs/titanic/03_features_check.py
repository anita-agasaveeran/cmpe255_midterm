"""Stage 3 sanity check (titanic). TRAINING split only; the hold-out is never loaded.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/titanic/03_features_check.py

1. Fits make_model_pipeline(LogisticRegression(max_iter=2000), features=make_features(),
   preprocessor=make_preprocessor()) on load_train(...) and asserts the fit works and produces no NaN/inf
   in the design matrix or predictions.
2. Checks that every learned step stores its state in fit (on the fitted pipeline), and that no
   raw string / post-outcome column reaches the model.
3. Prints 5-fold stratified CV ROC-AUC (cross_validate_models, seed 42) for every FEATURE_SETS variant.
   It does not write cv_results.csv (out_path=None); that file belongs to the modeler.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from dsagents import cross_validate_models, load_dataset, load_train, make_model_pipeline

SEED = 42
RUN_DIR = Path("runs/titanic")
spec = importlib.util.spec_from_file_location("titanic_features", RUN_DIR / "features.py")
F = importlib.util.module_from_spec(spec)
sys.modules["titanic_features"] = F
spec.loader.exec_module(F)

cv_before = (RUN_DIR / "cv_results.csv").exists()

X, y, meta = load_dataset("titanic")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
y_train = y_train.astype(int)
assert not {"boat", "body"} & set(X_train.columns), "post-outcome columns present"
print(f"training split: {X_train.shape}, positive rate {y_train.mean():.3f}")

# ---- 1. fit the full pipeline once on the training split
with warnings.catch_warnings():
    warnings.simplefilter("error", category=RuntimeWarning)
    pipe = make_model_pipeline(LogisticRegression(max_iter=2000, random_state=SEED),
                               features=F.make_features(), preprocessor=F.make_preprocessor())
    pipe.fit(X_train, y_train)

Z = pipe.named_steps["features"].transform(X_train)
A = pipe.named_steps["preprocess"].transform(Z)
names = list(pipe.named_steps["preprocess"].get_feature_names_out())
proba = pipe.predict_proba(X_train)[:, 1]
assert np.isfinite(A).all(), "NaN/inf in design matrix"
assert np.isfinite(proba).all(), "NaN/inf in predictions"
assert A.shape[1] == len(names)
bad_cols = set(F.RAW_STRING_COLUMNS) | {"boat", "body"}
assert not bad_cols & set(Z.columns), f"raw/leaky columns reach the model: {bad_cols & set(Z.columns)}"
assert not any("missingindicator_fare" in n for n in names), "32-SD fare indicator still present"
print(f"design matrix: {A.shape}, NaN={int(np.isnan(A).sum())}, max |z|={np.abs(A).max():.2f}")
print("features:", names)

# ---- 2. learned state lives on the fitted steps (i.e. was learned in fit, refit per CV fold)
fs = pipe.named_steps["features"].named_steps
assert hasattr(fs["ticket_group"], "counts_")
assert hasattr(fs["fare_impute"], "group_medians_")
assert hasattr(fs["age_impute"], "group_medians_")
num = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps
assert hasattr(num["impute"], "medians_") and hasattr(num["scale"], "mean_")
print("age medians by title (learned in fit):",
      {k: round(v, 1) for k, v in fs["age_impute"].group_medians_.items()})
print("fare medians by pclass (learned in fit):",
      {k: round(v, 2) for k, v in fs["fare_impute"].group_medians_.items()})

# robustness: rows with missing embarked / fare / age / cabin (as in the hold-out) still score
probe = X_train.head(5).copy()
probe.loc[probe.index[0], "embarked"] = np.nan
probe.loc[probe.index[1], "fare"] = np.nan
probe.loc[probe.index[2], ["age", "cabin", "home.dest"]] = np.nan
probe.loc[probe.index[3], "ticket"] = "UNSEEN-TICKET-123"
probe.loc[probe.index[4], "name"] = "Doe, Jonkheer. John"
p_probe = pipe.predict_proba(probe)[:, 1]
assert np.isfinite(p_probe).all()
print("missing/unseen-value probe OK:", np.round(p_probe, 3))

# ---- 3. quick CV per feature set (no file written)
models = {
    f"logreg_{name}": make_model_pipeline(LogisticRegression(max_iter=2000, random_state=SEED),
                                          features=factory(), preprocessor=F.make_preprocessor())
    for name, factory in F.FEATURE_SETS.items()
}
cv = cross_validate_models(models, X_train, y_train, seed=SEED, n_splits=5, out_path=None)
print(cv[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "train_roc_auc_mean", "overfit_gap_roc_auc",
          "cv_accuracy_mean", "cv_log_loss_mean"]].round(4).to_string(index=False))
assert cv["cv_roc_auc_mean"].max() < 0.92, "CV ROC-AUC above 0.92: leakage alarm (00_plan.md)"
assert (RUN_DIR / "cv_results.csv").exists() == cv_before, "this script must not write cv_results.csv"
print("SANITY CHECK PASSED")
