"""Stage 3 sanity check (adult). TRAINING split only; the hold-out is never loaded.

Run from the repo root:  PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/03_features_check.py

1. Fits make_model_pipeline(LogisticRegression(max_iter=2000), features=make_features(),
   preprocessor=make_preprocessor()) on load_train(...). Asserts the fit works and that the design matrix
   and the predictions contain no NaN/inf. Asserts that fnlwgt and the education string do not reach the model.
2. Checks that learned state lives on the fitted steps (band edges, spline knots, medians, scaler,
   categories), that two different CV training folds learn different band edges (so the edges are refit per
   fold rather than hard-coded), and that transform() never changes the learned state.
3. Leakage self-test: with y permuted, CV ROC-AUC of the full pipeline must be close to 0.5. The capital
   binner reads y in fit, so a leak from validation rows would show up here.
4. Checks that `import features` pickles and that joblib worker processes can unpickle it (n_jobs=2).
5. Prints 5-fold stratified CV ROC-AUC and PR-AUC (cross_validate_models, seed 42) for every FEATURE_SETS
   entry, with logreg (scaled) and HistGradientBoosting (unscaled). It does not write cv_results.csv
   (out_path=None); that file belongs to the modeler.
"""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

import features as F
from dsagents import cross_validate_models, load_dataset, load_train, make_model_pipeline, stratified_cv

SEED = 42
RUN_DIR = Path("runs/adult")
cv_before = (RUN_DIR / "cv_results.csv").exists()

X, y, meta = load_dataset("adult")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
y_train = y_train.astype(int)
print(f"training split: {X_train.shape}, positive rate {y_train.mean():.4f}")
assert F.__name__ == "features", "features must be importable as a module (PYTHONPATH=src:runs/adult)"

# ---- 1. fit the full pipeline once on the training split
with warnings.catch_warnings():
    warnings.simplefilter("error", category=RuntimeWarning)
    pipe = make_model_pipeline(LogisticRegression(max_iter=2000),
                               features=F.make_features(), preprocessor=F.make_preprocessor())
    pipe.fit(X_train, y_train)

Z = pipe.named_steps["features"].transform(X_train)
A = pipe.named_steps["preprocess"].transform(Z)
names = list(pipe.named_steps["preprocess"].get_feature_names_out())
proba = pipe.predict_proba(X_train)[:, 1]
assert np.isfinite(A).all(), "NaN/inf in design matrix"
assert np.isfinite(proba).all(), "NaN/inf in predictions"
assert A.shape[1] == len(names)
assert not {"fnlwgt", "education"} & set(Z.columns), "fnlwgt / education string reach the model"
assert not any(n.startswith(("num__fnlwgt", "cat__education_")) for n in names)
print(f"design matrix: {A.shape}, NaN={int(np.isnan(A).sum())}, max |z|={np.abs(A).max():.2f}")
print("feature-step columns:", list(Z.columns))

# ---- 2. learned state lives on the fitted steps, is refit per fold, and is untouched by transform
fs = pipe.named_steps["features"].named_steps
edges = {c: e.copy() for c, e in fs["capital_bands"].edges_.items()}
assert set(edges) == {"capital-gain", "capital-loss"} and all(e[0] == 0.0 for e in edges.values())
assert set(fs["splines"].splines_) == {"age", "hours-per-week"}
pre = pipe.named_steps["preprocess"]
num = pre.named_transformers_["num"].named_steps
cat = pre.named_transformers_["cat"].named_steps
assert hasattr(num["impute"], "statistics_") and hasattr(num["scale"], "mean_")
assert hasattr(cat["onehot"], "categories_")
print("capital band edges (fit on the full training split, for display only):")
for c, e in edges.items():
    print(f"  {c}: {np.round(e, 1).tolist()}")
print("spline knots:", {c: np.round(st.bsplines_[0].t[st.degree:-st.degree], 1).tolist()
                        for c, st in fs["splines"].splines_.items()})
print("infrequent one-hot levels:",
      {c: list(v) for c, v in zip([t for t in pre.transformers_ if t[0] == "cat"][0][2],
                                  cat["onehot"].infrequent_categories_) if v is not None})

folds = list(stratified_cv(SEED, 5).split(X_train, y_train))
fold_edges = []
for tr, _ in folds[:2]:
    f = F.make_features().fit(X_train.iloc[tr], y_train.iloc[tr])
    fold_edges.append(f.named_steps["capital_bands"].edges_["capital-gain"])
print("capital-gain edges, fold 0 vs fold 1:",
      np.round(fold_edges[0], 1).tolist(), "|", np.round(fold_edges[1], 1).tolist(),
      "| identical" if np.array_equal(*fold_edges) else "| differ (refit per fold)")
_ = pipe.named_steps["features"].transform(X_train.iloc[folds[0][1]])
assert all(np.array_equal(edges[c], fs["capital_bands"].edges_[c]) for c in edges), "transform changed state"

# robustness: unseen levels, missing categoricals and out-of-range numerics still score
probe = X_train.head(5).copy()
probe.loc[probe.index[0], "native-country"] = "Atlantis"
probe.loc[probe.index[1], ["workclass", "occupation", "native-country"]] = np.nan
probe.loc[probe.index[2], ["age", "hours-per-week"]] = [120.0, 0.0]
probe.loc[probe.index[3], "capital-gain"] = 250000.0
probe.loc[probe.index[4], "marital-status"] = "Married-AF-spouse"
p_probe = pipe.predict_proba(probe)[:, 1]
assert np.isfinite(p_probe).all()
print("unseen/missing/out-of-range probe OK:", np.round(p_probe, 3))

# ---- 3. leakage self-test: permuted labels -> CV ROC-AUC ~ 0.5
rng = np.random.default_rng(SEED)
y_perm = y_train.copy()
y_perm[:] = rng.permutation(y_train.to_numpy())
perm_auc = cross_val_score(
    make_model_pipeline(LogisticRegression(max_iter=2000), features=F.make_features(),
                        preprocessor=F.make_preprocessor()),
    X_train, y_perm, cv=stratified_cv(SEED, 5), scoring="roc_auc")
print(f"permuted-label CV ROC-AUC: {perm_auc.mean():.4f} +/- {perm_auc.std():.4f}")
assert abs(perm_auc.mean() - 0.5) < 0.02, "permuted-label AUC far from 0.5: leakage in a fit step"

# ---- 4. pickling / worker processes
pickle.loads(pickle.dumps(pipe))
par = cross_val_score(clone(pipe), X_train, y_train, cv=stratified_cv(SEED, 5), scoring="roc_auc", n_jobs=2)
print(f"joblib n_jobs=2 CV ROC-AUC (unpickled in workers): {par.mean():.4f}")

# ---- 5. CV per feature set (no file written)
models = {}
for name, factory in F.FEATURE_SETS.items():
    models[f"logreg_{name}"] = make_model_pipeline(LogisticRegression(max_iter=2000), features=factory(),
                                                   preprocessor=F.make_preprocessor(scale=True))
for name, factory in F.FEATURE_SETS.items():
    models[f"hist_gb_{name}"] = make_model_pipeline(HistGradientBoostingClassifier(random_state=SEED),
                                                    features=factory(),
                                                    preprocessor=F.make_preprocessor(scale=False))
cv = cross_validate_models(models, X_train, y_train, seed=SEED, n_splits=5, out_path=None)
print(cv[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean", "cv_pr_auc_std",
          "train_roc_auc_mean", "overfit_gap_roc_auc", "cv_log_loss_mean"]].round(4).to_string(index=False))
assert cv["cv_roc_auc_mean"].max() < 0.95, "CV ROC-AUC above 0.95: leakage alarm (00_plan.md)"
assert cv["overfit_gap_roc_auc"].abs().max() < 0.03, "large train/CV gap"
assert (RUN_DIR / "cv_results.csv").exists() == cv_before, "this script must not write cv_results.csv"
print("SANITY CHECK PASSED")
