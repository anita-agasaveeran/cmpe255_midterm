"""Stage 5 (adult): pre-hold-out leakage audit.

Run from repo root:  PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/05_audit_pre.py
Writes runs/adult/audit_pre.json (via dsagents.run_audit). Extra checks below only print.
Hold-out labels are never read; run_audit uses test FEATURES only (adversarial validation, duplicates).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from dsagents import load_dataset, load_train, make_model_pipeline, run_audit, stratified_cv

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")

DATASET, STAGE, SEED = "adult", "pre", 42
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR))
import features as F  # noqa: E402
import selected_model as S  # noqa: E402

X, y, _ = load_dataset(DATASET)
y = y.astype(int)
pipe = S.build_selected_pipeline()
sel = S.load_selection()
print("selected pipeline:", pipe)

report = run_audit(X=X, y=y, run_dir=RUN_DIR, model=pipe, dataset=DATASET, stage=STAGE, seed=SEED)
print("AUTOMATED VERDICT:", report["verdict"])
for f in report["findings"]:
    print(f"  [{f['severity']:8s}] {f['check']:26s} {f['status']:5s} {f['detail']}")
spf = [f for f in report["findings"] if f["check"] == "single_feature_probe"][0]
print("raw single-column AUCs:", json.dumps({k: round(v, 4) for k, v in spf["per_column_auc"].items()}))

X_train, y_train = load_train(X, y, RUN_DIR)
del X, y  # nothing below touches the hold-out
y_train = y_train.astype(int)

# ---- extra 1: rebuilt pipeline reproduces the CV score in selection.json
auc = cross_val_score(S.build_selected_pipeline(), X_train, y_train, cv=stratified_cv(SEED), scoring="roc_auc")
print(f"EXTRA1 rebuild CV ROC-AUC = {auc.mean():.6f} +/- {auc.std():.4f} "
      f"(selection.json {sel['cv_primary_mean']} +/- {sel['cv_primary_std']})")

# ---- extra 2: 5-fold shuffled-label probe on the selected pipeline (y-using CapitalBinner inside)
y_perm = pd.Series(np.random.default_rng(SEED + 1).permutation(y_train.to_numpy()), index=y_train.index)
perm = cross_val_score(clone(pipe), X_train, y_perm, cv=stratified_cv(SEED), scoring="roc_auc")
print(f"EXTRA2 shuffled-label 5-fold ROC-AUC = {perm.mean():.4f} +/- {perm.std():.4f}")

# ---- extra 3: y-confinement of CapitalBinner (the only feature step that reads y)
folds = list(stratified_cv(SEED).split(X_train, y_train))
tr, va = folds[0]
f_fold = F.make_features().fit(X_train.iloc[tr], y_train.iloc[tr])
f_all = F.make_features().fit(X_train, y_train)
e_fold = f_fold.named_steps["capital_bands"].edges_
e_all = f_all.named_steps["capital_bands"].edges_
print("EXTRA3 capital-gain edges (fold0 train) n=", len(e_fold["capital-gain"]),
      "| (full train) n=", len(e_all["capital-gain"]),
      "| identical" if np.array_equal(e_fold["capital-gain"], e_all["capital-gain"]) else "| differ (refit per fold)")
# transform must not need y and must not change state
before = {c: v.copy() for c, v in e_fold.items()}
_ = f_fold.transform(X_train.iloc[va])
assert all(np.array_equal(before[c], f_fold.named_steps["capital_bands"].edges_[c]) for c in before)
# transform output of validation rows must be invariant to the validation labels
Xa = f_fold.transform(X_train.iloc[va])
print("EXTRA3 transform(validation) needs no y; state unchanged:", True, "| columns:", Xa.shape[1])
# reference: in-fold score of the full pipeline (bands refit on each training fold)
lr_in = cross_val_score(S.build_selected_pipeline(), X_train, y_train, cv=stratified_cv(SEED), scoring="roc_auc").mean()
print(f"EXTRA3 in-fold full pipeline ROC-AUC = {lr_in:.4f}")


# ---- extra 4: single-feature probe on ENGINEERED columns (feature step refit in each fold)
class Pick(BaseEstimator, TransformerMixin):
    def __init__(self, col=None):
        self.col = col

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        return pd.DataFrame(X)[[self.col]]


eng_cols = list(F.make_features().fit(X_train, y_train).transform(X_train.head(50)).columns)
scores = {}
for c in eng_cols:
    feats = Pipeline([("f", F.make_features()), ("pick", Pick(c))])
    p = make_model_pipeline(DecisionTreeClassifier(max_depth=3, random_state=SEED), features=feats)
    scores[c] = float(np.mean(cross_val_score(p, X_train, y_train, cv=stratified_cv(SEED, 3), scoring="roc_auc")))
print("EXTRA4 engineered single-feature AUCs:",
      json.dumps({k: round(v, 4) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])}))

# ---- extra 5: re-apply the selection rule (04_model.py docstring) to cv_results.csv independently
cv = pd.read_csv(RUN_DIR / "cv_results.csv")
cx = {"dummy": 0, "logreg_sharedprep": 1, "logreg": 1, "random_forest": 4, "hist_gb": 5}
el = cv[cv["role"].isin(["baseline", "candidate"]) & (cv["family"] != "dummy")].copy()
el["cx"] = el["family"].map(cx)
best = el.loc[el["cv_roc_auc_mean"].idxmax()]
floor = best["cv_roc_auc_mean"] - best["cv_roc_auc_std"]
band = el[el["cv_roc_auc_mean"] >= floor]
pool = band[band["cx"] == band["cx"].min()]
m = pool["cv_roc_auc_mean"].max()
ties = pool[pool["cv_roc_auc_mean"] >= m - 0.0005].sort_values(
    ["overfit_gap_roc_auc", "cv_pr_auc_mean", "model"], ascending=[True, False, True])
pick = ties.iloc[0]
dummy = cv.loc[cv["model"] == "baseline_dummy_prior", "cv_roc_auc_mean"].iloc[0]
print(f"EXTRA5 rule re-applied: best={best['model']} {best['cv_roc_auc_mean']:.4f} floor={floor:.4f} "
      f"band={len(band)} pool={len(pool)} ties={len(ties)} pick={pick['model']} "
      f"(selection.json: {sel['selected_model']}) R4={pick['cv_roc_auc_mean'] - dummy > pick['cv_roc_auc_std']}")
print("EXTRA5 tie table:\n", ties[["model", "family", "cv_roc_auc_mean", "overfit_gap_roc_auc", "cv_pr_auc_mean"]]
      .to_string(index=False))
print("EXTRA5 selected flag in csv:", cv.loc[cv["selected"], "model"].tolist(),
      "| hp match:", json.loads(cv.loc[cv["model"] == sel["selected_model"], "hyperparameters"].iloc[0]) == sel["hyperparameters"],
      "| feature_set match:", cv.loc[cv["model"] == sel["selected_model"], "feature_set"].iloc[0] == sel["feature_set"])
print("EXTRA5 max CV ROC-AUC in table:", round(float(cv["cv_roc_auc_mean"].max()), 4), "(alarm >= 0.95)")

# ---- extra 6: conservative no_capital figure
abl = cv[cv["model"].str.contains("ABL_no_capital")][["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean"]]
print("EXTRA6 no_capital ablations:\n", abl.to_string(index=False))
print("EXTRA6 selection.json ablations_of_selected:", sel.get("ablations_of_selected"))
