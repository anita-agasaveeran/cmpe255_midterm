"""Stage 5 (titanic): pre-hold-out leakage audit.

Run from repo root:  PYTHONPATH=src:runs/titanic .venv/bin/python runs/titanic/05_audit_pre.py
Writes runs/titanic/audit_pre.json (via dsagents.run_audit). Extra checks below only print.
Hold-out labels are never read; run_audit uses test FEATURES only (adversarial validation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from dsagents import load_dataset, load_train, run_audit, stratified_cv, make_model_pipeline

DATASET, STAGE, SEED = "titanic", "pre", 42
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR))
import selected_model as S  # noqa: E402

X, y, _ = load_dataset(DATASET)
y = y.astype(int)
pipe = S.build_selected_pipeline()
sel = S.load_selection()

report = run_audit(X=X, y=y, run_dir=RUN_DIR, model=pipe, dataset=DATASET, stage=STAGE, seed=SEED)
print("AUTOMATED VERDICT:", report["verdict"])
for f in report["findings"]:
    print(f"  [{f['severity']:8s}] {f['check']:26s} {f['status']:5s} {f['detail']}")

# ---- extra 1: the rebuilt pipeline reproduces the CV score claimed in selection.json
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
auc = cross_val_score(S.build_selected_pipeline(), X_train, y_train, cv=stratified_cv(SEED), scoring="roc_auc")
print(f"EXTRA rebuild CV ROC-AUC = {auc.mean():.4f} +/- {auc.std():.4f}  (selection.json: "
      f"{sel['cv_primary_mean']} +/- {sel['cv_primary_std']})")

# ---- extra 2: single-feature probe on ENGINEERED columns (features step refit inside each fold)
F = S.load_features_module()
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class Pick(BaseEstimator, TransformerMixin):
    def __init__(self, col=None):
        self.col = col

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        return pd.DataFrame(X)[[self.col]]


from sklearn.pipeline import Pipeline  # noqa: E402

eng_cols = list(F.make_features().fit_transform(X_train).columns)
scores = {}
for c in eng_cols:
    feats = Pipeline([("f", F.make_features()), ("pick", Pick(c))])
    p = make_model_pipeline(DecisionTreeClassifier(max_depth=3, random_state=SEED), features=feats)
    scores[c] = float(np.mean(cross_val_score(p, X_train, y_train, cv=stratified_cv(SEED, 3), scoring="roc_auc")))
print("EXTRA engineered single-feature AUCs:", json.dumps(dict(sorted(scores.items(), key=lambda kv: -kv[1])), indent=0))
