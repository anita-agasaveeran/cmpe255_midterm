"""Stage 3b (titanic): CV evidence for each EDA feature hypothesis. TRAINING split only.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/titanic/03b_feature_ablation.py

Every variant is a full Pipeline (features -> preprocessor -> model), so each CV fold refits all
learned values. Folds: RepeatedStratifiedKFold 5x5 (seed 42), with the same folds for every variant, so
deltas against "full" are paired. Writes features_ablation.csv (NOT cv_results.csv, which belongs to
the modeler). The hold-out set is never loaded.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # HistGB thread overhead dominates on 1k rows

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from dsagents import TitanicFeatures, build_preprocessor, load_dataset, load_train, make_model_pipeline

SEED = 42
RUN_DIR = Path("runs/titanic")
spec = importlib.util.spec_from_file_location("titanic_features", RUN_DIR / "features.py")
F = importlib.util.module_from_spec(spec)
sys.modules["titanic_features"] = F
spec.loader.exec_module(F)

X, y, _ = load_dataset("titanic")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
y_train = y_train.astype(int)

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

# name -> (hypothesis, features factory, preprocessor factory(scale))
def P(scale):
    return F.make_preprocessor(scale=scale)
VARIANTS = {
    "full": ("selected", lambda: F.make_features(), P),
    "base_shared_prep": ("H11 ref", lambda: TitanicFeatures(), lambda scale: build_preprocessor(scale=scale)),
    "base": ("H1/H9/H10 floor", lambda: TitanicFeatures(), P),
    "full_shared_prep": ("H11", lambda: F.make_features(fare_by_class=False),
                         lambda scale: build_preprocessor(scale=scale)),
    "full_no_fare_by_class": ("H11", lambda: F.make_features(fare_by_class=False), P),
    "full_no_rare_grouping": ("H6", lambda: F.make_features(),
                              lambda scale: F.make_preprocessor(scale=scale, min_frequency=None)),
    # remove one selected hypothesis from "full"
    "full_no_sex_pclass": ("H2", lambda: F.make_features(sex_pclass=False), P),
    "full_no_log_fare": ("H3", lambda: F.make_features(log_fare=False), P),
    "full_no_family_bucket": ("H5", lambda: F.make_features(family_bucket=False), P),
    "full_no_title_age": ("H7", lambda: F.make_features(title_age=False), P),
    "full_no_ticket_group": ("H8", lambda: F.make_features(ticket_group=False), P),
    # add one rejected hypothesis to "full"
    "full_plus_fare_per_person": ("H4", lambda: F.make_features(fare_per_person=True), P),
    "full_plus_has_cabin": ("H6", lambda: F.make_features(has_cabin=True), P),
    "full_plus_is_child": ("H7", lambda: F.make_features(is_child=True), P),
    "full_plus_home_dest_missing": ("H10", lambda: F.make_features(home_dest_missing=True), P),
    "full_drop_sibsp_parch": ("H12", lambda: F.make_features(drop_sibsp_parch=True), P),
}
for name in F.FEATURE_SETS:
    if name not in VARIANTS:
        VARIANTS[name] = ("feature set", F.FEATURE_SETS[name], P)

MODELS = {
    "logreg": (lambda: LogisticRegression(max_iter=2000, random_state=SEED), True),
    "hist_gb": (lambda: HistGradientBoostingClassifier(random_state=SEED), False),
}

# Scale-sensitive models only for the variants whose EDA rationale is about distances/margins
# (H3 log1p fare, H11 the 32-SD fare indicator).
DISTANCE_MODELS = {
    "knn15": (lambda: KNeighborsClassifier(n_neighbors=15), True),
    "svc_rbf": (lambda: SVC(kernel="rbf", random_state=SEED), True),
}
DISTANCE_VARIANTS = {"full", "full_no_log_fare", "full_shared_prep", "base", "base_shared_prep"}

scores: dict[tuple[str, str], np.ndarray] = {}
for vname, (hyp, feat, prep) in VARIANTS.items():
    models = dict(MODELS)
    if vname in DISTANCE_VARIANTS:
        models.update(DISTANCE_MODELS)
    for mname, (est, scale) in models.items():
        pipe = make_model_pipeline(est(), features=feat(), preprocessor=prep(scale))
        scores[(vname, mname)] = cross_val_score(pipe, X_train, y_train, cv=CV, scoring="roc_auc",
                                                 error_score="raise")

rows = []
for vname, (hyp, _, _) in VARIANTS.items():
    for mname in [m for (v, m) in scores if v == vname]:
        s = scores[(vname, mname)]
        d = s - scores[("full", mname)]
        rows.append({
            "variant": vname, "hypothesis": hyp, "model": mname,
            "cv_roc_auc_mean": s.mean(), "cv_roc_auc_std": s.std(),
            "delta_vs_full_mean": d.mean(), "delta_vs_full_std": d.std(),
            "folds_variant_better": int((d > 0).sum()), "n_folds": len(d),
        })
out = pd.DataFrame(rows)
out.to_csv(RUN_DIR / "features_ablation.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(4).to_string(index=False))
