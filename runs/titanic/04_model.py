"""Stage 4 (titanic): model selection by stratified CV on the TRAINING split only.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/titanic/04_model.py

Outputs (all in runs/titanic/):
  cv_results.csv            one row per configuration tried (baselines, defaults, every RandomizedSearchCV
                            candidate), all from dsagents.cross_validate_models on stratified_cv(42)
  nested_cv.csv             nested CV (outer 5-fold, inner stratified_cv(42)) of each tuning procedure
  cv_finalists_repeated.csv finalists re-scored on fresh 5x5 repeated folds (paired deltas)
  selection.json            selected model, feature set, exact hyperparameters, OOF threshold

The hold-out set is never loaded: no load_test_features, no evaluate_on_holdout, no test_idx.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # HistGB thread overhead dominates on ~1k rows

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, cross_val_score

from dsagents import (
    baseline_models,
    cross_validate_models,
    load_dataset,
    load_train,
    select_threshold_oof,
    stratified_cv,
)

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
RUN_DIR = Path("runs/titanic")
PRIMARY = "roc_auc"

spec = importlib.util.spec_from_file_location("titanic_selected", RUN_DIR / "selected_model.py")
S = importlib.util.module_from_spec(spec)
sys.modules["titanic_selected"] = S
spec.loader.exec_module(S)
F = S.load_features_module()

# ----------------------------------------------------------------------------------------- data
X, y, _ = load_dataset("titanic")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y  # only the training split is kept in memory
y_train = y_train.astype(int)
print(f"train rows={len(X_train)}  positive rate={y_train.mean():.3f}")

FS_NAMES = ("base", "core", "full")

# Fixed (non-searched) constructor kwargs per family. Everything else is the sklearn default.
FIXED = {
    "logreg": {"max_iter": 5000, "random_state": SEED},
    "knn": {},
    "svc_rbf": {"probability": True, "random_state": SEED},
    "random_forest": {"random_state": SEED},
    "hist_gb": {"random_state": SEED},
}

# Moderate random-search spaces (model__ prefix added below). "features" is searched too, because the
# stage-3 ablation showed that the best feature set depends on the model family.
SPACES = {
    "logreg": ({"C": loguniform(1e-3, 1e2), "class_weight": [None, "balanced"]}, 20),
    "knn": ({"n_neighbors": randint(3, 61), "weights": ["uniform", "distance"], "p": [1, 2]}, 20),
    "svc_rbf": ({"C": loguniform(0.05, 50), "gamma": loguniform(1e-3, 0.5)}, 25),
    "random_forest": ({
        "n_estimators": [300, 500], "max_depth": [None, 4, 6, 8, 12], "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", 0.3, 0.5], "class_weight": [None, "balanced_subsample"],
    }, 25),
    "hist_gb": ({
        "learning_rate": loguniform(0.01, 0.3), "max_iter": [100, 200, 400], "max_leaf_nodes": [7, 15, 31],
        "max_depth": [None, 3, 5], "min_samples_leaf": [10, 20, 40], "l2_regularization": loguniform(1e-3, 10),
    }, 30),
}


def _py(v):
    """numpy scalar -> plain python (for JSON / hyperparameter dicts)."""
    if isinstance(v, np.generic):
        return v.item()
    return v


def make_search(family: str, cv) -> tuple[RandomizedSearchCV, dict]:
    space, n_iter = SPACES[family]
    fs_objs = [F.FEATURE_SETS[n]() for n in FS_NAMES]
    fs_lookup = {id(o): n for o, n in zip(fs_objs, FS_NAMES)}
    pipe = S.build_pipeline(family, "full", FIXED[family])
    dist = {"features": fs_objs, **{f"model__{k}": v for k, v in space.items()}}
    search = RandomizedSearchCV(
        pipe, dist, n_iter=n_iter, scoring=PRIMARY, cv=cv, random_state=SEED,
        n_jobs=-1, refit=True, error_score="raise",
    )
    return search, fs_lookup


def decode(params: dict, family: str, fs_lookup: dict) -> tuple[str, dict]:
    fs = fs_lookup[id(params["features"])]
    hp = dict(FIXED[family])
    hp.update({k.removeprefix("model__"): _py(v) for k, v in params.items() if k.startswith("model__")})
    return fs, hp


# ------------------------------------------------------------------- 1. candidate configurations
# meta[name] = dict(family, feature_set, preprocessor, stage, hyperparameters, ...)
models: dict = {}
meta: dict = {}

base = baseline_models(features=F.make_features(), seed=SEED)  # shared dsagents preprocessor
models.update(base)
meta["baseline_dummy_prior"] = dict(family="dummy", feature_set="full", preprocessor="shared", stage="baseline",
                                    hyperparameters={"strategy": "prior"})
meta["baseline_logreg"] = dict(family="logreg_sharedprep", feature_set="full", preprocessor="shared",
                               stage="baseline", hyperparameters={"max_iter": 2000, "random_state": SEED})


def add(name, family, fs, hp, stage, **extra):
    models[name] = S.build_pipeline(family, fs, hp)
    meta[name] = dict(family=family, feature_set=fs, preprocessor=S.FAMILIES[family][1], stage=stage,
                      hyperparameters=hp, **extra)


# Untuned defaults on the run's own preprocessor (fair comparison with baseline_logreg).
for fs in FS_NAMES:
    add(f"logreg_default__{fs}", "logreg", fs, {"max_iter": 2000, "random_state": SEED}, "default")
add("random_forest_default__full", "random_forest", "full", {"n_estimators": 400, "random_state": SEED}, "default")
add("hist_gb_default__full", "hist_gb", "full", {"random_state": SEED}, "default")
add("svc_rbf_default__full", "svc_rbf", "full", FIXED["svc_rbf"], "default")
add("svc_rbf_default__base", "svc_rbf", "base", FIXED["svc_rbf"], "default")
add("knn15_default__full", "knn", "full", {"n_neighbors": 15}, "default")

# ------------------------------------------------------------------- 2. moderate random search
search_summary = {}
for family in SPACES:
    t0 = time.time()
    search, lookup = make_search(family, stratified_cv(SEED))
    search.fit(X_train, y_train)
    res = search.cv_results_
    for i, params in enumerate(res["params"]):
        fs, hp = decode(params, family, lookup)
        add(f"{family}_rs{i:02d}__{fs}", family, fs, hp, "random_search",
            search_rank=int(res["rank_test_score"][i]), search_cv_roc_auc=float(res["mean_test_score"][i]))
    bfs, bhp = decode(search.best_params_, family, lookup)
    search_summary[family] = dict(best_score=float(search.best_score_), feature_set=bfs, hyperparameters=bhp,
                                  n_iter=len(res["params"]), seconds=round(time.time() - t0, 1))
    print(f"[search] {family:14s} best={search.best_score_:.4f} fs={bfs} {bhp}  ({time.time() - t0:.0f}s)")

# ------------------------------------------------------------------- 3. one table for everything
print(f"cross_validate_models on {len(models)} configurations ...")
t0 = time.time()
cv = cross_validate_models(models, X_train, y_train, seed=SEED, out_path=RUN_DIR / "cv_results.csv")
print(f"  done in {time.time() - t0:.0f}s")
m = pd.DataFrame.from_dict(meta, orient="index")
m["hyperparameters"] = m["hyperparameters"].map(lambda d: json.dumps(d, sort_keys=True))
cv = cv.merge(m, left_on="model", right_index=True, how="left")
cv["complexity"] = cv["family"].map(S.COMPLEXITY).fillna(0).astype(int)
assert len(cv) == len(models) and cv["model"].is_unique
# The table must reproduce the search's own score for every random-search row (same folds, same pipeline).
rs = cv[cv["stage"] == "random_search"]
max_dev = float((rs["cv_roc_auc_mean"] - rs["search_cv_roc_auc"]).abs().max())
print(f"max |table - search| ROC-AUC over {len(rs)} search rows = {max_dev:.2e}")
assert max_dev < 1e-9, "cv_results.csv does not reproduce RandomizedSearchCV scores"
cv.to_csv(RUN_DIR / "cv_results.csv", index=False)  # same rows, metadata columns appended

# ------------------------------------------------------------------- 4. selection rule
cand = cv[cv["family"] != "dummy"].copy()
best = cand.loc[cand["cv_roc_auc_mean"].idxmax()]
band_floor = best["cv_roc_auc_mean"] - best["cv_roc_auc_std"]
band = cand[cand["cv_roc_auc_mean"] >= band_floor].copy()
simplest = band["complexity"].min()
pool = band[band["complexity"] == simplest].copy()
# Within the simplest family: highest mean (means equal at 3 decimals are ties), then the narrower design
# matrix (fewer estimator inputs = simpler; added after run 1 showed baseline_logreg and
# logreg_default__full tied at 0.852 and differing only in the rare-deck dummies), then lower std, then lower gap.
pool["_mean_r"] = pool["cv_roc_auc_mean"].round(3)
pool["n_model_inputs"] = [
    int(models[n][:-1].fit_transform(X_train, y_train).shape[1]) for n in pool["model"]
]
pool = pool.sort_values(["_mean_r", "n_model_inputs", "cv_roc_auc_std", "overfit_gap_roc_auc"],
                        ascending=[False, True, True, True])
print(pool[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "n_model_inputs"]].head(5).to_string(index=False))
sel = pool.iloc[0]
dummy = cv.set_index("model").loc["baseline_dummy_prior"]
blr = cv.set_index("model").loc["baseline_logreg"]
print(f"best overall: {best['model']} {best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}")
print(f"1-SD band floor {band_floor:.4f}: {len(band)} configs, families {sorted(band['family'].unique())}")
print(f"selected: {sel['model']} {sel['cv_roc_auc_mean']:.4f} +/- {sel['cv_roc_auc_std']:.4f} "
      f"gap {sel['overfit_gap_roc_auc']:.4f}")

# Rebuild check: the helper in selected_model.py must reproduce the selected row exactly.
sel_hp = json.loads(sel["hyperparameters"])
rebuilt = S.build_pipeline(sel["family"], sel["feature_set"], sel_hp)
rebuilt_auc = cross_val_score(rebuilt, X_train, y_train, cv=stratified_cv(SEED), scoring=PRIMARY)
assert abs(rebuilt_auc.mean() - sel["cv_roc_auc_mean"]) < 1e-9, "rebuild does not match the CV row"

# ------------------------------------------------------------------- 5. OOF threshold
threshold, oof_f1 = select_threshold_oof(rebuilt, X_train, y_train, seed=SEED)
print(f"OOF threshold={threshold:.2f}  OOF F1={oof_f1:.4f}")

# ------------------------------------------------------------------- 6. nested CV (optimism check)
# Outer: stratified_cv(42) folds; inner: stratified_cv(42) re-applied to each outer-training part.
# Per outer fold we also simulate "pick the family whose inner best score is highest".
nested_rows = []
outer = stratified_cv(SEED)
for k, (tr, te) in enumerate(outer.split(X_train, y_train)):
    Xtr, ytr, Xte, yte = X_train.iloc[tr], y_train.iloc[tr], X_train.iloc[te], y_train.iloc[te]
    for family in SPACES:
        search, lookup = make_search(family, stratified_cv(SEED))
        search.fit(Xtr, ytr)
        fs, hp = decode(search.best_params_, family, lookup)
        nested_rows.append(dict(
            outer_fold=k, family=family, inner_best_roc_auc=float(search.best_score_),
            outer_roc_auc=float(roc_auc_score(yte, search.predict_proba(Xte)[:, 1])),
            feature_set=fs, hyperparameters=json.dumps(hp, sort_keys=True),
        ))
    print(f"[nested] outer fold {k} done")
nested = pd.DataFrame(nested_rows)
pick = nested.loc[nested.groupby("outer_fold")["inner_best_roc_auc"].idxmax()].copy()
pick["family"] = "SELECT_ACROSS_FAMILIES:" + pick["family"]
nested_all = pd.concat([nested, pick.assign(outer_fold=pick["outer_fold"])], ignore_index=True)
nested_all.to_csv(RUN_DIR / "nested_cv.csv", index=False)
nested_summary = (nested.groupby("family")
                  .agg(inner_best_mean=("inner_best_roc_auc", "mean"), outer_mean=("outer_roc_auc", "mean"),
                       outer_std=("outer_roc_auc", "std")))
nested_summary["optimism"] = nested_summary["inner_best_mean"] - nested_summary["outer_mean"]
across = dict(outer_mean=float(pick["outer_roc_auc"].mean()), outer_std=float(pick["outer_roc_auc"].std(ddof=0)),
              inner_best_mean=float(pick["inner_best_roc_auc"].mean()),
              families_picked=pick["family"].str.split(":").str[1].tolist())
print(nested_summary.round(4))
print("select-across-families:", across)

# ------------------------------------------------------------------- 7. fresh-fold check of finalists
fin_names = ["baseline_logreg", "logreg_default__full", sel["model"]]
for fam in SPACES:
    sub = cv[(cv["family"] == fam)]
    fin_names.append(sub.loc[sub["cv_roc_auc_mean"].idxmax(), "model"])
fin_names = list(dict.fromkeys(fin_names))
rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)  # different folds from stratified_cv
fold_scores = {n: cross_val_score(clone(models[n]), X_train, y_train, cv=rep, scoring=PRIMARY, n_jobs=-1)
               for n in fin_names}
ref = fold_scores[sel["model"]]
fin = pd.DataFrame([
    dict(model=n, family=meta[n]["family"], feature_set=meta[n]["feature_set"],
         rep_roc_auc_mean=s.mean(), rep_roc_auc_std=s.std(), delta_vs_selected_mean=(s - ref).mean(),
         delta_vs_selected_std=(s - ref).std(), folds_better_than_selected=int((s > ref).sum()), n_folds=len(s))
    for n, s in fold_scores.items()
]).sort_values("rep_roc_auc_mean", ascending=False)
fin.to_csv(RUN_DIR / "cv_finalists_repeated.csv", index=False)
print(fin.round(4).to_string(index=False))

# ------------------------------------------------------------------- 8. selection.json
margin_dummy = float(sel["cv_roc_auc_mean"] - dummy["cv_roc_auc_mean"])
selection = {
    "selected_model": sel["model"],
    "family": sel["family"],
    "estimator_class": S.FAMILIES[sel["family"]][0].__name__,
    "feature_set": sel["feature_set"],
    "preprocessor": sel["preprocessor"],
    "hyperparameters": sel_hp,
    "primary_metric": PRIMARY,
    "threshold": round(threshold, 4),
    "threshold_method": "select_threshold_oof (max OOF F1 on stratified_cv(42), training split only)",
    "oof_f1_at_threshold": round(oof_f1, 4),
    "cv_primary_mean": round(float(sel["cv_roc_auc_mean"]), 4),
    "cv_primary_std": round(float(sel["cv_roc_auc_std"]), 4),
    "cv_overfit_gap_roc_auc": round(float(sel["overfit_gap_roc_auc"]), 4),
    "cv_other": {k: round(float(sel[f"cv_{k}_mean"]), 4) for k in
                 ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "pr_auc", "brier", "log_loss"]},
    "best_overall_model": best["model"],
    "best_overall_cv_primary_mean": round(float(best["cv_roc_auc_mean"]), 4),
    "best_overall_cv_primary_std": round(float(best["cv_roc_auc_std"]), 4),
    "one_sd_band_floor": round(float(band_floor), 4),
    "margin_over_dummy": round(margin_dummy, 4),
    "margin_over_baseline_logreg": round(float(sel["cv_roc_auc_mean"] - blr["cv_roc_auc_mean"]), 4),
    "n_configurations_tried": int(len(cv)),
    "nested_cv_select_across_families_roc_auc": round(across["outer_mean"], 4),
    "nested_cv_select_across_families_std": round(across["outer_std"], 4),
    "nested_cv_tuned_logreg_family_roc_auc": round(float(nested_summary.loc["logreg", "outer_mean"]), 4),
    "fresh_folds_5x5_roc_auc_mean": round(float(fin.set_index("model").loc[sel["model"], "rep_roc_auc_mean"]), 4),
    "fresh_folds_5x5_roc_auc_std": round(float(fin.set_index("model").loc[sel["model"], "rep_roc_auc_std"]), 4),
    "n_model_inputs": int(pool.iloc[0]["n_model_inputs"]),
    "reason": "",  # filled below
    "cv": "StratifiedKFold(5, shuffle=True, random_state=42) on the 1,047-row training split",
    "seed": SEED,
    "sklearn_version": sklearn.__version__,
    "rebuild": "PYTHONPATH=src; runs/titanic/selected_model.py: build_selected_pipeline() -> unfitted Pipeline",
    "holdout_used": False,
}
# The reason text below describes the observed outcome; fail loudly if a re-run changes it.
assert sel["model"] == "logreg_default__full", f"selection changed to {sel['model']}; update the reason text"
assert cv.loc[cv["model"].str.startswith("logreg_rs"), "cv_roc_auc_mean"].max() < sel["cv_roc_auc_mean"]
fin_i = fin.set_index("model")
rf_best = fin[fin["family"] == "random_forest"].iloc[0]
selection["reason"] = (
    f"Best CV ROC-AUC overall was {best['model']} ({best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}), "
    f"but {len(band)} of {len(cand)} non-dummy configurations lie within one SD of it (>= {band_floor:.4f}), across all "
    f"families. The simplest family in that band is logistic regression, so it wins under the one-SD simplicity rule. "
    f"Within it, {sel['model']} ({sel['feature_set']} features, run preprocessor, C=1, untuned) ties baseline_logreg "
    f"at 0.852 (delta {sel['cv_roc_auc_mean'] - blr['cv_roc_auc_mean']:+.4f}; paired 25 fresh folds "
    f"{-float(fin_i.loc['baseline_logreg', 'delta_vs_selected_mean']):+.4f}) and is chosen as the narrower design matrix "
    f"(rare decks grouped). None of the 20 tuned LR configurations beat C=1. It has the smallest overfit gap among "
    f"the top models ({sel['overfit_gap_roc_auc']:.3f} vs 0.06-0.09 for the best RF/HistGB) and calibration on par with the best "
    f"(Brier {sel['cv_brier_mean']:.4f} vs min {cand['cv_brier_mean'].min():.4f}). On 25 fresh folds the best RF is ahead by only "
    f"{rf_best['delta_vs_selected_mean']:+.4f} +/- {rf_best['delta_vs_selected_std']:.4f}, under one SD. "
    f"It beats the dummy by {margin_dummy:.3f}, about {margin_dummy / sel['cv_roc_auc_std']:.0f} SDs."
)
(RUN_DIR / "selection.json").write_text(json.dumps(selection, indent=1))
print(json.dumps(selection, indent=1))

# Compact summaries for model.md
(RUN_DIR / "search_summary.json").write_text(json.dumps(
    {"random_search": search_summary,
     "nested": nested_summary.reset_index().to_dict(orient="records"),
     "nested_select_across_families": across}, indent=1, default=str))
