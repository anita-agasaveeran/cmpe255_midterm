"""Stage 3b (adult): CV evidence for each EDA feature hypothesis. TRAINING split only.

Run from the repo root:  PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/03b_feature_ablation.py

Every variant is a full Pipeline (features -> preprocessor -> model), so each CV fold refits every
learned value: band edges, spline knots, centroids, medians, scaler and one-hot categories.
Folds: RepeatedStratifiedKFold 5x3 (seed 42).
The capital-band settings (16 bands, >= 25 rows per band) and min_frequency=10 were chosen from
this same paired CV; neighbouring settings are listed as 'alt' rows so the choice is visible. Every variant uses the same 15 folds, so the deltas
against "full" (and against "base") are paired. Models: LogisticRegression (scaled preprocessor) and
HistGradientBoosting (unscaled). Per the brief there is no SVC or kNN on 39k rows.
Writes features_ablation.csv, NOT cv_results.csv (that file belongs to the modeler). The hold-out
set is never loaded.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # parallelise over fits, not inside HGB

import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

import features as F
from dsagents import build_preprocessor, load_dataset, load_train, make_model_pipeline

SEED = 42
RUN_DIR = Path("runs/adult")
OUT = RUN_DIR / "features_ablation.csv"
cv_before = (RUN_DIR / "cv_results.csv").exists()

X, y, _ = load_dataset("adult")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
X_train = X_train.reset_index(drop=True)
y_train = y_train.astype(int).reset_index(drop=True)

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
FOLDS = list(CV.split(X_train, y_train))


def P(scale, **kw):
    return F.make_preprocessor(scale=scale, **kw)


def shared(scale):
    return build_preprocessor(scale=scale)


mf = F.make_features
# name -> (hypothesis, kind, features factory, preprocessor factory(scale))
VARIANTS = {
    # reference points
    "full": ("selected", "ref", lambda: mf(), P),
    "raw14_shared_prep": ("EDA ref", "ref", lambda: None, shared),
    "base_shared_prep": ("H1/H2 ref", "ref", F.make_base_features, shared),
    "base": ("H1/H2 floor", "ref", F.make_base_features, P),
    "full_unsupervised": ("H3 (no y in features)", "ref", F.make_full_unsupervised_features, P),
    "no_capital": ("H3 conservative", "ref", F.make_no_capital_features, P),
    "base_no_capital": ("H3 conservative", "ref",
                        lambda: F.DropColumns(columns=("fnlwgt", "education", "capital-gain", "capital-loss")), P),
    "no_sex_race": ("H10 ablation", "ref", F.make_no_sex_race_features, P),
    # remove one selected element from "full"
    "full_no_splines": ("H6/H7", "drop", lambda: mf(splines=()), P),
    "full_no_age_spline": ("H6", "drop", lambda: mf(splines=("hours-per-week",)), P),
    "full_no_hours_spline": ("H7", "drop", lambda: mf(splines=("age",)), P),
    "full_no_capital_bands": ("H3", "drop", lambda: mf(capital_bands=None), P),
    "full_no_min_frequency": ("H8", "drop", lambda: mf(), lambda s: P(s, min_frequency=None)),
    "full_min_frequency30": ("H8", "alt", lambda: mf(), lambda s: P(s, min_frequency=30)),
    # capital-band settings (H3): the original 6-band setting and its neighbours
    "full_bands6_leaf50": ("H3", "alt", lambda: mf(capital_max_bins=6, capital_min_leaf=50), P),
    "full_bands12_leaf50": ("H3", "alt", lambda: mf(capital_max_bins=12, capital_min_leaf=50), P),
    "full_bands16_leaf50": ("H3", "alt", lambda: mf(capital_min_leaf=50), P),
    "full_bands24_leaf25": ("H3", "alt", lambda: mf(capital_max_bins=24), P),
    "full_capital_log1p_no_bands": ("H3", "alt", lambda: mf(capital="log1p", capital_bands=None), P),
    "full_bands_only": ("H12", "alt", F.make_full_bands_only_features, P),
    # add one rejected hypothesis to "full"
    "full_plus_married": ("H5", "add", lambda: mf(married=True), P),
    "full_plus_not_in_lf": ("H4", "add", lambda: mf(not_in_lf=True), P),
    "full_plus_hours_gt40": ("H7", "add", lambda: mf(hours_gt40=True), P),
    "full_plus_semantic_merges": ("H8", "add", lambda: mf(semantic_merges=True), P),
    "full_plus_stateless_flags": ("H4/H5/H7/H8", "add",
                                  lambda: mf(married=True, not_in_lf=True, hours_gt40=True, semantic_merges=True), P),
    "full_plus_fnlwgt": ("H2", "add", lambda: mf(drop_fnlwgt=False), P),
    "full_plus_education": ("H1", "add", lambda: mf(drop_education=False), P),
    "full_edu_floor8": ("H1", "alt", lambda: mf(edu_floor=8), P),
    "full_plus_country_group": ("H8", "add", lambda: mf(country_group=True), P),
    "full_plus_cap_flags": ("H9", "add", lambda: mf(cap_flags=True), P),
    "full_plus_clusters5": ("H11", "add", lambda: mf(clusters=5), P),
}
for name in F.FEATURE_SETS:
    assert name in VARIANTS, name

MODELS = {
    "logreg": (lambda: LogisticRegression(max_iter=3000, random_state=SEED), True),
    "hist_gb": (lambda: HistGradientBoostingClassifier(random_state=SEED), False),
}


def run_block(vname, mname, ks):
    """One (variant, model, repeat) block of 5 folds. Blocks keep the DataFrame pickling to workers low."""
    _, _, feat_f, prep_f = VARIANTS[vname]
    est_f, scale = MODELS[mname]
    res = []
    for k in ks:
        pipe = make_model_pipeline(est_f(), features=feat_f(), preprocessor=prep_f(scale))
        tr, va = FOLDS[k]
        t0 = time.time()
        pipe.fit(X_train.iloc[tr], y_train.iloc[tr])
        p = pipe.predict_proba(X_train.iloc[va])[:, 1]
        assert np.isfinite(p).all(), (vname, mname, k)
        yv = y_train.iloc[va].to_numpy()
        res.append({"variant": vname, "model": mname, "fold": k, "roc_auc": roc_auc_score(yv, p),
                    "pr_auc": average_precision_score(yv, p), "fit_s": time.time() - t0})
    return res


blocks = [list(range(r * 5, r * 5 + 5)) for r in range(3)]
tasks = [(v, m, ks) for m in ("hist_gb", "logreg") for v in VARIANTS for ks in blocks]
print(f"{len(VARIANTS)} variants x {len(MODELS)} models x {len(FOLDS)} folds = {len(tasks) * 5} fits")
t0 = time.time()
rows = [r for blk in Parallel(n_jobs=-1, verbose=0)(delayed(run_block)(*t) for t in tasks) for r in blk]
print(f"done in {time.time() - t0:.0f}s")
R = pd.DataFrame(rows)

out = []
for (v, m), g in R.groupby(["variant", "model"], sort=False):
    g = g.sort_values("fold")
    ref = R[(R.variant == "full") & (R.model == m)].sort_values("fold")
    base = R[(R.variant == "base") & (R.model == m)].sort_values("fold")
    d_full = g["roc_auc"].to_numpy() - ref["roc_auc"].to_numpy()
    d_full_pr = g["pr_auc"].to_numpy() - ref["pr_auc"].to_numpy()
    d_base = g["roc_auc"].to_numpy() - base["roc_auc"].to_numpy()
    out.append({
        "variant": v, "hypothesis": VARIANTS[v][0], "kind": VARIANTS[v][1], "model": m,
        "roc_auc_mean": g["roc_auc"].mean(), "roc_auc_std": g["roc_auc"].std(ddof=1),
        "pr_auc_mean": g["pr_auc"].mean(), "pr_auc_std": g["pr_auc"].std(ddof=1),
        "d_roc_vs_full": d_full.mean(), "d_roc_vs_full_sd": d_full.std(ddof=1),
        "d_roc_vs_full_wins": int((d_full > 0).sum()),
        "d_pr_vs_full": d_full_pr.mean(), "d_pr_vs_full_sd": d_full_pr.std(ddof=1),
        "d_pr_vs_full_wins": int((d_full_pr > 0).sum()),
        "d_roc_vs_base": d_base.mean(),
        "n_folds": len(g), "fit_s_mean": g["fit_s"].mean(),
    })
S = pd.DataFrame(out)
S.to_csv(OUT, index=False, float_format="%.5f")
pd.set_option("display.width", 220)
for m in MODELS:
    print(f"\n=== {m} (RepeatedStratifiedKFold 5x3; deltas paired per fold; wins = folds out of 15 where variant > full)")
    print(S[S.model == m][["variant", "hypothesis", "roc_auc_mean", "roc_auc_std", "pr_auc_mean",
                           "d_roc_vs_full", "d_roc_vs_full_sd", "d_roc_vs_full_wins", "d_pr_vs_full",
                           "d_pr_vs_full_wins", "d_roc_vs_base", "fit_s_mean"]].round(4).to_string(index=False))
assert (RUN_DIR / "cv_results.csv").exists() == cv_before, "this script must not write cv_results.csv"
print(f"\nwrote {OUT}")
