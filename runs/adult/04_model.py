"""Stage 4 (adult): model selection by stratified CV on the TRAINING split only.

Run from the repo root:
    PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/04_model.py

=====================================================================================================
SELECTION RULE. Written into this file before any stage-4 score was computed. It must not be changed
after seeing results. If it gives a questionable pick, model.md says so, but the pick stands.
-----------------------------------------------------------------------------------------------------
Primary metric: CV ROC-AUC (cv_roc_auc_mean) from cross_validate_models on stratified_cv(42).
Eligible rows: role in {"baseline", "candidate"}, excluding the dummy. Rows with role == "ablation"
(no_capital, no_sex_race) are never eligible.
  R1. best  = the eligible row with the highest cv_roc_auc_mean.
      floor = best.cv_roc_auc_mean - best.cv_roc_auc_std   (one CV standard deviation of the best)
  R2. band  = eligible rows with cv_roc_auc_mean >= floor. Keep only the rows of the SIMPLEST family
      present in the band, using COMPLEXITY in selected_model.py
      (logistic regression 1 < random forest 4 < HistGradientBoosting 5; the two LR variants share level 1).
  R3. Inside that pool, let m* = its highest cv_roc_auc_mean. Rows with mean >= m* - 0.0005 are tied
      (0.0005 is the same materiality bar used in stage 3). Break ties by the smallest overfit gap
      (overfit_gap_roc_auc = train - CV ROC-AUC), then by the highest cv_pr_auc_mean, then by model name
      (for determinism only).
  R4. The pick must beat baseline_dummy_prior by more than its own CV std. Otherwise the verdict is not "go".
=====================================================================================================

What it does
  1. Candidates: dsagents baselines (dummy, baseline_logreg on the shared preprocessor), untuned defaults on
     the run preprocessor (logreg on base/full/full_bands_only/full_unsupervised, HGB on base/full/
     full_unsupervised, RF on base/full), and a moderate RandomizedSearchCV per family (cv=stratified_cv(42)):
     logreg 20 iterations (full), HGB 20 (base|full searched), RF 10 (base|full searched).
     SVC and kNN are skipped: on ~39k rows they are slow, and stage 3 gives no reason to expect a gain.
  2. Every configuration goes through cross_validate_models -> cv_results.csv (one row each, nothing dropped).
     The table must reproduce the search scores for every random-search row.
  3. Selection by the rule above; select_threshold_oof on the pick.
  4. Ablations (role="ablation", not selectable): no_capital and no_sex_race variants of the selected
     configuration and of each family's best configuration, also through cross_validate_models.
  5. Optimism checks: nested CV (outer stratified_cv(42), inner stratified_cv(42) on each outer-training part)
     that re-runs every search and applies R1/R2 at family level inside each outer fold, and 5x3 repeated
     stratified folds with a fresh seed (2026) on the finalists (paired deltas).
Outputs (runs/adult/): cv_results.csv, nested_cv.csv, cv_finalists_repeated.csv, search_summary.json,
selection.json. The hold-out is never loaded: no load_test_features, no evaluate_on_holdout, no test_idx.

Smoke mode (development only; writes to ADULT04_OUT, not runs/adult):
    ADULT04_SMOKE=1 ADULT04_OUT=<scratch dir> PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/04_model.py
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, cross_val_score, train_test_split

import features as F  # noqa: F401  (imported by name so joblib workers can unpickle its classes)
import selected_model as S
from dsagents import baseline_models, cross_validate_models, load_dataset, load_train, select_threshold_oof, stratified_cv

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")

SEED = 42
FRESH_SEED = 2026          # fresh folds for the finalist check (differs from stratified_cv(42) and stage 3's 5x3)
PRIMARY = "roc_auc"
TIE_TOL = 0.0005
RUN_DIR = Path("runs/adult")
SMOKE = os.environ.get("ADULT04_SMOKE") == "1"
OUT_DIR = Path(os.environ.get("ADULT04_OUT", RUN_DIR))
OUT_DIR.mkdir(parents=True, exist_ok=True)
if SMOKE:
    assert OUT_DIR.resolve() != RUN_DIR.resolve(), "smoke runs must not write into runs/adult"

RULE_TEXT = (
    "R1 best = eligible (baseline/candidate, non-dummy) row with max CV ROC-AUC; floor = best mean - best std. "
    "R2 band = eligible rows with mean >= floor; keep the simplest family in the band "
    "(logreg 1 < random_forest 4 < hist_gb 5). R3 within that pool, rows within 0.0005 of the pool's top mean are "
    "tied; break ties by smallest overfit gap (train-CV ROC-AUC), then highest CV PR-AUC, then name. "
    "R4 the pick must beat the dummy by more than its CV std. Fixed in 04_model.py before any stage-4 result."
)

# ----------------------------------------------------------------------------------------- data
X, y, _ = load_dataset("adult")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y  # only the training split is kept
y_train = y_train.astype(int)
if SMOKE:
    X_train, _, y_train, _ = train_test_split(X_train, y_train, train_size=3000, stratify=y_train, random_state=SEED)
print(f"train rows={len(X_train)}  positive rate={y_train.mean():.4f}  smoke={SMOKE}")

# Fixed (non-searched) constructor kwargs for the searched configurations.
FIXED = {
    "logreg": {"max_iter": 3000, "random_state": SEED},
    "hist_gb": {"random_state": SEED, "early_stopping": True},   # explicit; 'auto' = on for n > 10k anyway
    "random_forest": {"n_estimators": 300, "random_state": SEED},
}
# family -> (space, n_iter, feature sets searched)
SPACES = {
    "logreg": ({"C": loguniform(1e-3, 1e2), "class_weight": [None, "balanced"]}, 20, ("full",)),
    "hist_gb": ({
        "learning_rate": loguniform(0.02, 0.3), "max_iter": [200, 400, 800], "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100], "l2_regularization": loguniform(1e-3, 10), "max_features": [0.5, 1.0],
    }, 20, ("base", "full")),
    "random_forest": ({
        "max_depth": [None, 16, 24], "min_samples_leaf": [1, 3, 5, 10, 20],
        "max_features": ["sqrt", 0.2, 0.35, 0.5], "class_weight": [None, "balanced_subsample"],
    }, 10, ("base", "full")),
}
if SMOKE:
    SPACES = {k: (sp, 2, fs) for k, (sp, _, fs) in SPACES.items()}


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


# name -> dict(family, feature_set, hyperparameters, role, stage, ...)
spec: dict[str, dict] = {}


def build(name: str, n_jobs: int | None = None):
    s = spec[name]
    return S.build_pipeline(s["family"], s["feature_set"], s["hyperparameters"], n_jobs=n_jobs)


def add(name, family, fs, hp, role, stage, **extra):
    assert name not in spec, name
    spec[name] = dict(family=family, feature_set=fs, preprocessor=S.FAMILIES[family][1], role=role, stage=stage,
                      hyperparameters=dict(hp), **extra)


def make_search(family: str, cv):
    space, n_iter, fs_names = SPACES[family]
    pipe = S.build_pipeline(family, fs_names[0], FIXED[family], n_jobs=1)
    dist = {f"model__{k}": v for k, v in space.items()}
    lookup = {}
    if len(fs_names) > 1:
        objs = [F.FEATURE_SETS[n]() for n in fs_names]
        lookup = {id(o): n for o, n in zip(objs, fs_names)}
        dist["features"] = objs
    search = RandomizedSearchCV(pipe, dist, n_iter=n_iter, scoring=PRIMARY, cv=cv, random_state=SEED,
                                n_jobs=-1, refit=True, error_score="raise")
    return search, lookup


def decode(params: dict, family: str, lookup: dict) -> tuple[str, dict]:
    fs = lookup[id(params["features"])] if "features" in params else SPACES[family][2][0]
    hp = dict(FIXED[family])
    hp.update({k.removeprefix("model__"): _py(v) for k, v in params.items() if k.startswith("model__")})
    return fs, hp


T0 = time.time()
# ------------------------------------------------------------------- 1. candidates
base = baseline_models(features=F.make_features(), seed=SEED)   # required dsagents baselines (shared preprocessor)
add("baseline_dummy_prior", "dummy", "full", {"strategy": "prior"}, "baseline", "baseline")
add("baseline_logreg", "logreg_sharedprep", "full", {"max_iter": 2000, "random_state": SEED}, "baseline", "baseline")

for fs in ("base", "full", "full_bands_only", "full_unsupervised"):
    add(f"logreg_default__{fs}", "logreg", fs, {"max_iter": 2000, "random_state": SEED}, "candidate", "default")
for fs in ("base", "full", "full_unsupervised"):
    add(f"hist_gb_default__{fs}", "hist_gb", fs, {"random_state": SEED}, "candidate", "default")
for fs in ("base", "full"):
    add(f"random_forest_default__{fs}", "random_forest", fs, {"n_estimators": 400, "random_state": SEED},
        "candidate", "default")

# ------------------------------------------------------------------- 2. moderate random search
search_summary = {}
for family in SPACES:
    t0 = time.time()
    search, lookup = make_search(family, stratified_cv(SEED))
    search.fit(X_train, y_train)
    res = search.cv_results_
    for i, params in enumerate(res["params"]):
        fs, hp = decode(params, family, lookup)
        add(f"{family}_rs{i:02d}__{fs}", family, fs, hp, "candidate", "random_search",
            search_rank=int(res["rank_test_score"][i]), search_cv_roc_auc=float(res["mean_test_score"][i]))
    bfs, bhp = decode(search.best_params_, family, lookup)
    search_summary[family] = dict(best_score=float(search.best_score_), feature_set=bfs, hyperparameters=bhp,
                                  n_iter=len(res["params"]), seconds=round(time.time() - t0, 1))
    print(f"[search] {family:14s} best={search.best_score_:.4f} fs={bfs} {bhp} ({time.time() - t0:.0f}s)", flush=True)


def models_for(names, n_jobs=-1):
    out = {}
    for n in names:
        if n in base:                       # the dsagents baseline objects themselves
            out[n] = base[n]
        else:
            out[n] = build(n, n_jobs=n_jobs)
    return out


# ------------------------------------------------------------------- 3. one table for every configuration
main_names = list(spec)
print(f"cross_validate_models on {len(main_names)} configurations ...", flush=True)
t0 = time.time()
cv_main = cross_validate_models(models_for(main_names), X_train, y_train, seed=SEED,
                                out_path=OUT_DIR / "cv_results.csv")
print(f"  done in {time.time() - t0:.0f}s", flush=True)


def attach_meta(cv: pd.DataFrame) -> pd.DataFrame:
    m = pd.DataFrame.from_dict(spec, orient="index")
    m["hyperparameters"] = m["hyperparameters"].map(lambda d: json.dumps(d, sort_keys=True))
    out = cv.merge(m, left_on="model", right_index=True, how="left")
    out["complexity"] = out["family"].map(S.COMPLEXITY).astype(int)
    return out


cv = attach_meta(cv_main)
assert len(cv) == len(main_names) and cv["model"].is_unique
rs = cv[cv["stage"] == "random_search"]
max_dev = float((rs["cv_roc_auc_mean"] - rs["search_cv_roc_auc"]).abs().max())
print(f"max |table - search| ROC-AUC over {len(rs)} search rows = {max_dev:.2e}")
assert max_dev < 1e-4, "cv_results.csv does not reproduce the RandomizedSearchCV scores"

# ------------------------------------------------------------------- 4. selection rule (see docstring)
elig = cv[cv["role"].isin(["baseline", "candidate"]) & (cv["family"] != "dummy")].copy()
best = elig.loc[elig["cv_roc_auc_mean"].idxmax()]
floor = float(best["cv_roc_auc_mean"] - best["cv_roc_auc_std"])                       # R1
band = elig[elig["cv_roc_auc_mean"] >= floor]                                        # R2
simplest = int(band["complexity"].min())
pool = band[band["complexity"] == simplest].copy()
m_star = float(pool["cv_roc_auc_mean"].max())                                        # R3
ties = pool[pool["cv_roc_auc_mean"] >= m_star - TIE_TOL].copy()
ties = ties.sort_values(["overfit_gap_roc_auc", "cv_pr_auc_mean", "model"], ascending=[True, False, True])
sel = ties.iloc[0]
SEL = sel["model"]
dummy = cv.set_index("model").loc["baseline_dummy_prior"]
blr = cv.set_index("model").loc["baseline_logreg"]
margin_dummy = float(sel["cv_roc_auc_mean"] - dummy["cv_roc_auc_mean"])
r4_pass = margin_dummy > float(sel["cv_roc_auc_std"])                                # R4
print(f"best overall: {best['model']} {best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}; floor {floor:.4f}")
print(f"band: {len(band)} rows, families {sorted(band['family'].unique())}; simplest level {simplest}; "
      f"pool {len(pool)}; ties {len(ties)}")
print(ties[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "overfit_gap_roc_auc", "cv_pr_auc_mean"]].to_string(index=False))
print(f"SELECTED: {SEL} {sel['cv_roc_auc_mean']:.4f} +/- {sel['cv_roc_auc_std']:.4f} R4={r4_pass}", flush=True)

family_best = {fam: g.loc[g["cv_roc_auc_mean"].idxmax(), "model"] for fam, g in elig.groupby("family")}

# Rebuild check through selected_model.py.
sel_hp = json.loads(sel["hyperparameters"])
rebuilt = S.build_pipeline(sel["family"], sel["feature_set"], sel_hp, n_jobs=-1)
rebuilt_auc = cross_val_score(rebuilt, X_train, y_train, cv=stratified_cv(SEED), scoring=PRIMARY)
rebuild_dev = abs(float(rebuilt_auc.mean()) - float(sel["cv_roc_auc_mean"]))
print(f"rebuild |dev| = {rebuild_dev:.2e}")
assert rebuild_dev < 1e-4, "rebuilt selected pipeline does not reproduce its CV row"

# ------------------------------------------------------------------- 5. OOF threshold
threshold, oof_f1 = select_threshold_oof(rebuilt, X_train, y_train, seed=SEED)
print(f"OOF threshold={threshold:.2f}  OOF F1={oof_f1:.4f}", flush=True)

# ------------------------------------------------------------------- 6. ablation rows (not selectable)
abl_sources = list(dict.fromkeys([SEL] + [family_best[f] for f in ("logreg", "hist_gb", "random_forest")
                                          if f in family_best]))
abl_names = []
for src in abl_sources:
    s = spec[src]
    for fs in ("no_capital", "no_sex_race"):
        name = f"{src}__ABL_{fs}"
        add(name, s["family"], fs, s["hyperparameters"], "ablation", "ablation", ablation_of=src)
        abl_names.append(name)
abl_models = {n: build(n, n_jobs=-1) for n in abl_names}
cv_abl = cross_validate_models(abl_models, X_train, y_train, seed=SEED, out_path=None)
cv = attach_meta(pd.concat([cv_main, cv_abl], ignore_index=True))
cv["selected"] = cv["model"] == SEL
assert cv["model"].is_unique and len(cv) == len(spec)
cv.to_csv(OUT_DIR / "cv_results.csv", index=False)   # same cross_validate_models rows + metadata + ablations
print(cv[cv["role"] == "ablation"][["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean"]]
      .to_string(index=False), flush=True)

# ------------------------------------------------------------------- 7. nested CV (optimism of the procedure)
nested_rows = []
for k, (tr, te) in enumerate(stratified_cv(SEED).split(X_train, y_train)):
    Xtr, ytr, Xte, yte = X_train.iloc[tr], y_train.iloc[tr], X_train.iloc[te], y_train.iloc[te]
    for family in SPACES:
        search, lookup = make_search(family, stratified_cv(SEED))
        search.fit(Xtr, ytr)
        fs, hp = decode(search.best_params_, family, lookup)
        p = search.predict_proba(Xte)[:, 1]
        bi = search.best_index_
        nested_rows.append(dict(
            outer_fold=k, family=family, complexity=S.COMPLEXITY[family],
            inner_best_roc_auc=float(search.best_score_), inner_best_std=float(search.cv_results_["std_test_score"][bi]),
            outer_roc_auc=float(roc_auc_score(yte, p)), outer_pr_auc=float(average_precision_score(yte, p)),
            feature_set=fs, hyperparameters=json.dumps(hp, sort_keys=True), picked_by_rule=False,
        ))
    # R1/R2 at family level on the inner scores of this outer fold
    fold = [r for r in nested_rows if r["outer_fold"] == k]
    fb = max(fold, key=lambda r: r["inner_best_roc_auc"])
    fl = fb["inner_best_roc_auc"] - fb["inner_best_std"]
    inband = [r for r in fold if r["inner_best_roc_auc"] >= fl]
    pick = min(inband, key=lambda r: (r["complexity"], -r["inner_best_roc_auc"]))
    pick["picked_by_rule"] = True
    print(f"[nested] outer fold {k}: rule picks {pick['family']} outer={pick['outer_roc_auc']:.4f} "
          f"({time.time() - T0:.0f}s elapsed)", flush=True)
nested = pd.DataFrame(nested_rows)
nested.to_csv(OUT_DIR / "nested_cv.csv", index=False)
nested_summary = nested.groupby("family").agg(
    inner_best_mean=("inner_best_roc_auc", "mean"), outer_mean=("outer_roc_auc", "mean"),
    outer_std=("outer_roc_auc", lambda s: float(np.std(s))), outer_pr_auc_mean=("outer_pr_auc", "mean"))
nested_summary["optimism"] = nested_summary["inner_best_mean"] - nested_summary["outer_mean"]
picked = nested[nested["picked_by_rule"]]
procedure = dict(outer_mean=float(picked["outer_roc_auc"].mean()), outer_std=float(np.std(picked["outer_roc_auc"])),
                 inner_best_mean=float(picked["inner_best_roc_auc"].mean()),
                 outer_pr_auc_mean=float(picked["outer_pr_auc"].mean()),
                 families_picked=picked["family"].tolist())
print(nested_summary.round(4))
print("rule applied inside nested CV:", procedure, flush=True)

# ------------------------------------------------------------------- 8. fresh-fold check on the finalists
fin_names = list(dict.fromkeys(["baseline_logreg", SEL] + list(family_best.values())))
rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if SMOKE else 3, random_state=FRESH_SEED)
fold_auc, fold_pr = {}, {}
for n in fin_names:
    mdl = models_for([n], n_jobs=1)[n]
    fold_auc[n] = cross_val_score(mdl, X_train, y_train, cv=rep, scoring="roc_auc", n_jobs=-1)
    fold_pr[n] = cross_val_score(mdl, X_train, y_train, cv=rep, scoring="average_precision", n_jobs=-1)
ref_a, ref_p = fold_auc[SEL], fold_pr[SEL]
fin = pd.DataFrame([dict(
    model=n, family=spec[n]["family"], feature_set=spec[n]["feature_set"],
    rep_roc_auc_mean=a.mean(), rep_roc_auc_std=a.std(), rep_pr_auc_mean=fold_pr[n].mean(),
    delta_roc_vs_selected_mean=(a - ref_a).mean(), delta_roc_vs_selected_std=(a - ref_a).std(),
    folds_roc_better_than_selected=int((a > ref_a).sum()),
    delta_pr_vs_selected_mean=(fold_pr[n] - ref_p).mean(), n_folds=len(a),
) for n, a in fold_auc.items()]).sort_values("rep_roc_auc_mean", ascending=False)
fin.to_csv(OUT_DIR / "cv_finalists_repeated.csv", index=False)
print(fin.round(4).to_string(index=False), flush=True)

# ------------------------------------------------------------------- 9. selection.json
cvi = cv.set_index("model")
fin_i = fin.set_index("model")
abl_sel = {fs: {"roc_auc": round(float(cvi.loc[f"{SEL}__ABL_{fs}", "cv_roc_auc_mean"]), 4),
                "pr_auc": round(float(cvi.loc[f"{SEL}__ABL_{fs}", "cv_pr_auc_mean"]), 4)}
           for fs in ("no_capital", "no_sex_race")}
others = [f"{f}: {cvi.loc[n, 'cv_roc_auc_mean']:.4f}" for f, n in family_best.items()]
if sel["model"] == best["model"]:
    why = (f"{SEL} has the highest CV ROC-AUC of {len(elig)} eligible configurations "
           f"({sel['cv_roc_auc_mean']:.4f} +/- {sel['cv_roc_auc_std']:.4f}); its family is already the simplest one "
           f"in the one-SD band (floor {floor:.4f}, {len(band)} eligible rows in the band).")
else:
    why = (f"The best CV ROC-AUC is {best['model']} ({best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}). "
           f"The one-SD floor is {floor:.4f}; {len(band)} eligible rows are in the band, and its simplest complexity "
           f"level is {simplest} ({'/'.join(sorted(pool['family'].unique()))}, {len(pool)} rows). {len(ties)} of those "
           f"lie within {TIE_TOL} of the pool's top mean {m_star:.4f}, and {SEL} wins the tie-break (overfit gap "
           f"{sel['overfit_gap_roc_auc']:.4f}, PR-AUC {sel['cv_pr_auc_mean']:.4f}).")
reason = (why + f" Best per family: {'; '.join(others)}. It beats the dummy by {margin_dummy:.4f} "
          f"({margin_dummy / sel['cv_roc_auc_std']:.0f} CV SDs) and baseline_logreg by "
          f"{sel['cv_roc_auc_mean'] - blr['cv_roc_auc_mean']:+.4f}. Fresh 5x3 folds (seed {FRESH_SEED}): "
          f"{fin_i.loc[SEL, 'rep_roc_auc_mean']:.4f} +/- {fin_i.loc[SEL, 'rep_roc_auc_std']:.4f}. Nested CV of the "
          f"whole rule: {procedure['outer_mean']:.4f} +/- {procedure['outer_std']:.4f}.")
selection = {
    "selected_model": SEL,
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
    "cv_pr_auc_mean": round(float(sel["cv_pr_auc_mean"]), 4),
    "cv_pr_auc_std": round(float(sel["cv_pr_auc_std"]), 4),
    "cv_overfit_gap_roc_auc": round(float(sel["overfit_gap_roc_auc"]), 4),
    "cv_other": {k: round(float(sel[f"cv_{k}_mean"]), 4) for k in
                 ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier", "log_loss"]},
    "cv_other_note": "accuracy/precision/recall/F1 in cv_other use the default 0.5 cut, not the OOF threshold",
    "selection_rule": RULE_TEXT,
    "best_overall_model": best["model"],
    "best_overall_cv_primary_mean": round(float(best["cv_roc_auc_mean"]), 4),
    "best_overall_cv_primary_std": round(float(best["cv_roc_auc_std"]), 4),
    "one_sd_band_floor": round(floor, 4),
    "best_per_family": {f: n for f, n in family_best.items()},
    "margin_over_dummy": round(margin_dummy, 4),
    "margin_over_dummy_in_sd": round(margin_dummy / float(sel["cv_roc_auc_std"]), 1),
    "margin_over_baseline_logreg": round(float(sel["cv_roc_auc_mean"] - blr["cv_roc_auc_mean"]), 4),
    "beats_dummy_by_more_than_one_sd": bool(r4_pass),
    "ablations_of_selected": abl_sel,
    "n_configurations_tried": int(len(cv)),
    "n_configurations_eligible": int(len(elig)),
    "search_reproduction_max_abs_dev": max_dev,
    "nested_cv_rule_outer_roc_auc": round(procedure["outer_mean"], 4),
    "nested_cv_rule_outer_std": round(procedure["outer_std"], 4),
    "nested_cv_rule_families_picked": procedure["families_picked"],
    "fresh_folds_5x3_seed": FRESH_SEED,
    "fresh_folds_roc_auc_mean": round(float(fin_i.loc[SEL, "rep_roc_auc_mean"]), 4),
    "fresh_folds_roc_auc_std": round(float(fin_i.loc[SEL, "rep_roc_auc_std"]), 4),
    "reason": reason,
    "cv": f"StratifiedKFold(5, shuffle=True, random_state=42) on the {len(X_train):,}-row training split",
    "seed": SEED,
    "sklearn_version": sklearn.__version__,
    "rebuild": "PYTHONPATH=src:runs/adult; import selected_model; selected_model.build_selected_pipeline()",
    "holdout_used": False,
}
(OUT_DIR / "selection.json").write_text(json.dumps(selection, indent=1))
print(json.dumps(selection, indent=1))

# The importable helper must reproduce the CV row from the written selection.json.
chk = S.build_selected_pipeline(OUT_DIR / "selection.json", n_jobs=-1)
chk_auc = float(cross_val_score(chk, X_train, y_train, cv=stratified_cv(SEED), scoring=PRIMARY).mean())
assert abs(chk_auc - float(sel["cv_roc_auc_mean"])) < 1e-4, "build_selected_pipeline() does not reproduce CV"
print(f"build_selected_pipeline() CV ROC-AUC = {chk_auc:.6f} (table {sel['cv_roc_auc_mean']:.6f})")

(OUT_DIR / "search_summary.json").write_text(json.dumps(
    {"random_search": search_summary, "nested": nested_summary.reset_index().to_dict(orient="records"),
     "nested_rule_procedure": procedure}, indent=1, default=str))
print(f"total {time.time() - T0:.0f}s")
