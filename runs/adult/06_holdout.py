"""Stage 6 (adult): the ONE hold-out evaluation.

Run from the repo root:
    PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/06_holdout.py              # the real, single call
    ADULT06_DRY=1 ADULT06_OUT=<scratch> PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/06_holdout.py

Dry mode (development only) never touches the test rows and never calls evaluate_on_holdout. It splits the
TRAINING rows with the first fold of stratified_cv(42), fits on 4/5 and runs the post-call analysis on the
other 1/5, writing only to ADULT06_OUT (which must not be runs/adult).

Real mode:
  1. Fit every model on load_train(...) rows (clone of the unfitted pipeline).
  2. ONE evaluate_on_holdout(...) call with all four models -> holdout_metrics.json, holdout_log.jsonl,
     holdout_lock.json. final_model / threshold come from selection.json, which is never edited here.
  3. From the same fitted models and the same test rows (in memory only; no labels or predictions are written):
     figures (ROC, PR, confusion at the chosen threshold, calibration), per-group metrics for sex and race
     (descriptive only) -> holdout_groups.json, bootstrap CIs, and holdout.md.

Models scored (a single dict):
  baseline_logreg             SELECTED. selected_model.build_selected_pipeline() (logreg_sharedprep, full, max_iter=2000)
  baseline_dummy_prior        dsagents.baseline_models(features=features.make_features(), seed=42)
  ref_no_capital              REFERENCE ONLY. Selected config on the no_capital feature set
                              (= cv_results.csv row baseline_logreg__ABL_no_capital).
  ref_hist_gb_default__full   REFERENCE ONLY. CV runner-up hist_gb_default__full (hist_gb, full, {"random_state": 42}).
The reference rows are not candidates. Nothing is re-selected after the call.
"""
from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import features  # noqa: E402  (by name, so pickled pipelines resolve features.* classes)
import selected_model  # noqa: E402
from dsagents import (  # noqa: E402
    baseline_models,
    classification_metrics,
    evaluate_on_holdout,
    load_dataset,
    load_train,
    stratified_cv,
)

warnings.filterwarnings("ignore", category=FutureWarning)

DATASET = "adult"
SEED = 42
RUN_DIR = Path("runs/adult")
DRY = os.environ.get("ADULT06_DRY") == "1"
OUT_DIR = Path(os.environ.get("ADULT06_OUT", RUN_DIR))
FIG_DIR = OUT_DIR / "figures"
FITTED_PICKLE = os.environ.get("ADULT06_FITTED_PICKLE")  # optional scratch copy of the fitted models
if DRY:
    assert OUT_DIR.resolve() != RUN_DIR.resolve(), "dry runs must not write into runs/adult"
else:
    assert OUT_DIR.resolve() == RUN_DIR.resolve()
FIG_DIR.mkdir(parents=True, exist_ok=True)

sel = selected_model.load_selection()
FINAL = sel["selected_model"]
THRESH = float(sel["threshold"])
assert FINAL == "baseline_logreg" and abs(THRESH - 0.39) < 1e-12, (FINAL, THRESH)
assert sel.get("holdout_used") is False

REF_NOCAP = "ref_no_capital"
REF_HGB = "ref_hist_gb_default__full"
DUMMY = "baseline_dummy_prior"
ORDER = [FINAL, DUMMY, REF_NOCAP, REF_HGB]
CV_ROW = {FINAL: "baseline_logreg", DUMMY: "baseline_dummy_prior",
          REF_NOCAP: "baseline_logreg__ABL_no_capital", REF_HGB: "hist_gb_default__full"}
ROLE = {FINAL: "SELECTED (final)", DUMMY: "baseline", REF_NOCAP: "reference only (conservative, no capital-gain/loss)",
        REF_HGB: "reference only (CV runner-up, not selected)"}

# ------------------------------------------------------------------------------------------- models
cv_tab = pd.read_csv(RUN_DIR / "cv_results.csv").set_index("model")
for n in CV_ROW.values():
    assert n in cv_tab.index, n
hgb_row = cv_tab.loc["hist_gb_default__full"]
nocap_row = cv_tab.loc["baseline_logreg__ABL_no_capital"]
assert (hgb_row["family"], hgb_row["feature_set"]) == ("hist_gb", "full")
assert (nocap_row["family"], nocap_row["feature_set"]) == (sel["family"], "no_capital")

models = {
    FINAL: selected_model.build_selected_pipeline(),
    DUMMY: baseline_models(features=features.make_features(), seed=SEED)[DUMMY],
    REF_NOCAP: selected_model.build_pipeline(nocap_row["family"], "no_capital",
                                             json.loads(nocap_row["hyperparameters"])),
    REF_HGB: selected_model.build_pipeline(hgb_row["family"], hgb_row["feature_set"],
                                           json.loads(hgb_row["hyperparameters"])),
}
assert json.loads(nocap_row["hyperparameters"]) == sel["hyperparameters"]
assert json.loads(hgb_row["hyperparameters"]) == {"random_state": SEED}
assert list(models) == ORDER

X, y, _ = load_dataset(DATASET)
X_train, y_train = load_train(X, y, RUN_DIR)
y_train = y_train.astype(int)
print(f"train rows={len(X_train)} pos rate={y_train.mean():.4f}  final={FINAL} thr={THRESH}  dry={DRY}", flush=True)

if DRY:
    tr, va = next(iter(stratified_cv(SEED).split(X_train, y_train)))
    X_fit, y_fit = X_train.iloc[tr], y_train.iloc[tr]
    X_eval, y_eval = X_train.iloc[va], y_train.iloc[va]
else:
    X_fit, y_fit = X_train, y_train

fitted = {name: clone(m).fit(X_fit, y_fit) for name, m in models.items()}
print("fitted:", list(fitted), flush=True)

# The selected pipeline must be the same model the dsagents baseline_logreg object was during CV.
chk = clone(baseline_models(features=features.make_features(), seed=SEED)["baseline_logreg"]).fit(X_fit, y_fit)
probe = X_fit.iloc[:2000]
dev = float(np.abs(chk.predict_proba(probe)[:, 1] - fitted[FINAL].predict_proba(probe)[:, 1]).max())
print(f"selected pipeline vs dsagents baseline_logreg: max |dp| on 2000 training rows = {dev:.2e}")
assert dev < 1e-8

if FITTED_PICKLE:
    Path(FITTED_PICKLE).write_bytes(pickle.dumps(fitted))

# ------------------------------------------------------------------------------- the single call
if DRY:
    out = {"final_model": FINAL, "results": {}}
    for name, m in fitted.items():
        p = m.predict_proba(X_eval)[:, 1]
        t = THRESH if name == FINAL else 0.5
        out["results"][name] = {**classification_metrics(y_eval, (p >= t).astype(int), p), "threshold": t}
    out["n_test"] = len(y_eval)
    print("[dry] stand-in metrics on a TRAINING fold (no hold-out rows used)")
else:
    out = evaluate_on_holdout(fitted, X, y, RUN_DIR, final_model=FINAL, threshold=THRESH)
    print(f"evaluate_on_holdout done: n_test={out['n_test']} test_hash={out['test_hash']}", flush=True)
    # Same test rows, in memory only (labels are never written to disk).
    from dsagents.split import load_split_record
    test_idx = load_split_record(X, y, RUN_DIR)["test_idx"]
    X_eval, y_eval = X.iloc[test_idx], y.iloc[test_idx].astype(int)
    assert len(y_eval) == out["n_test"]

res = out["results"]
for n in ORDER:
    r = res[n]
    print(f"{n:28s} roc_auc={r['roc_auc']:.4f} pr_auc={r['pr_auc']:.4f} f1={r['f1']:.4f} "
          f"recall={r['recall']:.4f} precision={r['precision']:.4f} thr={r['threshold']}")

# ============================================================== post-call analysis (in memory only)
yv = y_eval.to_numpy()
proba = {n: fitted[n].predict_proba(X_eval)[:, 1] for n in ORDER}
# Recomputed numbers must equal what evaluate_on_holdout reported (same models, same rows).
for n in ORDER:
    t = THRESH if n == FINAL else 0.5
    m = classification_metrics(yv, (proba[n] >= t).astype(int), proba[n])
    for k in ("roc_auc", "pr_auc", "f1", "brier"):
        assert abs(m[k] - res[n][k]) < 1e-12, (n, k)
p_final = proba[FINAL]
pred_final = (p_final >= THRESH).astype(int)
# Final model also at the default 0.5 cut (descriptive; the reference rows were scored at 0.5).
final_at_05 = classification_metrics(yv, (p_final >= 0.5).astype(int), p_final)

# Bootstrap (descriptive): CIs for the final model and the paired delta vs the references.
rng = np.random.default_rng(SEED)
B = 1000
boot = {"final_roc_auc": [], "final_pr_auc": [], "d_roc_hgb_minus_final": [], "d_pr_hgb_minus_final": [],
        "d_roc_final_minus_nocap": []}
nv = len(yv)
for _ in range(B):
    i = rng.integers(0, nv, nv)
    yb = yv[i]
    if yb.min() == yb.max():
        continue
    a_f, p_f = roc_auc_score(yb, p_final[i]), average_precision_score(yb, p_final[i])
    boot["final_roc_auc"].append(a_f)
    boot["final_pr_auc"].append(p_f)
    boot["d_roc_hgb_minus_final"].append(roc_auc_score(yb, proba[REF_HGB][i]) - a_f)
    boot["d_pr_hgb_minus_final"].append(average_precision_score(yb, proba[REF_HGB][i]) - p_f)
    boot["d_roc_final_minus_nocap"].append(a_f - roc_auc_score(yb, proba[REF_NOCAP][i]))
ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
point = {"final_roc_auc": res[FINAL]["roc_auc"], "final_pr_auc": res[FINAL]["pr_auc"],
         "d_roc_hgb_minus_final": res[REF_HGB]["roc_auc"] - res[FINAL]["roc_auc"],
         "d_pr_hgb_minus_final": res[REF_HGB]["pr_auc"] - res[FINAL]["pr_auc"],
         "d_roc_final_minus_nocap": res[FINAL]["roc_auc"] - res[REF_NOCAP]["roc_auc"]}

# ------------------------------------------------------------------------------- figures
LABEL = {FINAL: f"{FINAL} (selected)", DUMMY: DUMMY, REF_NOCAP: f"{REF_NOCAP} (reference)",
         REF_HGB: f"{REF_HGB} (reference)"}
STYLE = {FINAL: dict(color="C0", lw=2.2), DUMMY: dict(color="grey", lw=1, ls=":"),
         REF_NOCAP: dict(color="C2", lw=1.2, ls="--"), REF_HGB: dict(color="C1", lw=1.2, ls="-.")}
figs = []

fig, ax = plt.subplots(figsize=(6.2, 5.6))
for n in ORDER:
    fpr, tpr, _ = roc_curve(yv, proba[n])
    ax.plot(fpr, tpr, label=f"{LABEL[n]}  AUC={res[n]['roc_auc']:.4f}", **STYLE[n])
fpr_t = ((pred_final == 1) & (yv == 0)).sum() / (yv == 0).sum()
tpr_t = ((pred_final == 1) & (yv == 1)).sum() / (yv == 1).sum()
ax.scatter([fpr_t], [tpr_t], color="C0", zorder=5, label=f"selected @ threshold {THRESH}")
ax.set(xlabel="False positive rate", ylabel="True positive rate",
       title=f"Hold-out ROC (n={nv})" if not DRY else "DRY RUN (training fold) ROC")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
figs.append(FIG_DIR / "fig15_holdout_roc.png")
fig.savefig(figs[-1], dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 5.6))
for n in ORDER:
    prec, rec, _ = precision_recall_curve(yv, proba[n])
    ax.plot(rec, prec, label=f"{LABEL[n]}  AP={res[n]['pr_auc']:.4f}", **STYLE[n])
ax.scatter([res[FINAL]["recall"]], [res[FINAL]["precision"]], color="C0", zorder=5,
           label=f"selected @ threshold {THRESH}")
ax.axhline(yv.mean(), color="grey", lw=0.8, ls=":")
ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
       title=f"Hold-out precision-recall (base rate {yv.mean():.3f})" if not DRY else "DRY RUN PR")
ax.legend(fontsize=7.5, loc="lower left")
fig.tight_layout()
figs.append(FIG_DIR / "fig16_holdout_pr.png")
fig.savefig(figs[-1], dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
cm = confusion_matrix(yv, pred_final, labels=[0, 1])
ConfusionMatrixDisplay(cm, display_labels=["<=50K", ">50K"]).plot(ax=axes[0], cmap="Blues", colorbar=False,
                                                                    values_format="d")
axes[0].set_title(f"{FINAL} @ threshold {THRESH} (counts)")
cmn = confusion_matrix(yv, pred_final, labels=[0, 1], normalize="true")
ConfusionMatrixDisplay(cmn, display_labels=["<=50K", ">50K"]).plot(ax=axes[1], cmap="Blues", colorbar=False,
                                                                     values_format=".3f")
axes[1].set_title("row-normalised (recall per true class)")
fig.suptitle("Hold-out confusion matrix" if not DRY else "DRY RUN confusion matrix")
fig.tight_layout()
figs.append(FIG_DIR / "fig17_holdout_confusion.png")
fig.savefig(figs[-1], dpi=130)
plt.close(fig)

fig, (ax, axh) = plt.subplots(2, 1, figsize=(6.2, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
calib = {}
for n in (FINAL, REF_HGB):
    frac, mean_p = calibration_curve(yv, proba[n], n_bins=10, strategy="quantile")
    calib[n] = {"mean_predicted": mean_p.tolist(), "fraction_positive": frac.tolist()}
    ax.plot(mean_p, frac, marker="o" if n == FINAL else "s", ms=4,
            label=f"{LABEL[n]}  Brier={res[n]['brier']:.4f}", **STYLE[n])
ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
ax.axvline(THRESH, color="C0", lw=0.8, ls="--")
ax.set(ylabel="Observed fraction positive", title="Hold-out calibration (10 quantile bins)" if not DRY else "DRY")
ax.legend(fontsize=7.5, loc="upper left")
axh.hist(p_final, bins=40, color="C0", alpha=0.7)
axh.set(xlabel="Predicted probability (selected model)", ylabel="count")
fig.tight_layout()
figs.append(FIG_DIR / "fig18_holdout_calibration.png")
fig.savefig(figs[-1], dpi=130)
plt.close(fig)

# ------------------------------------------------------------------------------- per-group metrics
def group_metrics(col: str) -> list[dict]:
    rows = []
    g = X_eval[col].astype(str).to_numpy()
    for lvl in pd.Series(g).value_counts().index:
        m = g == lvl
        yt, yp, pp = yv[m], pred_final[m], p_final[m]
        tp = int(((yp == 1) & (yt == 1)).sum())
        n_pos, n_pp = int(yt.sum()), int(yp.sum())
        rows.append({
            "group": lvl, "n": int(m.sum()), "n_positive": n_pos, "base_rate": float(yt.mean()),
            "positive_prediction_rate": float(yp.mean()),
            "recall": (tp / n_pos) if n_pos else None,
            "precision": (tp / n_pp) if n_pp else None,
            "n_predicted_positive": n_pp,
            "roc_auc": float(roc_auc_score(yt, pp)) if 0 < n_pos < m.sum() else None,
            "small_group_warning": bool(n_pos < 50),
        })
    return rows


groups = {
    "description": ("Per-group metrics of the selected model on the hold-out at its fixed threshold. "
                    "Descriptive only: nothing was tuned or re-selected on them."),
    "final_model": FINAL, "threshold": THRESH, "n_test": nv,
    "overall": {"n": nv, "n_positive": int(yv.sum()), "base_rate": float(yv.mean()),
                "positive_prediction_rate": float(pred_final.mean()), "recall": res[FINAL]["recall"],
                "precision": res[FINAL]["precision"], "roc_auc": res[FINAL]["roc_auc"]},
    "sex": group_metrics("sex"),
    "race": group_metrics("race"),
    "note": "small_group_warning = fewer than 50 positives in the group; its recall/precision are noisy.",
    "dry_run": DRY,
}
(OUT_DIR / "holdout_groups.json").write_text(json.dumps(groups, indent=1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 5]})
for ax, col in zip(axes, ("sex", "race")):
    df = pd.DataFrame(groups[col]).set_index("group")
    df[["base_rate", "positive_prediction_rate", "recall", "precision"]].astype(float).plot.bar(ax=ax, rot=20)
    ax.set_xticklabels([f"{g}\n(n={df.loc[g, 'n']})" for g in df.index], fontsize=7.5)
    ax.set(ylim=(0, 1), xlabel="", title=f"{col} @ threshold {THRESH}")
    ax.legend(fontsize=7)
fig.suptitle("Hold-out per-group metrics of the selected model (descriptive only)")
fig.tight_layout()
figs.append(FIG_DIR / "fig19_holdout_groups.png")
fig.savefig(figs[-1], dpi=130)
plt.close(fig)

# ------------------------------------------------------------------------------- CV vs hold-out
cv_mean, cv_sd = float(sel["cv_primary_mean"]), float(sel["cv_primary_std"])
h_auc = res[FINAL]["roc_auc"]
gap = h_auc - cv_mean
in_2sd = abs(gap) <= 2 * cv_sd
in_pm01 = abs(h_auc - 0.928) <= 0.01
in_alarm = 0.915 <= h_auc <= 0.94
pr_gap = res[FINAL]["pr_auc"] - float(sel["cv_pr_auc_mean"])
pr_in_2sd = abs(pr_gap) <= 2 * float(sel["cv_pr_auc_std"])

summary = {"final_model": FINAL, "threshold": THRESH, "n_test": nv,
           "holdout_roc_auc": h_auc, "holdout_pr_auc": res[FINAL]["pr_auc"],
           "cv_roc_auc_mean": cv_mean, "cv_roc_auc_std": cv_sd, "gap_roc_auc": gap,
           "gap_in_cv_sd": gap / cv_sd, "within_2_cv_sd": in_2sd, "within_pm_0.01_of_0.928": in_pm01,
           "inside_preaudit_alarm_band_0.915_0.94": in_alarm, "gap_pr_auc": pr_gap, "pr_within_2_cv_sd": pr_in_2sd,
           "bootstrap_ci95": ci, "bootstrap_point": point, "bootstrap_reps": len(boot["final_roc_auc"]),
           "final_at_0.5": final_at_05, "calibration_bins": calib}
print(json.dumps({k: v for k, v in summary.items() if k not in ("calibration_bins", "final_at_0.5")}, indent=1))

# ------------------------------------------------------------------------------- holdout.md
METRICS = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier", "log_loss",
           "positive_rate_pred"]


def f4(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


L = []
L.append(f"# Adult: hold-out evaluation (stage 6){' [DRY RUN, training fold stand-in]' if DRY else ''}\n")
L.append(f"**One call.** `evaluate_on_holdout` was called once with four fitted models on the frozen test split "
         f"(n = {nv}, positives = {int(yv.sum())}, base rate {yv.mean():.4f}). Final model = `{FINAL}` from "
         f"`selection.json`, threshold = {THRESH} (OOF-F1 threshold from stage 4). The other models were scored at "
         f"the default 0.5 cut by `evaluate_on_holdout`. All models were fit on the {len(X_fit):,} training rows only. "
         f"`selection.json` was not changed, and nothing was re-selected after the call. No test labels or "
         f"predictions were written to disk; every number below was computed in memory from the same fitted models "
         f"and the same test rows.\n")
L.append("Roles: " + "; ".join(f"`{n}` = {ROLE[n]}" for n in ORDER) + ".\n")
L.append("## Headline\n")
L.append(f"- **Hold-out ROC-AUC {h_auc:.4f}** (bootstrap 95% CI {ci['final_roc_auc'][0]:.4f}–{ci['final_roc_auc'][1]:.4f}) "
         f"vs CV {cv_mean:.4f} ± {cv_sd:.4f}: gap {gap:+.4f} = {gap / cv_sd:+.2f} CV SDs. "
         f"Within 2 CV SDs: **{'yes' if in_2sd else 'no'}**. Within ±0.01 of the pre-audit's 0.928: "
         f"**{'yes' if in_pm01 else 'no'}**. Inside the pre-audit's investigate-if-outside band 0.915–0.94: "
         f"**{'yes' if in_alarm else 'no'}**.")
L.append(f"- **Hold-out PR-AUC {res[FINAL]['pr_auc']:.4f}** (95% CI {ci['final_pr_auc'][0]:.4f}–{ci['final_pr_auc'][1]:.4f}) "
         f"vs CV {sel['cv_pr_auc_mean']:.4f} ± {sel['cv_pr_auc_std']:.4f}: gap {pr_gap:+.4f} "
         f"({'within' if pr_in_2sd else 'outside'} 2 CV SDs).")
L.append(f"- **Conservative figure (no capital-gain/loss): ROC-AUC {res[REF_NOCAP]['roc_auc']:.4f}, PR-AUC "
         f"{res[REF_NOCAP]['pr_auc']:.4f}** (CV 0.8934 / 0.7141). Removing the capital columns costs "
         f"{point['d_roc_final_minus_nocap']:.4f} ROC-AUC on hold-out (95% CI {ci['d_roc_final_minus_nocap'][0]:.4f}–"
         f"{ci['d_roc_final_minus_nocap'][1]:.4f}).")
L.append(f"- At threshold {THRESH}: recall {res[FINAL]['recall']:.4f}, precision {res[FINAL]['precision']:.4f}, "
         f"F1 {res[FINAL]['f1']:.4f} (OOF F1 at this threshold in stage 4: {sel['oof_f1_at_threshold']:.4f}). "
         f"At the default 0.5 cut the same model would have recall {final_at_05['recall']:.4f}, precision "
         f"{final_at_05['precision']:.4f}, F1 {final_at_05['f1']:.4f}.\n")

L.append("## All models on every metric (hold-out)\n")
L.append("| model | role | threshold | " + " | ".join(METRICS) + " | TN | FP | FN | TP |")
L.append("|---|---|---|" + "---|" * (len(METRICS) + 4))
for n in ORDER:
    r = res[n]
    c = r["confusion"]
    L.append(f"| `{n}` | {ROLE[n]} | {r['threshold']} | " + " | ".join(f4(r[k]) for k in METRICS)
             + f" | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} |")
r = final_at_05
c = r["confusion"]
L.append(f"| `{FINAL}` @ 0.5 (descriptive, same predictions) | selected, default cut | 0.5 | "
         + " | ".join(f4(r[k]) for k in METRICS) + f" | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} |")
L.append("\nThreshold-dependent columns of the reference and dummy rows use 0.5, so compare them with the "
         "`@ 0.5` row of the selected model, not with its 0.39 row. ROC-AUC, PR-AUC, Brier and log-loss do not "
         "depend on the threshold.\n")

L.append("## CV vs hold-out\n")
L.append("CV = `StratifiedKFold(5, shuffle=True, random_state=42)` on the training split (`cv_results.csv`; "
         "the selected row's values also appear in `selection.json`). The CV threshold metrics use the 0.5 cut.\n")
L.append("| model | CV ROC-AUC | hold-out ROC-AUC | Δ | Δ / CV SD | CV PR-AUC | hold-out PR-AUC | Δ | CV Brier | hold-out Brier |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for n in ORDER:
    row = cv_tab.loc[CV_ROW[n]]
    m_, s_ = float(row["cv_roc_auc_mean"]), float(row["cv_roc_auc_std"])
    d = res[n]["roc_auc"] - m_
    dsd = f"{d / s_:+.2f}" if s_ > 0 else "n/a"
    L.append(f"| `{n}` (CV row `{CV_ROW[n]}`) | {m_:.4f} ± {s_:.4f} | {res[n]['roc_auc']:.4f} | {d:+.4f} | {dsd} | "
             f"{float(row['cv_pr_auc_mean']):.4f} ± {float(row['cv_pr_auc_std']):.4f} | {res[n]['pr_auc']:.4f} | "
             f"{res[n]['pr_auc'] - float(row['cv_pr_auc_mean']):+.4f} | {float(row['cv_brier_mean']):.4f} | "
             f"{res[n]['brier']:.4f} |")
L.append(f"\nOther CV references for the selected model: nested CV of the whole selection rule "
         f"{sel['nested_cv_rule_outer_roc_auc']:.4f} ± {sel['nested_cv_rule_outer_std']:.4f}; fresh 5×3 folds "
         f"(seed 2026) {sel['fresh_folds_roc_auc_mean']:.4f} ± {sel['fresh_folds_roc_auc_std']:.4f}.\n")
row = cv_tab.loc["baseline_logreg"]
L.append(f"Threshold metrics of the selected model, CV at 0.5 vs hold-out at 0.5: accuracy {float(row['cv_accuracy_mean']):.4f} "
         f"vs {final_at_05['accuracy']:.4f}, precision {float(row['cv_precision_mean']):.4f} vs {final_at_05['precision']:.4f}, "
         f"recall {float(row['cv_recall_mean']):.4f} vs {final_at_05['recall']:.4f}, F1 {float(row['cv_f1_mean']):.4f} vs "
         f"{final_at_05['f1']:.4f}.\n")

L.append("## The LR-vs-HGB pick on hold-out (reference only)\n")
L.append(f"`{REF_HGB}` was the best CV row (0.9301 ± 0.0033) but the fixed rule picked the simpler LR. On hold-out: "
         f"HGB − LR = {point['d_roc_hgb_minus_final']:+.4f} ROC-AUC (paired bootstrap 95% CI "
         f"{ci['d_roc_hgb_minus_final'][0]:+.4f} to {ci['d_roc_hgb_minus_final'][1]:+.4f}) and "
         f"{point['d_pr_hgb_minus_final']:+.4f} PR-AUC (95% CI {ci['d_pr_hgb_minus_final'][0]:+.4f} to "
         f"{ci['d_pr_hgb_minus_final'][1]:+.4f}). In CV the gap was +0.0019 ROC-AUC / +0.0055 PR-AUC "
         f"(fresh folds +0.0017 / +0.0052). This is reported for transparency only. The selection stands, and the "
         f"hold-out is not used to switch models.\n")

L.append(f"## Per-group metrics of the selected model (threshold {THRESH}, descriptive only)\n")
L.append("Required by the plan. Nothing was tuned on these numbers. Groups with fewer than 50 positives are marked *; "
         "their recall/precision are noisy. Positive-prediction rate = share of the group predicted >50K.\n")
for col in ("sex", "race"):
    L.append(f"**{col}**\n")
    L.append("| group | n | positives | base rate | positive-prediction rate | recall | precision | ROC-AUC |")
    L.append("|---|---|---|---|---|---|---|---|")
    for g in groups[col]:
        star = " *" if g["small_group_warning"] else ""
        L.append(f"| {g['group']}{star} | {g['n']} | {g['n_positive']} | {g['base_rate']:.4f} | "
                 f"{g['positive_prediction_rate']:.4f} | {f4(g['recall'])} | {f4(g['precision'])} | {f4(g['roc_auc'])} |")
    L.append("")
o = groups["overall"]
L.append(f"Overall: n {o['n']}, base rate {o['base_rate']:.4f}, positive-prediction rate "
         f"{o['positive_prediction_rate']:.4f}, recall {o['recall']:.4f}, precision {o['precision']:.4f}.\n")

L.append("## Figures\n")
for fp in figs:
    L.append(f"- `{fp}`")
L.append("")
L.append("## Artifacts\n")
L.append("- `runs/adult/06_holdout.py`, `runs/adult/holdout_metrics.json` (written by `evaluate_on_holdout`), "
         "`runs/adult/holdout_log.jsonl`, `runs/adult/holdout_lock.json`, `runs/adult/holdout_groups.json`, "
         "`runs/adult/holdout_summary.json` (gap checks, bootstrap CIs, calibration bins), `runs/adult/holdout.md`, figures above.\n")
(OUT_DIR / "holdout.md").write_text("\n".join(L))
(OUT_DIR / "holdout_summary.json").write_text(json.dumps(summary, indent=1, default=float))  # aggregates only
print("wrote", OUT_DIR / "holdout.md", OUT_DIR / "holdout_groups.json", *figs, sep="\n  ")
