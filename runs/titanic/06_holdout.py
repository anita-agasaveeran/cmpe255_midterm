"""Stage 6 (titanic): the one-shot hold-out evaluation.

Run from the repo root:

    PYTHONPATH=src:runs/titanic .venv/bin/python runs/titanic/06_holdout.py

What it does:
  1. Check preconditions (audit "go", selection.json present, hold-out lock/log absent).
  2. Build the selected pipeline (selected_model.build_selected_pipeline()) plus the two dsagents
     baselines (features = features.make_features()), clone each and fit it on the frozen training split.
  3. Call dsagents.evaluate_on_holdout EXACTLY ONCE with all three fitted models, the selected name and
     the selected threshold. That call writes holdout_metrics.json, holdout_log.jsonl and holdout_lock.json.
  4. After the call, using the same fitted final model on the same test rows: ROC, PR, confusion matrix
     at the chosen threshold, calibration curve, permutation importance; write holdout.md.
     Nothing here re-selects a model or changes the threshold.

`--dry-run` exercises steps 2 and 4 on the TRAINING split only (in-sample predictions, outputs go to a
directory given by --dry-run-dir). It never calls evaluate_on_holdout and never reads test labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from dsagents import (  # noqa: E402
    baseline_models,
    classification_metrics,
    evaluate_on_holdout,
    load_dataset,
    load_train,
)
from dsagents.split import load_split_record  # noqa: E402

RUN_DIR = Path(__file__).resolve().parent
if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))
import features as F  # noqa: E402
import selected_model as S  # noqa: E402

DATASET = "titanic"
SEED = 42
METRICS = ["roc_auc", "pr_auc", "brier", "log_loss", "accuracy", "balanced_accuracy", "precision", "recall", "f1"]
LOWER_IS_BETTER = {"brier", "log_loss"}
BASELINES = ["baseline_dummy_prior", "baseline_logreg"]
N_BOOT = 2000


# --------------------------------------------------------------------------- helpers
def check_preconditions() -> dict:
    problems = []
    audit_path = RUN_DIR / "audit_pre.json"
    verdict_path = RUN_DIR / "verdicts" / "05_audit_pre.json"
    sel_path = RUN_DIR / "selection.json"
    for p, key in ((audit_path, "verdict"), (verdict_path, "verdict")):
        if not p.exists():
            problems.append(f"{p.name} missing")
        elif json.loads(p.read_text()).get(key) != "go":
            problems.append(f"{p} verdict is not 'go'")
    if not sel_path.exists():
        problems.append("selection.json missing")
    for name in ("holdout_lock.json", "holdout_log.jsonl", "holdout_metrics.json"):
        if (RUN_DIR / name).exists():
            problems.append(f"{name} already exists: hold-out already used")
    if problems:
        raise SystemExit("PRECONDITION FAILURE, refusing to run: " + "; ".join(problems))
    sel = json.loads(sel_path.read_text())
    if sel.get("holdout_used"):
        raise SystemExit("PRECONDITION FAILURE: selection.json says holdout_used=true")
    return sel


def build_and_fit(X_train, y_train, sel):
    models = {**baseline_models(features=F.make_features(), seed=SEED)}
    name = sel["selected_model"]
    assert name not in models, f"selected name {name!r} collides with a baseline name"
    models[name] = S.build_selected_pipeline()
    fitted = {n: clone(m).fit(X_train, y_train) for n, m in models.items()}
    return fitted


def bootstrap(y, probs: dict, final: str, seed=SEED, n=N_BOOT):
    """Percentile bootstrap of hold-out ROC-AUC per model and of (final - baseline_logreg)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    idx_all = np.arange(len(y))
    aucs = {k: [] for k in probs}
    diff = []
    for _ in range(n):
        i = rng.choice(idx_all, size=len(y), replace=True)
        if y[i].min() == y[i].max():
            continue
        cur = {k: roc_auc_score(y[i], p[i]) for k, p in probs.items()}
        for k, v in cur.items():
            aucs[k].append(v)
        if "baseline_logreg" in cur:
            diff.append(cur[final] - cur["baseline_logreg"])
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.std(v))) for k, v in aucs.items()}
    d = (float(np.mean(diff)), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))) if diff else None
    return ci, d


def make_figures(final_name, fitted, X_eval, y_eval, probs, threshold, fig_dir: Path, tag: str, errors: list):
    fig_dir.mkdir(parents=True, exist_ok=True)
    y_eval = np.asarray(y_eval)
    paths = []
    p_final = probs[final_name]
    colors = {final_name: "C0", "baseline_logreg": "C1", "baseline_dummy_prior": "0.5"}

    # ROC
    try:
        fig, ax = plt.subplots(figsize=(6, 5.5))
        for k, p in probs.items():
            fpr, tpr, _ = roc_curve(y_eval, p)
            ax.plot(fpr, tpr, color=colors.get(k), lw=2 if k == final_name else 1.2,
                    ls="-" if k == final_name else "--", label=f"{k} (AUC={roc_auc_score(y_eval, p):.3f})")
        pred = (p_final >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_eval, pred, labels=[0, 1]).ravel()
        ax.scatter([fp / (fp + tn)], [tp / (tp + fn)], color="C3", zorder=5, label=f"{final_name} @ t={threshold}")
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC curve ({tag}, n={len(y_eval)})"); ax.legend(loc="lower right", fontsize=8)
        p = fig_dir / "fig14_holdout_roc.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    except Exception:
        errors.append("ROC figure: " + traceback.format_exc())

    # PR
    try:
        fig, ax = plt.subplots(figsize=(6, 5.5))
        for k, p in probs.items():
            prec, rec, _ = precision_recall_curve(y_eval, p)
            ax.plot(rec, prec, color=colors.get(k), lw=2 if k == final_name else 1.2,
                    ls="-" if k == final_name else "--", label=f"{k} (AP={average_precision_score(y_eval, p):.3f})")
        pred = (p_final >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_eval, pred, labels=[0, 1]).ravel()
        ax.scatter([tp / (tp + fn)], [tp / max(tp + fp, 1)], color="C3", zorder=5, label=f"{final_name} @ t={threshold}")
        ax.axhline(y_eval.mean(), color="k", lw=0.6, ls=":", label=f"prevalence {y_eval.mean():.3f}")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02)
        ax.set_title(f"Precision-recall curve ({tag})"); ax.legend(loc="lower left", fontsize=8)
        p = fig_dir / "fig15_holdout_pr.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    except Exception:
        errors.append("PR figure: " + traceback.format_exc())

    # Confusion matrix at the chosen threshold (0.5 shown alongside for reference only)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, t in zip(axes, (threshold, 0.5)):
            cm = confusion_matrix(y_eval, (p_final >= t).astype(int), labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            for (r, c), v in np.ndenumerate(cm):
                ax.text(c, r, str(v), ha="center", va="center",
                        color="white" if v > cm.max() / 2 else "black", fontsize=13)
            ax.set_xticks([0, 1], ["pred 0 (died)", "pred 1 (survived)"])
            ax.set_yticks([0, 1], ["true 0", "true 1"])
            ttl = "chosen threshold" if t == threshold else "reference only"
            ax.set_title(f"t={t} ({ttl})")
        fig.suptitle(f"{final_name} confusion matrix ({tag})")
        p = fig_dir / "fig16_holdout_confusion.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    except Exception:
        errors.append("Confusion figure: " + traceback.format_exc())

    # Calibration
    try:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        for k in (final_name, "baseline_logreg"):
            if k not in probs:
                continue
            frac, mean_pred = calibration_curve(y_eval, probs[k], n_bins=10, strategy="quantile")
            ax.plot(mean_pred, frac, marker="o", color=colors.get(k), label=k)
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":", label="perfect")
        ax.set_ylabel("Observed survival rate"); ax.legend(fontsize=8)
        ax.set_title(f"Calibration, 10 quantile bins ({tag})")
        ax2.hist(p_final, bins=20, range=(0, 1), color="C0", alpha=0.7)
        ax2.axvline(threshold, color="C3", ls="--", label=f"t={threshold}")
        ax2.set_xlabel("Predicted probability"); ax2.set_ylabel("count"); ax2.legend(fontsize=8)
        p = fig_dir / "fig17_holdout_calibration.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    except Exception:
        errors.append("Calibration figure: " + traceback.format_exc())

    # Permutation importance (raw input columns, ROC-AUC) on the same rows
    perm = None
    try:
        r = permutation_importance(fitted[final_name], X_eval, y_eval, scoring="roc_auc",
                                   n_repeats=30, random_state=SEED, n_jobs=1)
        perm = pd.DataFrame({"feature": list(X_eval.columns), "mean_drop_roc_auc": r.importances_mean,
                             "std": r.importances_std}).sort_values("mean_drop_roc_auc", ascending=False)
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        pp = perm.iloc[::-1]
        ax.barh(pp["feature"], pp["mean_drop_roc_auc"], xerr=pp["std"], color="C0")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("Mean drop in ROC-AUC when column is permuted (30 repeats)")
        ax.set_title(f"Permutation importance, raw inputs ({tag})")
        p = fig_dir / "fig18_holdout_permutation_importance.png"; fig.tight_layout(); fig.savefig(p, dpi=130)
        plt.close(fig); paths.append(p)
    except Exception:
        errors.append("Permutation importance: " + traceback.format_exc())
    return paths, perm


def fmt(v, nd=4):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def write_report(path: Path, *, sel, out, extra_final_at_05, cv, ci, diff, perm, fig_paths, tag, errors):
    final = sel["selected_model"]
    t = sel["threshold"]
    res = out["results"]
    cv_mean, cv_sd = sel["cv_primary_mean"], sel["cv_primary_std"]
    ho_auc = res[final]["roc_auc"]
    lo, hi = cv_mean - 2 * cv_sd, cv_mean + 2 * cv_sd
    z = (ho_auc - cv_mean) / cv_sd
    inside = lo <= ho_auc <= hi

    L = []
    L.append(f"# Stage 6: hold-out evaluation (titanic){' [DRY RUN ON TRAINING DATA]' if tag != 'hold-out' else ''}\n")
    L.append(f"- Final model (from `selection.json`, fixed before this run): **{final}** "
             f"({sel['estimator_class']}, feature set `{sel['feature_set']}`, preprocessor `{sel['preprocessor']}`), "
             f"decision threshold **{t}** ({sel['threshold_method']}).")
    L.append(f"- Baselines: `baseline_dummy_prior`, `baseline_logreg` (dsagents.baseline_models with "
             f"features.make_features(), seed {SEED}), scored at threshold 0.5.")
    L.append(f"- All three were fitted on the frozen 1,047-row training split and scored by a single "
             f"`evaluate_on_holdout` call. Test rows: n = {out['n_test']}, test_hash `{out['test_hash'][:16]}...`, "
             f"timestamp {out['timestamp']}.")
    L.append("- Nothing was re-selected or re-tuned after the call. `selection.json` is unchanged.\n")

    L.append("## Headline\n")
    L.append(f"- Hold-out ROC-AUC of {final}: **{ho_auc:.4f}** (bootstrap 95% CI "
             f"{ci[final][0]:.3f} to {ci[final][1]:.3f}, {N_BOOT} resamples).")
    L.append(f"- CV ROC-AUC (5-fold, training split): {cv_mean:.4f} +/- {cv_sd:.4f}. "
             f"The plan's ~2-SD band is [{lo:.4f}, {hi:.4f}]. Hold-out - CV = {ho_auc - cv_mean:+.4f} "
             f"({z:+.2f} CV SD): **{'inside' if inside else 'OUTSIDE'} the band**.")
    if not inside:
        L.append(f"  - {'A large drop points to overfitting in selection.' if ho_auc < lo else 'A large gain is also suspicious; it is reported, not acted on.'}")
    L.append(f"- Other CV-style references: nested CV (selection across families) "
             f"{sel['nested_cv_select_across_families_roc_auc']:.4f} +/- {sel['nested_cv_select_across_families_std']:.4f}; "
             f"fresh 5x5 folds {sel['fresh_folds_5x5_roc_auc_mean']:.4f} +/- {sel['fresh_folds_5x5_roc_auc_std']:.4f}.")
    for b in BASELINES:
        L.append(f"- vs {b}: ROC-AUC {res[b]['roc_auc']:.4f} (final {ho_auc - res[b]['roc_auc']:+.4f}).")
    if diff is not None:
        L.append(f"- Paired bootstrap, final - baseline_logreg ROC-AUC: mean {diff[0]:+.4f}, 95% CI "
                 f"[{diff[1]:+.4f}, {diff[2]:+.4f}].")
    L.append("")

    L.append("## Hold-out metrics, all models\n")
    L.append("Final model at its chosen threshold (the official result); baselines at 0.5. Threshold-free metrics "
             "(ROC-AUC, PR-AUC, Brier, log loss) do not depend on the threshold. The last column is the final model "
             "at 0.5, computed afterwards from the same test predictions, for like-for-like comparison with CV "
             "and the baselines only.\n")
    cols = [f"{final} @ {t}", "baseline_logreg @ 0.5", "baseline_dummy_prior @ 0.5", f"{final} @ 0.5 (reference)"]
    L.append("| metric | " + " | ".join(cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    for m in METRICS:
        vals = [res[final][m], res["baseline_logreg"][m], res["baseline_dummy_prior"][m], extra_final_at_05[m]]
        arrow = " (lower better)" if m in LOWER_IS_BETTER else ""
        L.append(f"| {m}{arrow} | " + " | ".join(fmt(v) for v in vals) + " |")
    for m in ("positive_rate_pred",):
        vals = [res[final][m], res["baseline_logreg"][m], res["baseline_dummy_prior"][m], extra_final_at_05[m]]
        L.append(f"| {m} | " + " | ".join(fmt(v) for v in vals) + " |")
    L.append(f"| positive_rate_true | {fmt(res[final]['positive_rate_true'])} | | | |")
    def cm(d):
        c = d["confusion"]; return f"TN {c['tn']} / FP {c['fp']} / FN {c['fn']} / TP {c['tp']}"
    L.append(f"| confusion | {cm(res[final])} | {cm(res['baseline_logreg'])} | {cm(res['baseline_dummy_prior'])} | {cm(extra_final_at_05)} |")
    L.append("")
    L.append("Bootstrap 95% CI for hold-out ROC-AUC (percentile, resampled test rows): " + "; ".join(
        f"{k} [{v[0]:.3f}, {v[1]:.3f}]" for k, v in ci.items()) + ".\n")

    L.append("## CV vs hold-out\n")
    L.append("CV values are 5-fold stratified CV on the training split (`cv_results.csv`; threshold-dependent CV "
             "metrics there are at 0.5). Delta = hold-out - CV; z = delta / CV SD.\n")
    for name in [final] + BASELINES:
        L.append(f"**{name}**\n")
        L.append("| metric | CV mean +/- SD | hold-out @0.5 | delta | z | hold-out @ chosen t |")
        L.append("|---|---|---|---|---|---|")
        row = cv.get(name)
        ho05 = extra_final_at_05 if name == final else res[name]
        for m in METRICS:
            if row is None:
                L.append(f"| {m} | n/a | {fmt(ho05[m])} | | | |"); continue
            mu, sd = row[f"cv_{m}_mean"], row[f"cv_{m}_std"]
            d = ho05[m] - mu
            zz = d / sd if sd > 0 else float("nan")
            chosen = fmt(res[final][m]) if name == final else ""
            L.append(f"| {m} | {mu:.4f} +/- {sd:.4f} | {ho05[m]:.4f} | {d:+.4f} | {fmt(zz, 2)} | {chosen} |")
        L.append("")
    L.append(f"At the chosen threshold {t}: hold-out F1 {res[final]['f1']:.4f} vs out-of-fold F1 at that threshold "
             f"{sel['oof_f1_at_threshold']:.4f} on the training split.\n")

    if perm is not None:
        L.append("## Permutation importance on the test rows (raw input columns, drop in ROC-AUC, 30 repeats)\n")
        L.append("Descriptive only; nothing below feeds back into the model.\n")
        L.append("| column | mean drop | SD |"); L.append("|---|---|---|")
        for _, r in perm.iterrows():
            L.append(f"| {r['feature']} | {r['mean_drop_roc_auc']:+.4f} | {r['std']:.4f} |")
        L.append("")

    L.append("## Figures\n")
    for p in fig_paths:
        L.append(f"- `{p.relative_to(p.parents[3]) if tag == 'hold-out' else p}`")
    L.append("")
    if errors:
        L.append("## Errors during post-evaluation steps\n")
        for e in errors:
            L.append("```\n" + e + "\n```")
    path.write_text("\n".join(L) + "\n")


def load_cv_rows(names):
    df = pd.read_csv(RUN_DIR / "cv_results.csv")
    out = {}
    for n in names:
        r = df[df["model"] == n]
        if len(r) == 1:
            out[n] = r.iloc[0].to_dict()
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="training data only; never touches the hold-out")
    ap.add_argument("--dry-run-dir", type=Path, default=None)
    args = ap.parse_args()

    sel = check_preconditions()
    final = sel["selected_model"]
    threshold = float(sel["threshold"])

    X, y, _ = load_dataset(DATASET)
    X_train, y_train = load_train(X, y, RUN_DIR)
    fitted = build_and_fit(X_train, y_train, sel)
    assert set(fitted) == {final, *BASELINES}, sorted(fitted)
    print("fitted:", sorted(fitted), "| final:", final, "| threshold:", threshold, "| n_train:", len(y_train))

    errors: list[str] = []
    if args.dry_run:
        assert args.dry_run_dir is not None, "--dry-run needs --dry-run-dir"
        out_dir = args.dry_run_dir; out_dir.mkdir(parents=True, exist_ok=True)
        X_eval, y_eval = X_train, y_train
        results = {}
        for n, m in fitted.items():
            p = m.predict_proba(X_eval)[:, 1]
            tt = threshold if n == final else 0.5
            results[n] = classification_metrics(y_eval, (p >= tt).astype(int), p); results[n]["threshold"] = tt
        out = {"final_model": final, "results": results, "timestamp": "DRY-RUN", "test_hash": "DRY-RUN" * 3,
               "n_test": len(y_eval), "threshold": threshold}
        fig_dir, report_path, tag = out_dir / "figures", out_dir / "holdout.md", "dry run, training rows"
        pred_path = out_dir / "holdout_predictions.csv"
    else:
        # ======================= THE ONE AND ONLY HOLD-OUT CALL =======================
        out = evaluate_on_holdout(fitted, X, y, RUN_DIR, final_model=final, threshold=threshold)
        # ===============================================================================
        print(json.dumps({k: {m: round(v[m], 4) for m in METRICS} for k, v in out["results"].items()}, indent=1))
        rec = load_split_record(X, y, RUN_DIR)
        X_eval, y_eval = X.iloc[rec["test_idx"]], y.iloc[rec["test_idx"]]
        fig_dir, report_path, tag = RUN_DIR / "figures", RUN_DIR / "holdout.md", "hold-out"
        pred_path = RUN_DIR / "holdout_predictions.csv"

    # Everything below reuses the same fitted models and the same rows; no further evaluation calls.
    probs = {n: m.predict_proba(X_eval)[:, 1] for n, m in fitted.items()}
    for n in fitted:  # consistency check with the official numbers
        if abs(roc_auc_score(y_eval, probs[n]) - out["results"][n]["roc_auc"]) > 1e-12:
            errors.append(f"ROC-AUC recomputation mismatch for {n}")
    try:
        pd.DataFrame({"row_index": X_eval.index, "y_true": np.asarray(y_eval),
                      **{f"proba_{n}": p for n, p in probs.items()},
                      f"pred_{final}_t{threshold}": (probs[final] >= threshold).astype(int)}
                     ).to_csv(pred_path, index=False)
    except Exception:
        errors.append("predictions CSV: " + traceback.format_exc())

    p5 = probs[final]
    extra_final_at_05 = classification_metrics(y_eval, (p5 >= 0.5).astype(int), p5)
    ci, diff = bootstrap(y_eval, probs, final)
    fig_paths, perm = make_figures(final, fitted, X_eval, y_eval, probs, threshold, fig_dir, tag, errors)
    cv = load_cv_rows([final] + BASELINES)
    write_report(report_path, sel=sel, out=out, extra_final_at_05=extra_final_at_05, cv=cv, ci=ci, diff=diff,
                 perm=perm, fig_paths=fig_paths, tag=tag, errors=errors)
    summary = {"final": final, "holdout_roc_auc": out["results"][final]["roc_auc"],
               "cv_roc_auc": sel["cv_primary_mean"], "cv_sd": sel["cv_primary_std"],
               "bootstrap_ci": ci, "diff_vs_baseline_logreg": diff,
               "figures": [str(p) for p in fig_paths], "report": str(report_path), "errors": errors}
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
