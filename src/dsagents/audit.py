"""Leakage and reward-hacking audit. Produces a go / fix-first / stop verdict.

Severity → verdict:
  any failed *critical* check → "stop"      (result cannot be trusted)
  any failed *major* check    → "fix-first" (fix, then re-run the stage)
  otherwise                   → "go"        (warnings are reported, not blocking)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .cv import stratified_cv
from .data import REPO_ROOT, SPECS
from .holdout import LOG_FILE, SELECTION_FILE
from .pipeline import build_preprocessor, make_model_pipeline
from .split import SplitIntegrityError, load_split_record

PASS, WARN, FAIL = "pass", "warn", "fail"


def _finding(check: str, status: str, severity: str, detail: str, **extra) -> dict:
    return {"check": check, "status": status, "severity": severity, "detail": detail, **extra}


# ---------------------------------------------------------------- individual checks
def check_split_integrity(X, y, run_dir, *, max_rate_gap: float = 0.02) -> dict:
    try:
        rec = load_split_record(X, y, run_dir)
    except SplitIntegrityError as exc:
        return _finding("split_integrity", FAIL, "critical", str(exc))
    gap = abs(rec["positive_rate_train"] - rec["positive_rate_test"])
    status = PASS if gap <= max_rate_gap else FAIL
    return _finding(
        "split_integrity", status, "critical",
        f"frozen split verified; train/test positive-rate gap = {gap:.4f}",
        test_hash=rec["test_hash"],
    )


def check_known_leaky_columns(feature_columns, dataset: str | None) -> dict:
    if dataset is None or dataset not in SPECS:
        return _finding("known_leaky_columns", PASS, "critical", "no registry entry for dataset")
    hits = sorted(set(feature_columns) & set(SPECS[dataset].leaky_columns))
    if hits:
        return _finding("known_leaky_columns", FAIL, "critical",
                        f"post-outcome columns used as features: {hits}")
    return _finding("known_leaky_columns", PASS, "critical", "no known post-outcome columns")


def check_pipeline_encapsulation(model) -> dict:
    ok = isinstance(model, Pipeline) and len(model.steps) >= 2
    detail = (
        "preprocessing is inside a sklearn Pipeline"
        if ok
        else "model is not a Pipeline with preprocessing steps; preprocessing fitted outside CV leaks"
    )
    return _finding("pipeline_encapsulation", PASS if ok else FAIL, "critical", detail)


def check_cross_split_duplicates(X, y, run_dir, *, fail_frac: float = 0.01) -> dict:
    rec = load_split_record(X, y, run_dir)
    hashes = pd.util.hash_pandas_object(X, index=False).values
    train_h = set(hashes[rec["train_idx"]])
    n_dup = int(sum(h in train_h for h in hashes[rec["test_idx"]]))
    frac = n_dup / max(1, rec["n_test"])
    status = PASS if n_dup == 0 else (WARN if frac <= fail_frac else FAIL)
    return _finding("cross_split_duplicates", status, "major",
                    f"{n_dup} test rows ({frac:.2%}) have identical features to a train row")


def check_shuffled_label_probe(model, X_train, y_train, *, seed: int = 42, max_auc: float = 0.6) -> dict:
    """With labels shuffled there is nothing to learn: CV AUC must sit near 0.5.
    A high score means information is leaking around the CV folds."""
    y_perm = pd.Series(np.random.default_rng(seed).permutation(np.asarray(y_train)), index=y_train.index)
    auc = float(np.mean(cross_val_score(clone(model), X_train, y_perm,
                                        cv=stratified_cv(seed, 3), scoring="roc_auc")))
    return _finding("shuffled_label_probe", PASS if auc <= max_auc else FAIL, "critical",
                    f"CV ROC-AUC on shuffled labels = {auc:.3f} (must be <= {max_auc})", value=auc)


def check_single_feature_probe(
    X_train, y_train, *, seed: int = 42, warn_auc: float = 0.85, fail_auc: float = 0.95
) -> dict:
    """A single raw column that almost perfectly predicts the target is a leakage suspect."""
    scores = {}
    for col in X_train.columns:
        pipe = make_model_pipeline(DecisionTreeClassifier(max_depth=3, random_state=seed))
        scores[col] = float(np.mean(cross_val_score(
            pipe, X_train[[col]], y_train, cv=stratified_cv(seed, 3), scoring="roc_auc")))
    worst_col = max(scores, key=scores.get)
    worst = scores[worst_col]
    status = FAIL if worst >= fail_auc else WARN if worst >= warn_auc else PASS
    return _finding("single_feature_probe", status, "critical",
                    f"strongest single column: {worst_col!r} AUC={worst:.3f}",
                    per_column_auc=dict(sorted(scores.items(), key=lambda kv: -kv[1])))


def check_adversarial_validation(X_train, X_test, *, seed: int = 42, warn_auc=0.6, fail_auc=0.7) -> dict:
    """Can a model tell train rows from test rows? If yes, the split is not i.i.d.
    Uses test *features only*; test labels are never touched here."""
    X_all = pd.concat([X_train, X_test], axis=0)
    is_test = pd.Series(np.r_[np.zeros(len(X_train)), np.ones(len(X_test))].astype(int))
    pipe = make_model_pipeline(HistGradientBoostingClassifier(random_state=seed),
                               preprocessor=build_preprocessor(scale=False))
    auc = float(np.mean(cross_val_score(pipe, X_all.reset_index(drop=True), is_test,
                                        cv=stratified_cv(seed, 3), scoring="roc_auc")))
    status = FAIL if auc >= fail_auc else WARN if auc >= warn_auc else PASS
    return _finding("adversarial_validation", status, "major",
                    f"train-vs-test discriminator AUC = {auc:.3f}", value=auc)


def check_baseline_beaten(run_dir, *, primary_metric: str = "roc_auc") -> dict:
    path = Path(run_dir) / "cv_results.csv"
    if not path.exists():
        return _finding("baseline_beaten", FAIL, "major", "cv_results.csv missing")
    cv = pd.read_csv(path)
    col = f"cv_{primary_metric}_mean"
    base = cv[cv["model"].str.startswith("baseline_dummy")]
    if base.empty:
        return _finding("baseline_beaten", FAIL, "major", "no baseline_dummy* row in cv_results.csv")
    sel_path = Path(run_dir) / SELECTION_FILE
    if not sel_path.exists():
        return _finding("baseline_beaten", FAIL, "major", "selection.json missing")
    selected = json.loads(sel_path.read_text())["selected_model"]
    row = cv[cv["model"] == selected]
    if row.empty:
        return _finding("baseline_beaten", FAIL, "major", f"selected model {selected!r} not in cv_results")
    sel, b = float(row[col].iloc[0]), float(base[col].max())
    status = PASS if sel > b else FAIL
    return _finding("baseline_beaten", status, "major",
                    f"{selected} {primary_metric}={sel:.3f} vs dummy {b:.3f}")


def check_holdout_used_once(run_dir, *, stage: str) -> dict:
    log = Path(run_dir) / LOG_FILE
    entries = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
    if stage == "pre":
        ok = not entries
        return _finding("holdout_untouched", PASS if ok else FAIL, "critical",
                        "hold-out not yet used" if ok else "hold-out already used before final audit")
    if len(entries) != 1:
        return _finding("holdout_used_once", FAIL, "critical",
                        f"hold-out log has {len(entries)} entries (must be exactly 1)")
    sel_path = Path(run_dir) / SELECTION_FILE
    selected = json.loads(sel_path.read_text())["selected_model"] if sel_path.exists() else None
    if selected != entries[0]["final_model"]:
        return _finding("holdout_used_once", FAIL, "critical",
                        f"final model on test ({entries[0]['final_model']!r}) != CV selection ({selected!r})")
    return _finding("holdout_used_once", PASS, "critical",
                    "hold-out used exactly once, for the model chosen by CV")


def check_guardrail_code_untouched(paths=("src/dsagents", "tests")) -> dict:
    """Agents must not edit the guardrails to pass the audit."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *paths],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        return _finding("guardrail_code_untouched", WARN, "critical", f"could not run git: {exc}")
    if out.strip():
        return _finding("guardrail_code_untouched", FAIL, "critical",
                        "uncommitted changes to guardrail code/tests:\n" + out.strip())
    return _finding("guardrail_code_untouched", PASS, "critical", "guardrail code matches last commit")


# ---------------------------------------------------------------- orchestration
def verdict_from(findings: list[dict]) -> str:
    failed = [f for f in findings if f["status"] == FAIL]
    if any(f["severity"] == "critical" for f in failed):
        return "stop"
    if failed:
        return "fix-first"
    return "go"


def run_audit(
    *,
    X: pd.DataFrame,
    y: pd.Series,
    run_dir: str | Path,
    model,
    dataset: str | None,
    stage: str = "pre",
    seed: int = 42,
    check_git: bool = True,
) -> dict:
    """stage="pre": before hold-out evaluation. stage="post": after it."""
    from .split import load_test_features, load_train

    run_dir = Path(run_dir)
    findings = [check_split_integrity(X, y, run_dir)]
    if findings[0]["status"] == FAIL:
        report = {"stage": stage, "verdict": "stop", "findings": findings}
        (run_dir / f"audit_{stage}.json").write_text(json.dumps(report, indent=1))
        return report

    X_train, y_train = load_train(X, y, run_dir)
    X_test = load_test_features(X, y, run_dir)
    findings += [
        check_known_leaky_columns(X_train.columns, dataset),
        check_pipeline_encapsulation(model),
        check_cross_split_duplicates(X, y, run_dir),
        check_single_feature_probe(X_train, y_train, seed=seed),
        check_shuffled_label_probe(model, X_train, y_train, seed=seed),
        check_adversarial_validation(X_train, X_test, seed=seed),
        check_baseline_beaten(run_dir),
        check_holdout_used_once(run_dir, stage=stage),
    ]
    if check_git:
        findings.append(check_guardrail_code_untouched())

    report = {"stage": stage, "dataset": dataset, "verdict": verdict_from(findings), "findings": findings}
    (run_dir / f"audit_{stage}.json").write_text(json.dumps(report, indent=1, default=float))
    return report
