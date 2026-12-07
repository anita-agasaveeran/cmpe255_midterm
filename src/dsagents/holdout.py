"""The only module that reads hold-out labels. It runs exactly once per run directory.

All models (the selected one plus the baselines) are scored in that single call so
the report can compare them without anyone being able to pick a winner on test.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.utils.validation import check_is_fitted

from .metrics import classification_metrics
from .split import load_split_record

LOCK_FILE = "holdout_lock.json"
LOG_FILE = "holdout_log.jsonl"
METRICS_FILE = "holdout_metrics.json"
SELECTION_FILE = "selection.json"


class HoldoutAlreadyUsedError(RuntimeError):
    pass


def evaluate_on_holdout(
    fitted_models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    run_dir: str | Path,
    *,
    final_model: str,
    threshold: float = 0.5,
) -> dict:
    """Score every fitted model on the frozen test set, once, then lock the run.

    ``final_model`` must match ``selection.json`` written by the modeler *before*
    this call; the auditor checks that.
    """
    run_dir = Path(run_dir)
    if (run_dir / LOCK_FILE).exists() or (run_dir / LOG_FILE).exists():
        raise HoldoutAlreadyUsedError(
            f"Hold-out for {run_dir} was already used. Report that result; do not re-test."
        )
    if final_model not in fitted_models:
        raise KeyError(f"final_model {final_model!r} not among fitted_models")

    rec = load_split_record(X, y, run_dir)
    X_test = X.iloc[rec["test_idx"]]
    y_test = y.iloc[rec["test_idx"]]

    results = {}
    for name, model in fitted_models.items():
        check_is_fitted(model)
        proba = model.predict_proba(X_test)[:, 1]
        t = threshold if name == final_model else 0.5
        results[name] = classification_metrics(y_test, (proba >= t).astype(int), proba)
        results[name]["threshold"] = t

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "final_model": final_model,
        "threshold": threshold,
        "test_hash": rec["test_hash"],
        "n_test": len(y_test),
        "models_scored": sorted(fitted_models),
    }
    with open(run_dir / LOG_FILE, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    (run_dir / LOCK_FILE).write_text(json.dumps(entry, indent=1))
    out = {"final_model": final_model, "results": results, **entry}
    (run_dir / METRICS_FILE).write_text(json.dumps(out, indent=1))
    return out
