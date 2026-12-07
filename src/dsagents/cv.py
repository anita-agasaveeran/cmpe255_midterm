"""Model selection on the training set only: stratified K-fold CV, multi-metric."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from .metrics import CV_SCORING


def stratified_cv(seed: int = 42, n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cross_validate_models(
    models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    seed: int = 42,
    n_splits: int = 5,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Return one row per model with mean/std CV score and train score for every metric."""
    cv = stratified_cv(seed, n_splits)
    rows = []
    for name, model in models.items():
        res = cross_validate(
            clone(model), X_train, y_train, cv=cv, scoring=CV_SCORING,
            return_train_score=True, error_score="raise",
        )
        row = {"model": name, "fit_time_s": float(np.mean(res["fit_time"]))}
        for key in CV_SCORING:
            sign = -1.0 if key.startswith("neg_") else 1.0
            label = key.removeprefix("neg_")
            row[f"cv_{label}_mean"] = sign * float(np.mean(res[f"test_{key}"]))
            row[f"cv_{label}_std"] = float(np.std(res[f"test_{key}"]))
            row[f"train_{label}_mean"] = sign * float(np.mean(res[f"train_{key}"]))
        row["overfit_gap_roc_auc"] = row["train_roc_auc_mean"] - row["cv_roc_auc_mean"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if out_path is not None:
        df.to_csv(out_path, index=False)
    return df


def select_threshold_oof(
    model, X_train: pd.DataFrame, y_train: pd.Series, *, seed: int = 42, n_splits: int = 5
) -> tuple[float, float]:
    """Pick the decision threshold that maximises F1 on out-of-fold predictions.

    Thresholds are chosen on training data only, never on the hold-out set.
    Returns (threshold, oof_f1).
    """
    proba = cross_val_predict(
        clone(model), X_train, y_train, cv=stratified_cv(seed, n_splits), method="predict_proba"
    )[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_train, (proba >= t).astype(int)) for t in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])
