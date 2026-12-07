"""Dataset loading with pinned versions and documented leakage hazards."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_HOME = REPO_ROOT / "data"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    openml_name: str
    openml_version: int
    target: str
    positive_label: str
    # Columns recorded *after* the outcome happened. Using them is target leakage.
    leaky_columns: tuple[str, ...] = ()
    notes: str = ""


SPECS: dict[str, DatasetSpec] = {
    "titanic": DatasetSpec(
        name="titanic",
        openml_name="titanic",
        openml_version=1,
        target="survived",
        positive_label="1",
        leaky_columns=("boat", "body"),
        notes=(
            "OpenML Titanic (1309 rows). 'boat' = lifeboat id and 'body' = body "
            "identification number; both are only known after the outcome."
        ),
    ),
    "adult": DatasetSpec(
        name="adult",
        openml_name="adult",
        openml_version=2,
        target="class",
        positive_label=">50K",
        notes=(
            "UCI Adult / Census Income (48,842 rows). '?' means missing. "
            "Positive class (>50K) is ~24%, so accuracy alone is misleading."
        ),
    ),
}


def _normalise_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype) or X[col].dtype == object:
            s = X[col].astype(object)
            s = s.where(s.notna(), np.nan)
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            X[col] = s.replace("?", np.nan)
    return X


def load_dataset(
    name: str, *, drop_leaky: bool = True, dedupe: bool = True
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return (X, y, meta). y is 0/1 with 1 = positive_label.

    Exact duplicate rows (features + label) are removed *before* splitting so the
    same record cannot land in both train and test.
    """
    spec = SPECS[name]
    bunch = fetch_openml(
        spec.openml_name,
        version=spec.openml_version,
        as_frame=True,
        data_home=str(DATA_HOME),
        parser="liac-arff",  # the pandas ARFF parser breaks on Titanic with pandas>=3
    )
    X = _normalise_categoricals(bunch.data)
    y = (bunch.target.astype(str).str.strip() == spec.positive_label).astype(int)
    y.name = spec.target

    n_raw = len(X)
    n_dupes = 0
    if dedupe:
        dup = X.assign(__target=y.values).duplicated()
        n_dupes = int(dup.sum())
        X, y = X.loc[~dup], y.loc[~dup]

    dropped = []
    if drop_leaky:
        dropped = [c for c in spec.leaky_columns if c in X.columns]
        X = X.drop(columns=dropped)

    meta = {
        "dataset": spec.name,
        "openml_name": spec.openml_name,
        "openml_version": spec.openml_version,
        "target": spec.target,
        "positive_label": spec.positive_label,
        "n_rows_raw": n_raw,
        "n_exact_duplicates_removed": n_dupes,
        "n_rows": len(X),
        "leaky_columns_dropped": dropped,
        "positive_rate": float(y.mean()),
        "notes": spec.notes,
    }
    return X.reset_index(drop=True), y.reset_index(drop=True), meta
