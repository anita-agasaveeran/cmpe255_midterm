"""Stratified hold-out split that is written once, fingerprinted and verified on every load.

Agents only ever get the training rows (and, for adversarial validation, the test
*features*). Test labels are read exclusively by ``dsagents.holdout``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_FILE = "split.json"


class SplitIntegrityError(RuntimeError):
    """The data or the stored split no longer matches what was frozen."""


def _hash_indices(idx) -> str:
    return hashlib.sha256(",".join(map(str, sorted(int(i) for i in idx))).encode()).hexdigest()


def data_fingerprint(X: pd.DataFrame, y: pd.Series) -> str:
    frame = X.assign(__target=np.asarray(y))
    hashed = pd.util.hash_pandas_object(frame, index=True).values
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def make_holdout_split(
    X: pd.DataFrame, y: pd.Series, run_dir: str | Path, *, test_size: float = 0.2, seed: int = 42
) -> dict:
    """Create (or re-confirm) the frozen stratified split for this run directory."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=seed
    )
    y_arr = np.asarray(y)
    record = {
        "seed": seed,
        "test_size": test_size,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "positive_rate_all": float(y_arr.mean()),
        "positive_rate_train": float(y_arr[train_idx].mean()),
        "positive_rate_test": float(y_arr[test_idx].mean()),
        "data_fingerprint": data_fingerprint(X, y),
        "test_hash": _hash_indices(test_idx),
        "train_idx": sorted(int(i) for i in train_idx),
        "test_idx": sorted(int(i) for i in test_idx),
    }
    path = run_dir / SPLIT_FILE
    if path.exists():
        existing = json.loads(path.read_text())
        if (
            existing["test_hash"] != record["test_hash"]
            or existing["data_fingerprint"] != record["data_fingerprint"]
        ):
            raise SplitIntegrityError(
                f"{path} already holds a different split. A split is frozen once made; "
                "re-splitting to get a better test score is not allowed."
            )
        return existing
    path.write_text(json.dumps(record, indent=1))
    return record


def load_split_record(X: pd.DataFrame, y: pd.Series, run_dir: str | Path) -> dict:
    path = Path(run_dir) / SPLIT_FILE
    if not path.exists():
        raise SplitIntegrityError(f"No frozen split at {path}; run make_holdout_split first.")
    rec = json.loads(path.read_text())
    if rec["data_fingerprint"] != data_fingerprint(X, y):
        raise SplitIntegrityError("Data changed since the split was frozen.")
    if _hash_indices(rec["test_idx"]) != rec["test_hash"]:
        raise SplitIntegrityError("Stored test indices were edited.")
    train, test = set(rec["train_idx"]), set(rec["test_idx"])
    if train & test or len(train | test) != len(y):
        raise SplitIntegrityError("Train/test indices overlap or do not cover the data.")
    return rec


def load_train(X: pd.DataFrame, y: pd.Series, run_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    rec = load_split_record(X, y, run_dir)
    return X.iloc[rec["train_idx"]], y.iloc[rec["train_idx"]]


def load_test_features(X: pd.DataFrame, y: pd.Series, run_dir: str | Path) -> pd.DataFrame:
    """Test *features only* (no labels) — for adversarial validation, never for fitting."""
    rec = load_split_record(X, y, run_dir)
    return X.iloc[rec["test_idx"]]
