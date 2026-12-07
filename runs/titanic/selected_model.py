"""Stage 4 (titanic): rebuild the selected, UNFITTED pipeline from selection.json.

Usage (repo root, PYTHONPATH=src):

    import importlib.util
    spec = importlib.util.spec_from_file_location("titanic_selected", "runs/titanic/selected_model.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    pipe = S.build_selected_pipeline()      # unfitted sklearn Pipeline
    threshold = S.load_selection()["threshold"]

`build_pipeline(family, feature_set, hyperparameters)` is the single factory used by 04_model.py for
every candidate, so the selected pipeline is built by the same code that produced its CV score.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import json
import sys
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from dsagents import build_preprocessor, make_model_pipeline

RUN_DIR = Path(__file__).resolve().parent
SELECTION_PATH = RUN_DIR / "selection.json"

# family -> (estimator class, preprocessor kind). "run_scaled"/"run_unscaled" = features.make_preprocessor
# (scale=True/False); "shared" = dsagents.build_preprocessor() (used only by the baselines).
FAMILIES = {
    "logreg": (LogisticRegression, "run_scaled"),
    "logreg_sharedprep": (LogisticRegression, "shared"),
    "knn": (KNeighborsClassifier, "run_scaled"),
    "svc_rbf": (SVC, "run_scaled"),
    "random_forest": (RandomForestClassifier, "run_unscaled"),
    "hist_gb": (HistGradientBoostingClassifier, "run_unscaled"),
}
# Simplicity order used by the selection rule (lower = simpler / easier to explain).
COMPLEXITY = {"logreg_sharedprep": 1, "logreg": 1, "knn": 2, "svc_rbf": 3, "random_forest": 4, "hist_gb": 5}


def load_features_module():
    """Import runs/titanic/features.py as the top-level module ``features``.

    It is imported by name (run dir put on sys.path and PYTHONPATH) rather than loaded from a file
    spec, so joblib/loky worker processes can unpickle its transformer classes.
    """
    run_dir = str(RUN_DIR)
    if run_dir not in sys.path:
        sys.path.insert(0, run_dir)
    pp = os.environ.get("PYTHONPATH", "")
    if run_dir not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join([p for p in (pp, run_dir) if p])
    mod = importlib.import_module("features")
    if Path(mod.__file__).resolve() != (RUN_DIR / "features.py").resolve():
        raise ImportError(f"'features' resolved to {mod.__file__}, not {RUN_DIR / 'features.py'}")
    return mod


def make_preprocessor_for(kind: str):
    F = load_features_module()
    if kind == "shared":
        return build_preprocessor()
    return F.make_preprocessor(scale=(kind == "run_scaled"))


def build_pipeline(family: str, feature_set: str, hyperparameters: dict):
    """Unfitted features -> preprocessor -> estimator pipeline."""
    F = load_features_module()
    cls, prep_kind = FAMILIES[family]
    return make_model_pipeline(
        cls(**hyperparameters),
        features=F.FEATURE_SETS[feature_set](),
        preprocessor=make_preprocessor_for(prep_kind),
    )


def load_selection(path: str | Path = SELECTION_PATH) -> dict:
    return json.loads(Path(path).read_text())


def build_selected_pipeline(path: str | Path = SELECTION_PATH):
    """Return the UNFITTED pipeline chosen in stage 4 (fit it on the full training split)."""
    sel = load_selection(path)
    return build_pipeline(sel["family"], sel["feature_set"], sel["hyperparameters"])
