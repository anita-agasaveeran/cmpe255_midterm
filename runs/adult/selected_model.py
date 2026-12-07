"""Stage 4 (adult): rebuild the selected, UNFITTED pipeline from selection.json.

Usage (repo root):

    PYTHONPATH=src:runs/adult .venv/bin/python -c "import selected_model as S; print(S.build_selected_pipeline())"

    import selected_model as S
    pipe = S.build_selected_pipeline()          # unfitted sklearn Pipeline (fit it on the training split)
    threshold = S.load_selection()["threshold"]

`build_pipeline(family, feature_set, hyperparameters)` is the single factory that 04_model.py uses for
every candidate, so the selected pipeline is built by the same code that produced its CV score.
`n_jobs` only parallelises random-forest tree building; it does not change predictions, so it is not
part of the recorded hyperparameters.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from dsagents import build_preprocessor, make_model_pipeline

RUN_DIR = Path(__file__).resolve().parent
SELECTION_PATH = RUN_DIR / "selection.json"

# family -> (estimator class, preprocessor kind)
#   "run_scaled" / "run_unscaled" = features.make_preprocessor(scale=True / False)
#   "shared"                      = dsagents.build_preprocessor() (only the dsagents baselines use it)
FAMILIES = {
    "dummy": (DummyClassifier, "shared"),
    "logreg_sharedprep": (LogisticRegression, "shared"),
    "logreg": (LogisticRegression, "run_scaled"),
    "random_forest": (RandomForestClassifier, "run_unscaled"),
    "hist_gb": (HistGradientBoostingClassifier, "run_unscaled"),
}
# Simplicity order used by the selection rule (lower = simpler). Fixed before any result was seen.
COMPLEXITY = {"dummy": 0, "logreg_sharedprep": 1, "logreg": 1, "random_forest": 4, "hist_gb": 5}


def load_features_module():
    """Import runs/adult/features.py by name as ``features`` so joblib workers can unpickle its classes."""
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
    if kind == "shared":
        return build_preprocessor()
    F = load_features_module()
    return F.make_preprocessor(scale=(kind == "run_scaled"))


def build_pipeline(family: str, feature_set: str, hyperparameters: dict, *, n_jobs: int | None = None):
    """Unfitted features -> preprocessor -> estimator pipeline."""
    F = load_features_module()
    cls, prep_kind = FAMILIES[family]
    hp = dict(hyperparameters)
    if family == "random_forest" and n_jobs is not None:
        hp["n_jobs"] = n_jobs
    return make_model_pipeline(
        cls(**hp),
        features=F.FEATURE_SETS[feature_set](),
        preprocessor=make_preprocessor_for(prep_kind),
    )


def load_selection(path: str | Path = SELECTION_PATH) -> dict:
    return json.loads(Path(path).read_text())


def build_selected_pipeline(path: str | Path = SELECTION_PATH, *, n_jobs: int | None = None):
    """Return the UNFITTED pipeline chosen in stage 4."""
    sel = load_selection(path)
    return build_pipeline(sel["family"], sel["feature_set"], sel["hyperparameters"], n_jobs=n_jobs)
