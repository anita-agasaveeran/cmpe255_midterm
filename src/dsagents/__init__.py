"""Guardrail toolkit shared by the data science skills and agents.

Stages call these helpers instead of hand-rolling splits, metrics or test-set
evaluation, so the anti-reward-hacking rules are enforced in code, not just prompts.
"""
from .audit import run_audit, verdict_from
from .cv import cross_validate_models, select_threshold_oof, stratified_cv
from .data import SPECS, load_dataset
from .features import TitanicFeatures
from .holdout import HoldoutAlreadyUsedError, evaluate_on_holdout
from .metrics import classification_metrics
from .pipeline import baseline_models, build_preprocessor, make_model_pipeline
from .split import (
    SplitIntegrityError,
    load_test_features,
    load_train,
    make_holdout_split,
)

__all__ = [
    "SPECS", "load_dataset",
    "make_holdout_split", "load_train", "load_test_features", "SplitIntegrityError",
    "build_preprocessor", "make_model_pipeline", "baseline_models", "TitanicFeatures",
    "cross_validate_models", "select_threshold_oof", "stratified_cv",
    "classification_metrics",
    "evaluate_on_holdout", "HoldoutAlreadyUsedError",
    "run_audit", "verdict_from",
]
