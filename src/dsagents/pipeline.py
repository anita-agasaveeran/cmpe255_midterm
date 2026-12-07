"""Pipeline builders: every learned preprocessing step lives inside the Pipeline,
so cross-validation and the final fit only ever learn from training folds."""
from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(*, scale: bool = True, max_categories: int = 20) -> ColumnTransformer:
    """Impute + scale numerics, impute + one-hot categoricals.

    Column types are resolved at fit time, so this works after a feature step
    that adds or drops columns.
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler() if scale else "passthrough"),
        ]
    )
    categorical = Pipeline(
        [
            # A constant "missing" level keeps missingness visible (e.g. Titanic cabin).
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=max_categories,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        remainder="drop",
    )


def make_model_pipeline(
    estimator: BaseEstimator,
    *,
    features: BaseEstimator | None = None,
    preprocessor: BaseEstimator | None = None,
) -> Pipeline:
    steps = []
    if features is not None:
        steps.append(("features", features))
    steps.append(("preprocess", preprocessor if preprocessor is not None else build_preprocessor()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def baseline_models(*, features: BaseEstimator | None = None, seed: int = 42) -> dict[str, Pipeline]:
    """The two reference points every candidate model must beat."""
    return {
        "baseline_dummy_prior": make_model_pipeline(
            DummyClassifier(strategy="prior"), features=features
        ),
        "baseline_logreg": make_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=seed), features=features
        ),
    }
