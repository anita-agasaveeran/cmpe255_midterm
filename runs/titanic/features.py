"""Stage 3 (titanic): leakage-safe feature engineering.

Import from later stages (repo root, PYTHONPATH=src):

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("titanic_features", "runs/titanic/features.py")
    F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    pipe = make_model_pipeline(est, features=F.make_features(), preprocessor=F.make_preprocessor())

Public API
----------
make_features(**flags)  -> sklearn Pipeline of feature steps (the selected "full" set by default)
make_preprocessor(scale=True) -> run-local ColumnTransformer (fixes EDA hypothesis 11)
FEATURE_SETS            -> {"base", "core", "full"}: zero-argument callables returning a feature step

Leakage rules followed here
---------------------------
* Every value learned from data (ticket counts, per-class fare medians, per-title age medians,
  imputation medians, which columns get a missing indicator, scaler statistics, category lists,
  rare-level grouping) is learned in ``fit`` and stored on ``self``. Inside a Pipeline this is
  refit on every CV training fold, so a validation fold or the hold-out never influences it.
* Nothing uses the target. ``y`` is ignored by every transformer in this file.
* No target encoding of ticket / surname / home.dest (EDA section 6: shared groups are 55-64%
  outcome-pure, so a target encoding would pass co-travellers' outcomes between rows).
* Raw high-cardinality strings (name, ticket, cabin, home.dest) are dropped after the
  derived features have been built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dsagents import TitanicFeatures

SEED = 42
RAW_STRING_COLUMNS = ("name", "ticket", "cabin", "home.dest")

# Fixed (not data-derived) mapping, so the title step stays stateless.
# Refinement over dsagents.TitanicFeatures (EDA hypothesis 1): female nobility titles go to Mrs
# instead of "Rare", so "Rare" is the male professional/military/noble group only.
TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Dona": "Mrs", "the Countess": "Mrs", "Lady": "Mrs",
}


def _ticket_key(s: pd.Series) -> pd.Series:
    return s.astype(object).map(lambda v: v.strip().upper() if isinstance(v, str) and v.strip() else np.nan)


def extract_title(name: pd.Series) -> pd.Series:
    raw = name.astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    return raw.map(TITLE_MAP).fillna("Rare").astype(object)


# --------------------------------------------------------------------------- stateful steps
class TicketGroupSize(BaseEstimator, TransformerMixin):
    """EDA hypothesis 8. ``ticket_group_size`` = 1 + number of *other* training-fold passengers
    holding the same ticket. Learned in ``fit`` from ticket strings only (no labels).

    ``fit_transform`` (training rows) returns the in-fold count, which already includes the row
    itself; ``transform`` (new rows) returns train_count + 1. Both therefore mean
    "1 + other known co-travellers". As with sklearn's TargetEncoder, ``fit(X).transform(X)`` on
    the same rows is not equal to ``fit_transform(X)``; Pipelines always use ``fit_transform``.
    """

    def fit(self, X, y=None):
        keys = _ticket_key(pd.DataFrame(X)["ticket"])
        self.counts_ = keys.value_counts(dropna=True).to_dict()
        return self

    def _apply(self, X, *, in_fold: bool):
        X = pd.DataFrame(X).copy()
        keys = _ticket_key(X["ticket"])
        others = keys.map(lambda k: self.counts_.get(k, 0) if isinstance(k, str) else 0).astype(float)
        X["ticket_group_size"] = others if in_fold else others + 1.0
        X.loc[keys.isna(), "ticket_group_size"] = 1.0
        return X

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y)._apply(X, in_fold=True)

    def transform(self, X):
        return self._apply(X, in_fold=False)


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Impute ``column`` with its median within ``by`` groups, learned in ``fit``.

    Unseen or missing groups fall back to the overall training median. Used for fare by pclass
    (hypothesis 11) and for age by title (hypothesis 7). If ``indicator`` is set, a 0/1 column
    recording the original missingness is added *before* imputing.
    """

    def __init__(self, column: str = "fare", by: str = "pclass", indicator: str | None = None):
        self.column = column
        self.by = by
        self.indicator = indicator

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        vals = pd.to_numeric(X[self.column], errors="coerce")
        self.global_median_ = float(vals.median())
        self.group_medians_ = vals.groupby(X[self.by].astype(object)).median().dropna().to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        vals = pd.to_numeric(X[self.column], errors="coerce").astype(float)
        miss = vals.isna()
        if self.indicator:
            X[self.indicator] = miss.astype(int)
        fill = X[self.by].astype(object).map(self.group_medians_).astype(float).fillna(self.global_median_)
        X[self.column] = vals.where(~miss, fill)
        return X


# --------------------------------------------------------------------------- stateless steps
class TitanicExtraFeatures(BaseEstimator, TransformerMixin):
    """Row-wise features with no learned values (cannot leak). Each flag maps to an EDA hypothesis.

    Always produced (as in dsagents.TitanicFeatures): title (refined map), family_size, is_alone, deck.
    """

    def __init__(
        self,
        sex_pclass: bool = True,         # H2
        log_fare: bool = True,           # H3  (replaces raw fare)
        fare_per_person: bool = False,   # H4  (tested by CV, not selected; needs ticket_group_size)
        family_bucket: bool = True,      # H5
        has_cabin: bool = False,         # H6  (tested, redundant with deck '__missing__')
        is_child: bool = False,          # H7  (tested, redundant with title Master; age <= 12)
        home_dest_missing: bool = False, # H10 (tested by CV, not selected)
        drop_sibsp_parch: bool = False,  # H12 (tested by CV, not selected)
    ):
        self.sex_pclass = sex_pclass
        self.log_fare = log_fare
        self.fare_per_person = fare_per_person
        self.family_bucket = family_bucket
        self.has_cabin = has_cabin
        self.is_child = is_child
        self.home_dest_missing = home_dest_missing
        self.drop_sibsp_parch = drop_sibsp_parch

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):  # stateless: nothing to learn
        return True

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["title"] = extract_title(X["name"])
        X["family_size"] = X["sibsp"].astype(float) + X["parch"].astype(float) + 1
        X["is_alone"] = (X["family_size"] == 1).astype(int)
        cabin = X["cabin"].astype(object)
        X["deck"] = cabin.map(lambda c: c[0] if isinstance(c, str) and c else np.nan).astype(object)
        if self.has_cabin:
            X["has_cabin"] = cabin.map(lambda c: isinstance(c, str) and bool(c)).astype(int)
        if self.sex_pclass:
            pc = pd.to_numeric(X["pclass"], errors="coerce").map(lambda v: "na" if pd.isna(v) else str(int(v)))
            X["sex_pclass"] = (X["sex"].astype(object).fillna("na").astype(str) + "_" + pc).astype(object)
        fare = pd.to_numeric(X["fare"], errors="coerce").astype(float)
        if self.fare_per_person and "ticket_group_size" in X:
            X["log_fare_pp"] = np.log1p(fare / X["ticket_group_size"].astype(float))
        if self.log_fare:
            X["log_fare"] = np.log1p(fare)
            X = X.drop(columns=["fare"])  # monotone transform: trees lose nothing, linear models gain
        if self.family_bucket:
            fs = X["family_size"]
            X["family_bucket"] = np.select([fs == 1, fs <= 4], ["alone", "small_2_4"], "large_5p").astype(object)
        if self.is_child and "age" in X:
            X["is_child"] = (pd.to_numeric(X["age"], errors="coerce") <= 12).astype(int)
        if self.home_dest_missing:
            X["home_dest_missing"] = X["home.dest"].isna().astype(int)
        if self.drop_sibsp_parch:
            X = X.drop(columns=["sibsp", "parch"])
        return X.drop(columns=[c for c in RAW_STRING_COLUMNS if c in X.columns])


class DropColumns(BaseEstimator, TransformerMixin):
    """Stateless column drop (used for ablations)."""

    def __init__(self, columns: tuple[str, ...] = ()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):  # stateless: nothing to learn
        return True

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.drop(columns=[c for c in self.columns if c in X.columns])


class _TitleForAge(BaseEstimator, TransformerMixin):
    """Stateless helper: adds a temporary ``_title`` column so ages can be imputed by title
    before ``name`` is dropped."""

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):  # stateless: nothing to learn
        return True

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["_title"] = extract_title(X["name"])
        return X


# --------------------------------------------------------------------------- factories
def make_features(
    *,
    ticket_group: bool = True,        # H8  stateful
    fare_by_class: bool = True,       # H11 stateful (fare imputed by pclass median)
    title_age: bool = True,           # H7  stateful (age imputed by title median + age_missing flag)
    sex_pclass: bool = True,          # H2
    log_fare: bool = True,            # H3
    fare_per_person: bool = False,    # H4  tested, not selected (hurts HistGB)
    family_bucket: bool = True,       # H5
    has_cabin: bool = False,          # H6  tested, not selected (= deck '__missing__')
    is_child: bool = False,           # H7  tested, not selected (= title Master)
    home_dest_missing: bool = False,  # H10
    drop_sibsp_parch: bool = False,   # H12
) -> Pipeline:
    """Feature step for the model Pipeline. Defaults are the selected "full" set (see features.md)."""
    steps = []
    if ticket_group or fare_per_person:
        steps.append(("ticket_group", TicketGroupSize()))
    if fare_by_class:
        steps.append(("fare_impute", GroupMedianImputer(column="fare", by="pclass")))
    if title_age:
        steps.append(("title_tmp", _TitleForAge()))
        steps.append(("age_impute", GroupMedianImputer(column="age", by="_title", indicator="age_missing")))
    steps.append(("row", TitanicExtraFeatures(
        sex_pclass=sex_pclass, log_fare=log_fare, fare_per_person=fare_per_person,
        family_bucket=family_bucket, has_cabin=has_cabin, is_child=is_child,
        home_dest_missing=home_dest_missing, drop_sibsp_parch=drop_sibsp_parch,
    )))
    drop = ["_title"]
    if not ticket_group:
        drop.append("ticket_group_size")
    steps.append(("drop", DropColumns(columns=tuple(drop))))
    return Pipeline(steps)


def make_base_features() -> TitanicFeatures:
    """The shared stateless step only (title, family_size, is_alone, deck)."""
    return TitanicFeatures()


def make_core_features() -> Pipeline:
    """Stateless additions only (refined title, sex x pclass, log1p fare, family bucket) plus the
    per-class fare imputer. Drops the two stateful steps whose CV evidence is mixed (ticket group
    size, title-median age)."""
    return make_features(ticket_group=False, title_age=False)


FEATURE_SETS = {
    "base": make_base_features,
    "core": make_core_features,
    "full": make_features,
}


# --------------------------------------------------------------------------- preprocessor
class MedianImputerSelectiveIndicator(BaseEstimator, TransformerMixin):
    """Median imputation; a missing indicator is added only for columns whose training-fold
    missing fraction is >= ``min_missing_frac`` (EDA hypothesis 11).

    With the shared ``SimpleImputer(add_indicator=True)`` the single missing training fare (1/1047)
    produces a ``missingindicator_fare`` column that standardises to |z| = 32.3. Here that column is
    not created; age (20% missing) still gets its indicator. Medians and the indicator set are learned
    in ``fit``.
    """

    def __init__(self, min_missing_frac: float = 0.01):
        self.min_missing_frac = min_missing_frac

    def fit(self, X, y=None):
        X = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").astype(float)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        med = X.median()
        self.medians_ = med.fillna(0.0).to_numpy()
        frac = X.isna().mean().to_numpy()
        self.indicator_idx_ = np.flatnonzero(frac >= self.min_missing_frac)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").astype(float).to_numpy()
        miss = np.isnan(X)
        out = np.where(miss, self.medians_[None, :], X)
        return np.hstack([out, miss[:, self.indicator_idx_].astype(float)])

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_ if input_features is None else input_features)
        return np.asarray(names + [f"missingindicator_{names[i]}" for i in self.indicator_idx_], dtype=object)


def make_preprocessor(*, scale: bool = True, max_categories: int = 20, min_frequency: int = 10,
                      min_missing_frac: float = 0.01) -> ColumnTransformer:
    """Run-local version of dsagents.build_preprocessor.

    Differences: (1) numeric missing indicators only for columns >= 1% missing in the training
    fold (no 32-SD fare indicator); (2) one-hot levels seen fewer than ``min_frequency`` times in
    the training fold are grouped into an "infrequent" level (rare decks G/T, H6). Both are
    learned in ``fit``. Column types are resolved at fit time, as in the shared builder.
    """
    numeric = Pipeline([
        ("impute", MedianImputerSelectiveIndicator(min_missing_frac=min_missing_frac)),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=max_categories,
                                 min_frequency=min_frequency, sparse_output=False)),
    ])
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        remainder="drop",
    )
