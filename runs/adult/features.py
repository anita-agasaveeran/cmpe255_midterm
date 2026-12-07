"""Stage 3 (adult): leakage-safe feature engineering.

Import from later stages (repo root):

    PYTHONPATH=src:runs/adult .venv/bin/python <script>

    import features as F
    pipe = make_model_pipeline(est, features=F.make_features(), preprocessor=F.make_preprocessor())

``features`` is a regular importable module, so the classes below pickle and unpickle in
joblib/loky worker processes. (Loading the file with ``importlib.util.spec_from_file_location``
breaks unpickling in workers.)

Public API
----------
make_features(**flags)        -> sklearn Pipeline of feature steps. The defaults are the selected "full" set.
make_preprocessor(scale=True) -> run-local ColumnTransformer. Use scale=False for tree models.
FEATURE_SETS                  -> {"base", "full", "full_unsupervised", "full_bands_only", "no_capital",
                                 "no_sex_race"}: zero-argument
                                 callables that return a fresh feature step.

Leakage rules followed here
---------------------------
* Every value learned from data is learned in ``fit`` and stored on ``self`` (attributes ending in
  ``_``). That covers capital band edges, spline knots, k-means centroids, imputation medians,
  scaler statistics, one-hot category lists and the rare-level grouping. Inside a Pipeline these
  are refit on every CV training fold, so neither a validation fold nor the hold-out influences them.
* No band edge, knot or level grouping is hard-coded from the EDA's whole-training-split analysis.
  The capital bands come from a depth-limited tree fit on the training fold only. The fixed maps
  below are purely semantic (they never depend on observed target rates). The one EDA-informed map
  (native-country US/Mexico/Other) is an opt-in ablation, not part of "full".
* ``y`` is used only by ``CapitalBinner(method="tree")``, and only inside ``fit`` on the training fold.
  This is supervised discretisation: part of the model, refit per fold and scored on the held-out fold.
  No target encoding of any kind is applied to the validation/hold-out rows.
* ``fnlwgt`` (a census sampling weight) and the ``education`` string (1:1 with education-num) are
  dropped by default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42

NUMERIC_RAW = ("age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week")
CAPITAL = ("capital-gain", "capital-loss")
SENSITIVE = ("sex", "race")

# Fixed, purely semantic level merges (H8). None of them comes from observed target rates.
SEMANTIC_MERGES = {
    "marital-status": {"Married-AF-spouse": "Married-civ-spouse"},  # both: married, spouse present
    "workclass": {"Never-worked": "Unpaid", "Without-pay": "Unpaid"},
}
MARRIED_LEVELS = ("Married-civ-spouse", "Married-AF-spouse")
# EDA-informed (target-rate-driven) grouping. Opt-in ablation only (H8), so not in "full".
COUNTRY_KEEP = ("United-States", "Mexico")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


class _Stateless(BaseEstimator, TransformerMixin):
    """Base class for row-wise transforms with nothing to learn."""

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):  # stateless: nothing to learn
        return True


# --------------------------------------------------------------------------- stateless steps
class AdultRowFeatures(_Stateless):
    """Row-wise features with no learned values, so they cannot leak. Each flag maps to an EDA hypothesis.

    Parameters
    ----------
    drop_fnlwgt, drop_education : H2 / H1. Drop the sampling weight and the education string.
    capital : "raw" | "log1p" | "none"
        Stateless handling of capital-gain / capital-loss (H3, H12). "none" removes both columns
        (the conservative ablation). Learned bands are added later by ``CapitalBinner``.
    edu_floor : int or None. H1 option: clip education-num from below (ranks <= 8 are flat in the EDA).
    married : bool. H5: ``is_married`` (married, spouse present) and ``married_x_edu``.
    not_in_lf : bool. H4: workclass missing, Never-worked or Without-pay.
    hours_gt40 : bool. H7: ``hours_gt40`` flag.
    semantic_merges : bool. H8: fixed semantic merges of tiny levels (see SEMANTIC_MERGES).
    country_group : bool. H8 ablation: native-country -> United-States / Mexico / Other (missing kept).
    cap_flags : bool. H9 ablation: top-code flags (capital-gain = 99,999, hours = 99, age = 90).
    drop_sex_race : bool. H10 ablation only.
    """

    def __init__(
        self,
        drop_fnlwgt: bool = True,
        drop_education: bool = True,
        capital: str = "raw",
        edu_floor: int | None = None,
        married: bool = False,
        not_in_lf: bool = False,
        hours_gt40: bool = False,
        semantic_merges: bool = False,
        country_group: bool = False,
        cap_flags: bool = False,
        drop_sex_race: bool = False,
    ):
        self.drop_fnlwgt = drop_fnlwgt
        self.drop_education = drop_education
        self.capital = capital
        self.edu_floor = edu_floor
        self.married = married
        self.not_in_lf = not_in_lf
        self.hours_gt40 = hours_gt40
        self.semantic_merges = semantic_merges
        self.country_group = country_group
        self.cap_flags = cap_flags
        self.drop_sex_race = drop_sex_race

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in NUMERIC_RAW:
            if c in X:
                X[c] = _num(X[c])
        cat = [c for c in X.columns if c not in NUMERIC_RAW]
        for c in cat:
            X[c] = X[c].astype(object)

        if self.cap_flags:
            X["capgain_topcode"] = (X["capital-gain"] >= 99999).astype(float)
            X["hours_topcode"] = (X["hours-per-week"] >= 99).astype(float)
            X["age_topcode"] = (X["age"] >= 90).astype(float)
        if self.not_in_lf:
            wc = X["workclass"]
            X["not_in_lf"] = (wc.isna() | wc.isin(["Never-worked", "Without-pay"])).astype(float)
        if self.married:
            is_m = X["marital-status"].isin(MARRIED_LEVELS).astype(float)
            X["is_married"] = is_m
            X["married_x_edu"] = is_m * X["education-num"]
        if self.hours_gt40:
            X["hours_gt40"] = (X["hours-per-week"] > 40).astype(float)
        if self.edu_floor is not None:
            X["education-num"] = X["education-num"].clip(lower=float(self.edu_floor))
        if self.semantic_merges:
            for col, mapping in SEMANTIC_MERGES.items():
                if col in X:
                    X[col] = X[col].map(lambda v, m=mapping: m.get(v, v) if isinstance(v, str) else v).astype(object)
        if self.country_group and "native-country" in X:
            X["native-country"] = X["native-country"].map(
                lambda v: v if (not isinstance(v, str) or v in COUNTRY_KEEP) else "Other"
            ).astype(object)

        if self.capital == "log1p":
            for c in CAPITAL:
                X[c] = np.log1p(X[c].clip(lower=0))
        elif self.capital == "none":
            X = X.drop(columns=[c for c in CAPITAL if c in X])
        elif self.capital != "raw":
            raise ValueError(f"capital must be raw|log1p|none, got {self.capital!r}")

        drop = []
        if self.drop_fnlwgt:
            drop.append("fnlwgt")
        if self.drop_education:
            drop.append("education")
        if self.drop_sex_race:
            drop.extend(SENSITIVE)
        return X.drop(columns=[c for c in drop if c in X.columns])


class DropColumns(_Stateless):
    """Stateless column drop. Used for "base" and for ablations."""

    def __init__(self, columns: tuple[str, ...] = ()):
        self.columns = columns

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.drop(columns=[c for c in self.columns if c in X.columns])


# --------------------------------------------------------------------------- stateful steps
class CapitalBinner(BaseEstimator, TransformerMixin):
    """H3 / H12: capital-gain and capital-loss bands with edges learned in ``fit`` on the training fold.

    In both methods 0 is always its own band. That edge comes from the point mass at zero (92% / 95% of
    rows), not from the target. The non-zero values are then cut as follows:

    method="tree"     : a DecisionTreeClassifier with at most ``max_bins - 1`` leaves, fit on the
                        training fold's non-zero rows (supervised discretisation). Its split
                        thresholds become the edges. It uses y, but only from the training fold.
    method="quantile" : cut at quantiles of the training fold's non-zero values (unsupervised).

    Adds ``<col>_band`` as a categorical (string) column. If ``keep_raw`` is False the raw numeric
    column is dropped, so linear models never see the |z| = 13 values. Learned state: ``edges_``.
    """

    def __init__(self, columns: tuple[str, ...] = CAPITAL, method: str = "tree",
                 max_bins: int = 16, min_samples_leaf: int = 25, keep_raw: bool = True):
        self.columns = columns
        self.method = method
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.keep_raw = keep_raw

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.edges_ = {}
        for c in self.columns:
            if c not in X:
                continue
            v = _num(X[c]).fillna(0.0).to_numpy()
            nz_mask = v > 0
            nz = v[nz_mask]
            cuts = np.array([], dtype=float)
            if self.method == "tree":
                if y is None:
                    raise ValueError("CapitalBinner(method='tree') needs y in fit")
                if len(nz) >= 2 * self.min_samples_leaf and self.max_bins > 2:
                    tree = DecisionTreeClassifier(max_leaf_nodes=self.max_bins - 1,
                                                  min_samples_leaf=self.min_samples_leaf,
                                                  random_state=SEED)
                    tree.fit(nz.reshape(-1, 1), np.asarray(y)[nz_mask])
                    cuts = tree.tree_.threshold[tree.tree_.feature >= 0]
            elif self.method == "quantile":
                if len(nz) > 0 and self.max_bins > 2:
                    cuts = np.quantile(nz, np.linspace(0, 1, self.max_bins)[1:-1])
            else:
                raise ValueError(f"method must be tree|quantile, got {self.method!r}")
            self.edges_[c] = np.unique(np.concatenate([[0.0], np.asarray(cuts, dtype=float)]))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, edges in self.edges_.items():
            if c not in X:
                continue
            v = _num(X[c]).fillna(0.0).to_numpy()
            # right=True puts a value equal to an edge in the lower band, which matches the tree's "<= thr" rule
            band = np.digitize(v, edges, right=True)
            X[f"{c}_band"] = pd.Series([f"b{b:02d}" for b in band], index=X.index, dtype=object)
            if not self.keep_raw:
                X = X.drop(columns=[c])
        return X


class SplineExpand(BaseEstimator, TransformerMixin):
    """H6 / H7: cubic B-spline basis for age and hours-per-week. Knots are learned in ``fit``.

    The knots are the unique training-fold quantiles. hours-per-week has 47% of its mass at 40, so
    duplicate quantiles are removed rather than raising. If fewer than 3 unique knots remain, the
    knots fall back to evenly spaced points between the training-fold min and max. The raw column
    is kept, so tree models still see it. Learned state: ``splines_`` (a fitted SplineTransformer per
    column).
    """

    def __init__(self, columns: tuple[str, ...] = ("age", "hours-per-week"), n_knots: int = 6,
                 degree: int = 3):
        self.columns = columns
        self.n_knots = n_knots
        self.degree = degree

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.splines_ = {}
        for c in self.columns:
            if c not in X:
                continue
            v = _num(X[c]).dropna().to_numpy()
            knots = np.unique(np.quantile(v, np.linspace(0, 1, self.n_knots)))
            if len(knots) < 3:
                knots = np.linspace(v.min(), v.max(), self.n_knots)
            st = SplineTransformer(knots=knots.reshape(-1, 1), degree=self.degree,
                                   extrapolation="constant", include_bias=False)
            st.fit(v.reshape(-1, 1))
            self.splines_[c] = st
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, st in self.splines_.items():
            v = _num(X[c])
            v = v.fillna(float(np.nanmedian(st.bsplines_[0].t)))  # no missing in adult; defensive
            B = st.transform(v.to_numpy().reshape(-1, 1))
            for j in range(B.shape[1]):
                X[f"{c}_sp{j}"] = B[:, j]
        return X


class ClusterDistances(BaseEstimator, TransformerMixin):
    """H11: distances to k-means centroids. The encoder, scaler and centroids are all learned in ``fit``.

    The rows are encoded with an internal one-hot/scale preprocessor fit on the training fold.
    Adds ``clu_dist{k}`` columns. Learned state: ``prep_`` and ``km_``.
    """

    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.prep_ = make_preprocessor(scale=True).fit(X)
        self.km_ = KMeans(n_clusters=self.n_clusters, n_init=3, random_state=SEED).fit(self.prep_.transform(X))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        D = self.km_.transform(self.prep_.transform(X))
        for k in range(D.shape[1]):
            X[f"clu_dist{k}"] = D[:, k]
        return X


# --------------------------------------------------------------------------- factories
def make_features(
    *,
    drop_fnlwgt: bool = True,          # H2  selected
    drop_education: bool = True,       # H1  selected
    capital: str = "raw",              # H3/H12 stateless part: raw | log1p | none
    capital_bands: str | None = "tree",  # H3/H12 stateful part: tree | quantile | None (selected: tree)
    capital_keep_raw: bool = True,     # H12 selected: raw columns stay next to the bands (trees need them)
    capital_max_bins: int = 16,        # 0 band + up to 15 non-zero bands, learned per fold
    capital_min_leaf: int = 25,        # each non-zero band holds >= 25 training-fold rows
    edu_floor: int | None = None,      # H1 option   (tested, not selected)
    married: bool = False,             # H5          (tested, not selected: +0.0001)
    not_in_lf: bool = False,           # H4          (tested, not selected: redundant with __missing__)
    hours_gt40: bool = False,          # H7 flag     (tested, not selected: redundant with the hours spline)
    splines: tuple[str, ...] = ("age", "hours-per-week"),  # H6/H7 selected (stateful knots)
    spline_knots: int = 6,
    semantic_merges: bool = False,     # H8 fixed map (tested, not selected: min_frequency already groups)
    country_group: bool = False,       # H8 ablation (EDA target-informed map; tested, not selected)
    cap_flags: bool = False,           # H9          (tested, not selected)
    drop_sex_race: bool = False,       # H10 ablation only
    clusters: int | None = None,       # H11         (tested, not selected)
) -> Pipeline:
    """Feature step for the model Pipeline. The defaults are the selected "full" set (see features.md).

    Selection rule (features.md): a hypothesis enters "full" only if, in the paired 5x3 CV
    (03b_feature_ablation.py), it raises logreg ROC-AUC or PR-AUC by >= 0.0005 on >= 12/15 folds and
    does not lower HGB by >= 0.0005 on >= 12/15 folds.
    """
    steps = [("row", AdultRowFeatures(
        drop_fnlwgt=drop_fnlwgt, drop_education=drop_education, capital=capital,
        edu_floor=edu_floor, married=married, not_in_lf=not_in_lf, hours_gt40=hours_gt40,
        semantic_merges=semantic_merges, country_group=country_group, cap_flags=cap_flags,
        drop_sex_race=drop_sex_race,
    ))]
    if capital_bands is not None and capital != "none":
        steps.append(("capital_bands", CapitalBinner(method=capital_bands, keep_raw=capital_keep_raw,
                                                     max_bins=capital_max_bins,
                                                     min_samples_leaf=capital_min_leaf)))
    if splines:
        steps.append(("splines", SplineExpand(columns=tuple(splines), n_knots=spline_knots)))
    if clusters:
        steps.append(("clusters", ClusterDistances(n_clusters=clusters)))
    return Pipeline(steps)


def make_base_features() -> DropColumns:
    """Minimal set: drop fnlwgt and the education string, nothing else."""
    return DropColumns(columns=("fnlwgt", "education"))


def make_full_unsupervised_features() -> Pipeline:
    """"full", but the capital bands use unsupervised quantile edges, so no feature step reads y.
    The cost is known (see features.md); offered for reviewers who want y used only by the estimator."""
    return make_features(capital_bands="quantile")


def make_full_bands_only_features() -> Pipeline:
    """"full" with the raw capital columns dropped after banding (H12). For scale-sensitive models
    (SVM, kNN), where raw capital-gain reaches |z| = 13. CV: same as "full" for logreg; worse for HGB."""
    return make_features(capital_keep_raw=False)


def make_no_capital_features() -> Pipeline:
    """Conservative ablation: "full" without capital-gain / capital-loss (and so without their bands)."""
    return make_features(capital="none")


def make_no_sex_race_features() -> Pipeline:
    """Ablation only (H10): "full" without sex and race. Not a fairness fix, since sex is recoverable (EDA s.7)."""
    return make_features(drop_sex_race=True)


FEATURE_SETS = {
    "base": make_base_features,
    "full": make_features,
    "full_unsupervised": make_full_unsupervised_features,
    "full_bands_only": make_full_bands_only_features,
    "no_capital": make_no_capital_features,
    "no_sex_race": make_no_sex_race_features,
}


# --------------------------------------------------------------------------- preprocessor
def make_preprocessor(*, scale: bool = True, min_frequency: int | float | None = 10,
                      max_categories: int | None = None) -> ColumnTransformer:
    """Run-local version of dsagents.build_preprocessor. Use scale=False for tree models.

    numeric     : median imputation (with an indicator for any column missing in the training fold),
                  then StandardScaler if ``scale``.
    categorical : a constant "__missing__" level (keeps workclass/occupation missingness visible, H4),
                  then one-hot. Levels seen fewer than ``min_frequency`` times in the training fold are
                  grouped into one "infrequent" column (H8). Unseen levels at predict time go to that
                  column too. min_frequency=10 groups the singletons (e.g. Holand-Netherlands, n=1);
                  in CV, 5/10/30/50/None were all within 0.0001 ROC-AUC of each other.
    Every statistic and category list is learned in ``fit``. Column types are resolved at fit time,
    so this works after any feature step.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                 max_categories=max_categories, sparse_output=False)),
    ])
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        remainder="drop",
    )
