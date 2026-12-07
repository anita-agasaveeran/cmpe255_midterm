"""Feature transformers. Rule: anything that learns from data (target means, frequency
tables, bin edges, rare-category lists) must learn in ``fit`` so it only sees the
training fold. Stateless transforms (below) cannot leak."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Fixed (not data-derived) title grouping, so this transform stays stateless.
_TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
}


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Title from name, family size, travelling alone, deck from cabin.

    Drops raw free-text / ID columns afterwards.
    """

    drop_after = ("name", "ticket", "cabin", "home.dest")

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if "name" in X:
            title = X["name"].astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
            X["title"] = title.map(_TITLE_MAP).fillna("Rare")
        if {"sibsp", "parch"} <= set(X.columns):
            X["family_size"] = X["sibsp"].astype(float) + X["parch"].astype(float) + 1
            X["is_alone"] = (X["family_size"] == 1).astype(int)
        if "cabin" in X:
            X["deck"] = X["cabin"].map(lambda c: c[0] if isinstance(c, str) and c else np.nan)
        return X.drop(columns=[c for c in self.drop_after if c in X.columns])
