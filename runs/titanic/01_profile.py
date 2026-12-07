"""Stage 1a: descriptive profiling of the titanic dataset (no target-vs-feature analysis)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from dsagents import load_dataset

DATASET = "titanic"
RUN_DIR = Path(__file__).resolve().parent

# Name fragments that suggest a column is recorded after the outcome.
POST_OUTCOME_PATTERNS = [
    r"boat", r"body", r"lifeboat", r"rescue", r"surviv", r"died", r"death", r"fate",
    r"final", r"status", r"outcome", r"payout", r"recover",
]


def profile_columns(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(X)
    for col in X.columns:
        s = X[col]
        vc = s.value_counts(dropna=True)
        top_val = vc.index[0] if len(vc) else None
        top_share = float(vc.iloc[0] / s.notna().sum()) if len(vc) else float("nan")
        num = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "pct_missing": round(100 * s.isna().mean(), 2),
            "n_unique": int(s.nunique(dropna=True)),
            "unique_ratio": round(s.nunique(dropna=True) / n, 4),
            "top_value": top_val,
            "top_share": round(top_share, 4),
            "min": float(s.min()) if num else None,
            "max": float(s.max()) if num else None,
            "mean": round(float(s.mean()), 4) if num else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    X, y, meta = load_dataset(DATASET)
    (RUN_DIR / "data_meta.json").write_text(json.dumps(meta, indent=1))

    prof = profile_columns(X)
    prof.to_csv(RUN_DIR / "profile.csv", index=False)

    n = len(X)
    pos_rate = float(y.mean())
    minority = min(pos_rate, 1 - pos_rate)
    imbalanced = minority < 0.35
    target_ok = y.notna().all() and y.nunique() == 2

    high_missing = prof.loc[prof.pct_missing > 50, ["column", "pct_missing"]].values.tolist()
    near_constant = prof.loc[prof.top_share > 0.99, "column"].tolist()
    id_like = prof.loc[prof.unique_ratio >= 0.95, "column"].tolist()
    high_card = prof.loc[(prof.unique_ratio >= 0.5) & (prof.unique_ratio < 0.95), "column"].tolist()

    target = meta["target"].lower()
    name_hits = [c for c in X.columns
                 if target in c.lower() or any(re.search(p, c.lower()) for p in POST_OUTCOME_PATTERNS)]
    leaky_present = [c for c in meta["leaky_columns_dropped"] if c in X.columns]

    summary = {
        "n_rows": n, "n_cols": X.shape[1], "positive_rate": pos_rate, "imbalanced": imbalanced,
        "target_ok": bool(target_ok), "high_missing": high_missing, "near_constant": near_constant,
        "id_like": id_like, "high_cardinality": high_card,
        "leak_name_hits": name_hits, "known_leaky_still_present": leaky_present,
        "columns": list(X.columns),
    }
    (RUN_DIR / "profile_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(prof.to_string(index=False))


if __name__ == "__main__":
    main()
