"""Stage 1a: descriptive profiling of the adult dataset (no target-vs-feature analysis).

Adult-specific checks: '?' -> missing, exact duplicates removed by load_dataset,
feature-identical rows with conflicting labels (label noise, a data-quality count only),
fnlwgt as a sampling weight, education vs education-num redundancy, zero-inflation of
capital-gain/loss, top-coding, rare native-country levels and name/meaning-based proxy checks.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dsagents import load_dataset

DATASET = "adult"
RUN_DIR = Path(__file__).resolve().parent
RARE_SHARE = 0.001  # categorical level rarer than 0.1% of rows

POST_OUTCOME_PATTERNS = [
    r"income", r"salary", r"wage", r"earn", r"class", r"label", r"target", r">50k", r"50k",
    r"final", r"status", r"outcome", r"payout", r"tax", r"bracket",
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
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(100 * s.isna().mean(), 3),
            "n_unique": int(s.nunique(dropna=True)),
            "unique_ratio": round(s.nunique(dropna=True) / n, 4),
            "top_value": top_val,
            "top_share": round(top_share, 4),
            "pct_zero": round(100 * float((s == 0).mean()), 2) if num else None,
            "min": float(s.min()) if num else None,
            "max": float(s.max()) if num else None,
            "mean": round(float(s.mean()), 4) if num else None,
            "median": float(s.median()) if num else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    X, y, meta = load_dataset(DATASET)
    (RUN_DIR / "data_meta.json").write_text(json.dumps(meta, indent=1))

    # Pre-dedupe view, still via load_dataset, to describe what dedupe removed.
    X_raw, y_raw, _ = load_dataset(DATASET, dedupe=False)

    prof = profile_columns(X)
    prof.to_csv(RUN_DIR / "profile.csv", index=False)

    n = len(X)
    pos_rate = float(y.mean())
    minority = min(pos_rate, 1 - pos_rate)
    target_ok = bool(y.notna().all() and y.nunique() == 2)

    # --- missingness ('?' converted to NaN by load_dataset) ---
    miss = prof.loc[prof.n_missing > 0, ["column", "n_missing", "pct_missing"]]
    missing_cols = miss.to_dict("records")
    any_missing_row = int(X.isna().any(axis=1).sum())
    miss_raw = {c: int(X_raw[c].isna().sum()) for c in X_raw.columns if X_raw[c].isna().any()}
    # Joint missingness pattern among the missing columns
    mcols = miss["column"].tolist()
    patterns = (X[mcols].isna().apply(lambda r: "+".join(c for c, v in r.items() if v) or "none", axis=1)
                .value_counts().to_dict()) if mcols else {}

    high_missing = prof.loc[prof.pct_missing > 50, ["column", "pct_missing"]].values.tolist()
    near_constant = prof.loc[prof.top_share > 0.99, "column"].tolist()
    id_like = prof.loc[prof.unique_ratio >= 0.95, "column"].tolist()
    high_card = prof.loc[(prof.unique_ratio >= 0.2) & (prof.unique_ratio < 0.95), "column"].tolist()

    # --- duplicates and conflicting labels (data-quality counts only) ---
    feat_dup_any = X.duplicated(keep=False)
    n_rows_in_conflict = int(feat_dup_any.sum())  # after exact dedupe, any feature-dup must differ in label
    n_conflict_groups = int(X[feat_dup_any].drop_duplicates().shape[0])
    # sanity: confirm every remaining feature-duplicate group has both labels
    grp = (X[feat_dup_any].assign(__y=y[feat_dup_any].values)
           .groupby(list(X.columns), dropna=False, observed=True)["__y"].nunique())
    all_conflicting = bool((grp == 2).all()) if len(grp) else True
    # Without fnlwgt, how many rows become feature-duplicates (relevant if fnlwgt is dropped)
    X_nofw = X.drop(columns=["fnlwgt"])
    n_dup_rows_without_fnlwgt = int(X_nofw.duplicated(keep=False).sum())
    n_extra_dup_without_fnlwgt = int(X_nofw.duplicated().sum())

    # --- fnlwgt ---
    fw = X["fnlwgt"]
    fnlwgt_info = {
        "min": float(fw.min()), "max": float(fw.max()), "median": float(fw.median()),
        "n_unique": int(fw.nunique()), "unique_ratio": round(fw.nunique() / n, 4),
        "skew": round(float(fw.skew()), 3),
    }

    # --- education vs education-num (feature-feature) ---
    ct = pd.crosstab(X["education"], X["education-num"])
    edu_levels_per_cat = (ct > 0).sum(axis=1)
    cats_per_num = (ct > 0).sum(axis=0)
    edu_one_to_one = bool((edu_levels_per_cat == 1).all() and (cats_per_num == 1).all())
    edu_map = {str(k): int(ct.loc[k].idxmax()) for k in ct.index}
    edu_map = dict(sorted(edu_map.items(), key=lambda kv: kv[1]))

    # --- zero inflation / top coding ---
    cg, cl = X["capital-gain"], X["capital-loss"]
    capital_info = {
        "capital-gain_pct_zero": round(100 * float((cg == 0).mean()), 2),
        "capital-loss_pct_zero": round(100 * float((cl == 0).mean()), 2),
        "both_nonzero_rows": int(((cg > 0) & (cl > 0)).sum()),
        "capital-gain_max": float(cg.max()),
        "capital-gain_n_at_99999": int((cg == 99999).sum()),
        "capital-gain_nonzero_median": float(cg[cg > 0].median()),
        "capital-loss_nonzero_median": float(cl[cl > 0].median()),
    }
    hpw = X["hours-per-week"]
    topcode_info = {
        "hours-per-week_n_at_99": int((hpw == 99).sum()),
        "age_n_at_90": int((X["age"] == 90).sum()),
    }

    # --- rare categorical levels ---
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    rare_levels = {}
    for c in cat_cols:
        vc = X[c].value_counts(dropna=True)
        rare = vc[vc / n < RARE_SHARE]
        if len(rare):
            rare_levels[c] = {str(k): int(v) for k, v in rare.items()}
    nc = X["native-country"].value_counts(dropna=True)
    native_info = {
        "n_levels": int(nc.size),
        "top": str(nc.index[0]), "top_share_of_non_missing": round(float(nc.iloc[0] / nc.sum()), 4),
        "n_levels_lt_0.1pct": int((nc / n < 0.001).sum()),
        "n_levels_lt_50_rows": int((nc < 50).sum()),
        "smallest": {str(k): int(v) for k, v in nc.tail(5).items()},
    }

    # --- feature-feature redundancy among demographic columns ---
    rel_sex = pd.crosstab(X["relationship"], X["sex"]).to_dict()
    rel_marital = pd.crosstab(X["relationship"], X["marital-status"])

    # --- leakage / proxy by name and meaning ---
    target = meta["target"].lower()
    name_hits = [c for c in X.columns
                 if target in c.lower() or any(re.search(p, c.lower()) for p in POST_OUTCOME_PATTERNS)]
    leaky_present = [c for c in meta["leaky_columns_dropped"] if c in X.columns]

    summary = {
        "n_rows_raw": meta["n_rows_raw"], "n_exact_duplicates_removed": meta["n_exact_duplicates_removed"],
        "n_rows": n, "n_cols": X.shape[1], "columns": list(X.columns),
        "dtypes": {c: str(X[c].dtype) for c in X.columns},
        "positive_rate": pos_rate, "positive_rate_raw": float(y_raw.mean()),
        "minority_share": minority, "imbalanced": minority < 0.35, "target_ok": target_ok,
        "missing_cols": missing_cols, "missing_cols_raw_counts": miss_raw,
        "rows_with_any_missing": any_missing_row,
        "rows_with_any_missing_pct": round(100 * any_missing_row / n, 2),
        "missing_patterns": patterns,
        "high_missing": high_missing, "near_constant": near_constant,
        "id_like": id_like, "high_cardinality": high_card,
        "feature_identical_conflicting_label_rows": n_rows_in_conflict,
        "feature_identical_conflicting_label_groups": n_conflict_groups,
        "all_remaining_feature_dups_conflict": all_conflicting,
        "rows_feature_dup_if_fnlwgt_dropped": n_dup_rows_without_fnlwgt,
        "extra_dup_rows_if_fnlwgt_dropped": n_extra_dup_without_fnlwgt,
        "fnlwgt": fnlwgt_info,
        "education_one_to_one_with_education_num": edu_one_to_one,
        "education_to_num": edu_map,
        "capital": capital_info, "top_coding": topcode_info,
        "native_country": native_info, "rare_levels_lt_0.1pct": rare_levels,
        "relationship_x_sex": rel_sex,
        "relationship_x_marital_status": rel_marital.to_dict(),
        "leak_name_hits": name_hits, "known_leaky_still_present": leaky_present,
        "notes": meta["notes"],
    }
    (RUN_DIR / "profile_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(prof.to_string(index=False))


if __name__ == "__main__":
    main()
