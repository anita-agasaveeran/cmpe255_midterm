"""Stage 2: exploratory data analysis on the Adult TRAINING split only.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/adult/02_eda.py

Descriptive only. Nothing is imputed, encoded, dropped or saved for modeling; derived columns are built
here only to describe the data. The hold-out rows are never loaded into a variable.
Outputs: figures/fig01..fig10 PNGs and eda_summary.json (every number quoted in eda.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from dsagents import build_preprocessor, load_dataset, load_train, make_model_pipeline, stratified_cv

SEED = 42
RUN_DIR = Path("runs/adult")
FIG = RUN_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 8,
                     "figure.constrained_layout.use": True})

X, y, _ = load_dataset("adult")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y  # only the training rows are kept from here on
X_train = X_train.reset_index(drop=True)
y_train = y_train.astype(int).reset_index(drop=True)
D = X_train.copy()
D["y"] = y_train.values
BASE = float(y_train.mean())
NUM = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
S: dict = {"n_train": len(X_train), "n_pos": int(y_train.sum()), "base_rate": BASE}
print(f"train rows {len(X_train)}, base rate {BASE:.4f}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 4), round(c + h, 4))


def rate_table(key: pd.Series, yv: pd.Series = None) -> pd.DataFrame:
    yv = D["y"] if yv is None else yv
    k = key.astype(object).where(key.notna(), "__missing__")
    g = pd.DataFrame({"k": k.values, "y": yv.values}).groupby("k")["y"].agg(["size", "sum"])
    g.columns = ["n", "pos"]
    g["rate"] = (g["pos"] / g["n"]).round(4)
    g["ci"] = [wilson(int(p), int(n)) for p, n in zip(g["pos"], g["n"])]
    g["small_n<30"] = g["n"] < 30
    return g.sort_values("rate", ascending=False)


def tbl_to_dict(t: pd.DataFrame) -> dict:
    return {str(i): {"n": int(r.n), "pos": int(r.pos), "rate": float(r.rate), "ci95": list(r.ci),
                     "small": bool(r["small_n<30"])} for i, r in t.iterrows()}


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a.fillna("__missing__"), b.fillna("__missing__")).values.astype(float)
    n = ct.sum()
    exp = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / exp).sum()
    r, c = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


# ---------------------------------------------------------------- 1. univariate
uni = {}
for c in NUM:
    s = D[c]
    uni[c] = {"min": float(s.min()), "q25": float(s.quantile(.25)), "median": float(s.median()),
              "q75": float(s.quantile(.75)), "max": float(s.max()), "mean": float(s.mean()),
              "skew": round(float(s.skew()), 3), "kurtosis": round(float(s.kurt()), 2),
              "skew_log1p": round(float(np.log1p(s).skew()), 3),
              "zero_share": round(float((s == 0).mean()), 4), "n_unique": int(s.nunique())}
for c in ["capital-gain", "capital-loss"]:
    nz = D.loc[D[c] > 0, c]
    uni[c]["nonzero_n"] = int(len(nz))
    uni[c]["nonzero_median"] = float(nz.median())
    uni[c]["nonzero_skew_log1p"] = round(float(np.log1p(nz).skew()), 3)
    vc = nz.value_counts()
    uni[c]["nonzero_distinct_values"] = int(len(vc))
    uni[c]["nonzero_top10_share"] = round(float(vc.head(10).sum() / len(nz)), 4)
    uni[c]["nonzero_top5_values"] = {str(int(k)): int(v) for k, v in vc.head(5).items()}
uni["hours-per-week"]["share_eq_40"] = round(float((D["hours-per-week"] == 40).mean()), 4)
S["univariate_numeric"] = uni
S["categorical_counts"] = {c: {str(k): int(v) for k, v in D[c].fillna("__missing__").value_counts().items()} for c in CAT}

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, c in zip(axes.ravel(), NUM):
    if c in ("capital-gain", "capital-loss"):
        nz = D.loc[D[c] > 0, c]
        ax.hist(np.log1p(nz), bins=40, color="tab:blue", edgecolor="white")
        ax.set_xlabel(f"log1p({c}), non-zero rows only")
        ax.set_title(f"{c}: {uni[c]['zero_share']:.1%} zeros; non-zero n={len(nz)}")
    else:
        ax.hist(D[c], bins=50, color="tab:blue", edgecolor="white")
        ax.set_xlabel(c)
        ax.set_title(f"{c} (skew {uni[c]['skew']:.2f})")
    ax.set_ylabel("count")
fig.suptitle(f"Fig 1. Numeric distributions, training split (n={len(D)})")
fig.savefig(FIG / "fig01_numeric_distributions.png"); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, c in zip(axes.ravel(), CAT):
    vc = D[c].fillna("__missing__").value_counts()
    if c == "native-country":
        vc = vc.head(15)
    ax.barh(vc.index[::-1].astype(str), vc.values[::-1], color="tab:gray")
    ax.set_xlabel("count"); ax.set_title(c + (" (top 15 of %d)" % D[c].nunique() if c == "native-country" else ""))
    ax.tick_params(axis="y", labelsize=7)
fig.suptitle("Fig 2. Categorical level counts, training split (sorted)")
fig.savefig(FIG / "fig02_categorical_counts.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. missingness
miss = {}
for c in ["workclass", "occupation", "native-country"]:
    m = D[c].isna()
    miss[c] = {"n_missing": int(m.sum()), "pct": round(float(m.mean() * 100), 3),
               "rate_missing": round(float(D.loc[m, "y"].mean()), 4), "ci_missing": wilson(int(D.loc[m, "y"].sum()), int(m.sum())),
               "rate_present": round(float(D.loc[~m, "y"].mean()), 4), "ci_present": wilson(int(D.loc[~m, "y"].sum()), int((~m).sum()))}
pattern = (D["workclass"].isna().map({True: "W", False: ""}) + D["occupation"].isna().map({True: "O", False: ""})
           + D["native-country"].isna().map({True: "C", False: ""})).replace("", "none")
pat_names = {"none": "none", "WO": "workclass+occupation", "C": "native-country", "WOC": "all three", "O": "occupation only"}
pt = rate_table(pattern.map(pat_names))
miss["patterns"] = tbl_to_dict(pt)
wo = D["workclass"].isna() & D["occupation"].isna()
miss["wo_missing_profile"] = {
    "median_age_missing": float(D.loc[wo, "age"].median()), "median_age_present": float(D.loc[~wo, "age"].median()),
    "share_age_ge_60_missing": round(float((D.loc[wo, "age"] >= 60).mean()), 4),
    "share_age_ge_60_present": round(float((D.loc[~wo, "age"] >= 60).mean()), 4),
    "share_age_le_22_missing": round(float((D.loc[wo, "age"] <= 22).mean()), 4),
    "share_age_le_22_present": round(float((D.loc[~wo, "age"] <= 22).mean()), 4),
    "median_hours_missing": float(D.loc[wo, "hours-per-week"].median()),
    "median_hours_present": float(D.loc[~wo, "hours-per-week"].median()),
}
occ_only = D["occupation"].isna() & D["workclass"].notna()
miss["occupation_only_missing_workclass_levels"] = {str(k): int(v) for k, v in D.loc[occ_only, "workclass"].value_counts().items()}
S["missingness"] = miss

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
labs, rates, lo, hi, ns = [], [], [], [], []
for c, v in miss.items():
    if c not in ("workclass", "occupation", "native-country"):
        continue
    for tag in ("missing", "present"):
        labs.append(f"{c}\n{tag}"); rates.append(v[f"rate_{tag}"]); ci = v[f"ci_{tag}"]
        lo.append(v[f"rate_{tag}"] - ci[0]); hi.append(ci[1] - v[f"rate_{tag}"])
        ns.append(v["n_missing"] if tag == "missing" else len(D) - v["n_missing"])
ax.bar(range(len(labs)), rates, yerr=[lo, hi], color=["tab:red", "tab:blue"] * 3, capsize=3)
for i, (r, n) in enumerate(zip(rates, ns)):
    ax.text(i, r + 0.02, f"n={n}", ha="center", fontsize=7)
ax.axhline(BASE, ls="--", c="k", lw=0.8, label=f"base rate {BASE:.3f}")
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=7)
ax.set_ylabel("P(>50K) with 95% Wilson CI"); ax.set_title("Positive rate when the column is missing vs present"); ax.legend()
ax = axes[1]
ax.barh(pt.index.astype(str), pt["rate"], color="tab:purple")
for i, (r, n) in enumerate(zip(pt["rate"], pt["n"])):
    ax.text(r + 0.005, i, f"{r:.3f} (n={n})", va="center", fontsize=7)
ax.axvline(BASE, ls="--", c="k", lw=0.8)
ax.set_xlabel("P(>50K)"); ax.set_ylabel("missingness pattern"); ax.set_title("Positive rate by co-missingness pattern")
fig.suptitle("Fig 3. Missingness against the target (training split)")
fig.savefig(FIG / "fig03_missingness.png"); plt.close(fig)

# ---------------------------------------------------------------- 3. target relationships
rates = {c: rate_table(D[c]) for c in CAT}
S["rate_by_category"] = {c: tbl_to_dict(t) for c, t in rates.items()}
edu_rate = rate_table(D["education-num"].astype(int))
S["rate_by_education_num"] = tbl_to_dict(edu_rate.sort_index())

fig, axes = plt.subplots(2, 4, figsize=(17, 9))
for ax, c in zip(axes.ravel(), CAT):
    t = rates[c]
    if c == "native-country":
        t = t[t["n"] >= 100]
    t = t.sort_values("rate")
    err = np.array([[r - ci[0], ci[1] - r] for r, ci in zip(t["rate"], t["ci"])]).T
    colors = ["tab:orange" if s else "tab:blue" for s in t["small_n<30"]]
    ax.barh(t.index.astype(str), t["rate"], xerr=err, color=colors, capsize=2)
    for i, (r, n) in enumerate(zip(t["rate"], t["n"])):
        ax.text(min(r + 0.03, 0.9), i, f"n={n}", va="center", fontsize=6)
    ax.axvline(BASE, ls="--", c="k", lw=0.8)
    ax.set_xlim(0, 1); ax.set_xlabel("P(>50K), 95% CI")
    ax.set_title(c + (" (levels with n>=100)" if c == "native-country" else ""))
    ax.tick_params(axis="y", labelsize=6.5)
fig.suptitle("Fig 4. Positive rate by category level with counts (orange = n<30; dashed = base rate)")
fig.savefig(FIG / "fig04_rate_by_category.png"); plt.close(fig)

numclass = {}
for c in NUM:
    a, b = D.loc[D.y == 1, c], D.loc[D.y == 0, c]
    numclass[c] = {"median_pos": float(a.median()), "median_neg": float(b.median()),
                   "mean_pos": round(float(a.mean()), 2), "mean_neg": round(float(b.mean()), 2),
                   "cohens_d": round(cohens_d(a, b), 3), "cohens_d_log1p": round(cohens_d(np.log1p(a), np.log1p(b)), 3),
                   "auc_raw_rank": round(float(roc_auc_score(D.y, D[c])), 4)}
S["numeric_by_class"] = numclass

# interactions
married = D["marital-status"].eq("Married-civ-spouse")
inter_edu = D.groupby([D["education-num"].astype(int), married])["y"].agg(["size", "mean"])
S["interaction_edu_x_married"] = {f"{int(e)}|{'married' if m else 'not_married'}": {"n": int(r["size"]), "rate": round(float(r["mean"]), 4)}
                                  for (e, m), r in inter_edu.iterrows()}
age_bin = pd.cut(D["age"], [16, 25, 35, 45, 55, 65, 91], right=False)
inter_age_sex = D.groupby([age_bin, D["sex"]], observed=True)["y"].agg(["size", "mean"])
S["interaction_age_x_sex"] = {f"{a}|{s}": {"n": int(r["size"]), "rate": round(float(r["mean"]), 4)} for (a, s), r in inter_age_sex.iterrows()}
mar_sex = D.groupby([married, D["sex"]])["y"].agg(["size", "mean"])
S["interaction_married_x_sex"] = {f"{'married' if m else 'not_married'}|{s}": {"n": int(r["size"]), "rate": round(float(r["mean"]), 4)} for (m, s), r in mar_sex.iterrows()}

fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
for ax, c in zip(axes.ravel()[:6], NUM):
    a, b = D.loc[D.y == 1, c], D.loc[D.y == 0, c]
    if c in ("capital-gain", "capital-loss"):
        a, b = np.log1p(a), np.log1p(b); xl = f"log1p({c})"
    else:
        xl = c
    bins = np.histogram_bin_edges(pd.concat([a, b]), bins=40)
    ax.hist(b, bins=bins, density=True, alpha=0.55, label=f"<=50K (n={len(b)})", color="tab:blue")
    ax.hist(a, bins=bins, density=True, alpha=0.55, label=f">50K (n={len(a)})", color="tab:red")
    ax.set_xlabel(xl); ax.set_ylabel("density")
    ax.set_title(f"{c}: d={numclass[c]['cohens_d']:.2f}, rank AUC={numclass[c]['auc_raw_rank']:.3f}")
    ax.legend(fontsize=6)
ax = axes.ravel()[6]
for m, col in [(True, "tab:red"), (False, "tab:blue")]:
    sub = inter_edu.xs(m, level=1)
    sub = sub[sub["size"] >= 30]
    ax.plot(sub.index, sub["mean"], marker="o", color=col, label=("Married-civ-spouse" if m else "not married-civ"))
ax.set_xlabel("education-num (points with n>=30)"); ax.set_ylabel("P(>50K)"); ax.set_title("education-num x married"); ax.legend(fontsize=7)
ax = axes.ravel()[7]
for s, col in [("Male", "tab:green"), ("Female", "tab:purple")]:
    sub = inter_age_sex.xs(s, level=1)
    ax.plot([str(i) for i in sub.index], sub["mean"], marker="o", color=col, label=s)
ax.set_xlabel("age band"); ax.set_ylabel("P(>50K)"); ax.set_title("age band x sex"); ax.legend(fontsize=7)
ax.tick_params(axis="x", rotation=30)
fig.suptitle("Fig 5. Numeric features by class (density) and two interactions")
fig.savefig(FIG / "fig05_numeric_by_class.png"); plt.close(fig)

# ---------------------------------------------------------------- capital-*, caps, fnlwgt deciles
cg_bins = pd.cut(D["capital-gain"], [-1, 0, 3000, 5000, 7000, 10000, 20000, 99998, 99999],
                 labels=["0", "1-3k", "3k-5k", "5k-7k", "7k-10k", "10k-20k", "20k-99,998", "99,999"])
cl_bins = pd.cut(D["capital-loss"], [-1, 0, 1500, 1800, 2000, 2500, 5000],
                 labels=["0", "1-1.5k", "1.5k-1.8k", "1.8k-2k", "2k-2.5k", ">2.5k"])
hr_bins = pd.cut(D["hours-per-week"], [0, 20, 35, 39, 40, 45, 50, 60, 98, 99],
                 labels=["1-20", "21-35", "36-39", "40", "41-45", "46-50", "51-60", "61-98", "99"])
ag_bins = pd.cut(D["age"], [16, 20, 25, 30, 40, 50, 60, 70, 89, 90],
                 labels=["17-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71-89", "90"])
fw_bins = pd.qcut(D["fnlwgt"], 10)
caps = {"capital_gain_bins": tbl_to_dict(rate_table(cg_bins.astype(str)).loc[cg_bins.cat.categories.astype(str)]),
        "capital_loss_bins": tbl_to_dict(rate_table(cl_bins.astype(str)).loc[cl_bins.cat.categories.astype(str)]),
        "hours_bins": tbl_to_dict(rate_table(hr_bins.astype(str)).loc[hr_bins.cat.categories.astype(str)]),
        "age_bins": tbl_to_dict(rate_table(ag_bins.astype(str)).loc[ag_bins.cat.categories.astype(str)]),
        "fnlwgt_deciles": tbl_to_dict(rate_table(fw_bins.astype(str)).loc[fw_bins.cat.categories.astype(str)])}
cgnz = D["capital-gain"] > 0
clnz = D["capital-loss"] > 0
caps["cg_nonzero"] = {"n": int(cgnz.sum()), "rate": round(float(D.loc[cgnz, "y"].mean()), 4)}
caps["cl_nonzero"] = {"n": int(clnz.sum()), "rate": round(float(D.loc[clnz, "y"].mean()), 4)}
caps["both_zero"] = {"n": int((~cgnz & ~clnz).sum()), "rate": round(float(D.loc[~cgnz & ~clnz, "y"].mean()), 4)}
caps["both_nonzero_n"] = int((cgnz & clnz).sum())
ge7 = D["capital-gain"] >= 7000
caps["cg_ge_7000"] = {"n": int(ge7.sum()), "pos": int(D.loc[ge7, "y"].sum()), "rate": round(float(D.loc[ge7, "y"].mean()), 4),
                      "share_of_all_positives": round(float(D.loc[ge7, "y"].sum() / D.y.sum()), 4)}
cap_cg = D["capital-gain"] == 99999
caps["cg_99999"] = {"n": int(cap_cg.sum()), "pos": int(D.loc[cap_cg, "y"].sum()), "rate": round(float(D.loc[cap_cg, "y"].mean()), 4),
                    "next_largest_value": float(D.loc[~cap_cg, "capital-gain"].max())}
h99 = D["hours-per-week"] == 99
caps["hours_99"] = {"n": int(h99.sum()), "rate": round(float(D.loc[h99, "y"].mean()), 4),
                    "n_ge_80": int((D["hours-per-week"] >= 80).sum())}
a90 = D["age"] == 90
caps["age_90"] = {"n": int(a90.sum()), "rate": round(float(D.loc[a90, "y"].mean()), 4),
                  "n_age_85_89": int(D["age"].between(85, 89).sum())}
caps["fnlwgt_spearman_with_y"] = round(float(D[["fnlwgt", "y"]].corr("spearman").iloc[0, 1]), 4)
S["capital_and_caps"] = caps

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, (k, lab) in zip(axes, [("capital_gain_bins", "capital-gain band"), ("capital_loss_bins", "capital-loss band"),
                               ("hours_bins", "hours-per-week band"), ("age_bins", "age band"), ("fnlwgt_deciles", "fnlwgt decile")]):
    t = caps[k]
    keys = list(t)
    r = [t[q]["rate"] for q in keys]
    err = [[t[q]["rate"] - t[q]["ci95"][0] for q in keys], [t[q]["ci95"][1] - t[q]["rate"] for q in keys]]
    ax.bar(range(len(keys)), r, yerr=err, capsize=2, color="tab:blue")
    for i, q in enumerate(keys):
        ax.text(i, min(r[i] + 0.04, 0.95), f"n={t[q]['n']}", ha="center", fontsize=5.5, rotation=90)
    ax.axhline(BASE, ls="--", c="k", lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"D{i+1}" for i in range(len(keys))] if k == "fnlwgt_deciles" else keys, rotation=60, fontsize=6.5)
    ax.set_ylim(0, 1.1); ax.set_xlabel(lab); ax.set_ylabel("P(>50K), 95% CI")
axes[0].set_title("capital-gain (99,999 = top-code)"); axes[1].set_title("capital-loss")
axes[2].set_title("hours-per-week (99 = cap)"); axes[3].set_title("age (90 = cap)"); axes[4].set_title("fnlwgt deciles (flat = no signal)")
fig.suptitle("Fig 6. Positive rate across bands: capital columns, top-codes and fnlwgt")
fig.savefig(FIG / "fig06_capital_caps_fnlwgt.png"); plt.close(fig)

# ---------------------------------------------------------------- native-country rare levels
nc = rates["native-country"]
nc_known = nc.drop(index="__missing__", errors="ignore")
grp = D["native-country"].map(lambda v: "__missing__" if pd.isna(v) else ("United-States" if v == "United-States" else ("Mexico" if v == "Mexico" else "Other")))
S["native_country"] = {
    "n_levels_train": int(D["native-country"].nunique()),
    "n_levels_lt30": int((nc_known["n"] < 30).sum()), "n_levels_lt50": int((nc_known["n"] < 50).sum()),
    "rows_in_levels_lt30": int(nc_known.loc[nc_known["n"] < 30, "n"].sum()),
    "levels_lt30": {str(k): int(v) for k, v in nc_known.loc[nc_known["n"] < 30, "n"].sort_values().items()},
    "grouped_us_mexico_other": tbl_to_dict(rate_table(grp)),
    "us_share_nonmissing": round(float((D["native-country"] == "United-States").sum() / D["native-country"].notna().sum()), 4),
}

# ---------------------------------------------------------------- mutual information
Menc = pd.DataFrame(index=D.index)
for c in NUM:
    Menc[c] = D[c].astype(float)
for c in CAT:
    Menc[c] = pd.factorize(D[c].fillna("__missing__"))[0]
disc = np.array([c in CAT for c in Menc.columns])
mis = np.mean([mutual_info_classif(Menc.values, D.y.values, discrete_features=disc, n_neighbors=3, random_state=s)
               for s in (0, 1, 2)], axis=0)
mi = pd.Series(mis, index=Menc.columns).sort_values(ascending=False)
S["mutual_info"] = {k: round(float(v), 4) for k, v in mi.items()}
# Null checks for the kNN estimator: the same columns with labels permuted, plus pure noise.
rng = np.random.default_rng(SEED)
y_perm = rng.permutation(D.y.values)
null_cont = mutual_info_classif(np.c_[Menc[NUM].values, rng.uniform(size=len(D))], y_perm,
                                discrete_features=False, n_neighbors=3, random_state=0)
S["mutual_info_null_permuted_y"] = {k: round(float(v), 4) for k, v in zip(NUM + ["uniform_noise"], null_cont)}
# Estimator-free cross-check: plug-in MI on 20 quantile bins (numerics) / raw levels (categoricals).
from sklearn.metrics import mutual_info_score  # noqa: E402
mi_bin = {}
for c in Menc.columns:
    if c in ("capital-gain", "capital-loss"):  # zero-inflated: zero is its own bin, non-zero values in 19 quantile bins
        v = pd.Series(-1, index=D.index)
        nzm = D[c] > 0
        v[nzm] = pd.qcut(D.loc[nzm, c], 19, labels=False, duplicates="drop")
    elif c in NUM:
        v = pd.qcut(D[c], 20, labels=False, duplicates="drop")
    else:
        v = Menc[c]
    mi_bin[c] = float(mutual_info_score(D.y.values, v))
mi_bin = pd.Series(mi_bin).sort_values(ascending=False)
S["mutual_info_binned"] = {k: round(float(v), 4) for k, v in mi_bin.items()}
# fnlwgt: the kNN estimator is sensitive to exact ties. Check the k dependence and the tie groups.
S["fnlwgt_knn_mi_by_k"] = {str(k): round(float(mutual_info_classif(D[["fnlwgt"]].values, D.y.values, discrete_features=False,
                                                                  n_neighbors=k, random_state=0)[0]), 4) for k in (3, 10, 50)}
g = D.groupby("fnlwgt")["y"].agg(["size", "mean"])
multi = g[g["size"] >= 2]
purity_null = []
for s in range(20):
    yp = np.random.default_rng(s).permutation(D.y.values)
    gg = pd.Series(yp).groupby(D["fnlwgt"].values).agg(["size", "mean"])
    mm = gg[gg["size"] >= 2]
    purity_null.append(float(((mm["mean"] == 0) | (mm["mean"] == 1)).mean()))
in_multi = D["fnlwgt"].isin(multi.index)
S["fnlwgt_ties"] = {
    "n_unique": int(D["fnlwgt"].nunique()), "rows_in_shared_value_groups": int(multi["size"].sum()), "n_groups": int(len(multi)),
    "label_pure_share": round(float(((multi["mean"] == 0) | (multi["mean"] == 1)).mean()), 4),
    "label_pure_share_permuted_mean20": round(float(np.mean(purity_null)), 4),
    "same_within_group_share": {c: round(float(D[in_multi].groupby("fnlwgt")[c].nunique(dropna=False).eq(1).mean()), 4)
                                for c in ["sex", "race", "native-country", "marital-status", "education", "age"]},
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, ser, ttl in [(axes[0], mi, "kNN estimator (mutual_info_classif, mean of 3 seeds)"),
                     (axes[1], mi_bin, "plug-in MI, numerics in 20 quantile bins")]:
    ax.barh(ser.index[::-1], ser.values[::-1], color="tab:green")
    for i, v in enumerate(ser.values[::-1]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("mutual information with class (nats)"); ax.set_ylabel("feature"); ax.set_title(ttl)
axes[0].axvline(S["mutual_info_null_permuted_y"]["fnlwgt"], c="red", ls="--",
                label=f"fnlwgt MI with permuted y = {S['mutual_info_null_permuted_y']['fnlwgt']:.3f}")
axes[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Fig 7. Mutual information ranking (training split only)")
fig.savefig(FIG / "fig07_mutual_info.png"); plt.close(fig)

# ---------------------------------------------------------------- 4. correlation / redundancy
spear = D[NUM + ["y"]].corr("spearman")
S["spearman_numeric"] = {f"{a}|{b}": round(float(spear.loc[a, b]), 4) for i, a in enumerate(NUM + ["y"]) for b in (NUM + ["y"])[i + 1:]}
cv_cols = CAT
cvm = pd.DataFrame(np.eye(len(cv_cols)), index=cv_cols, columns=cv_cols)
for i, a in enumerate(cv_cols):
    for b in cv_cols[i + 1:]:
        v = cramers_v(D[a], D[b]); cvm.loc[a, b] = cvm.loc[b, a] = v
S["cramers_v"] = {f"{a}|{b}": round(float(cvm.loc[a, b]), 4) for i, a in enumerate(cv_cols) for b in cv_cols[i + 1:]}
edu_map = D.groupby("education")["education-num"].nunique()
num_map = D.groupby("education-num")["education"].nunique()
S["education_one_to_one_train"] = bool((edu_map == 1).all() and (num_map == 1).all())
S["cramers_v_education_vs_education_num"] = round(cramers_v(D["education"], D["education-num"].astype(int).astype(str)), 4)
rel_sex = pd.crosstab(D["relationship"], D["sex"])
S["relationship_x_sex"] = {str(r): {str(s): int(v) for s, v in row.items()} for r, row in rel_sex.iterrows()}
rel_mar = pd.crosstab(D["relationship"], D["marital-status"])
S["relationship_x_marital"] = {str(r): {str(s): int(v) for s, v in row.items() if v > 0} for r, row in rel_mar.iterrows()}
hw = D["relationship"].isin(["Husband", "Wife"])
S["husband_wife_share_married_civ"] = round(float(D.loc[hw, "marital-status"].eq("Married-civ-spouse").mean()), 4)
S["married_civ_share_husband_wife"] = round(float(D.loc[married, "relationship"].isin(["Husband", "Wife"]).mean()), 4)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
im = axes[0].imshow(spear.values, cmap="RdBu_r", vmin=-1, vmax=1)
axes[0].set_xticks(range(len(spear))); axes[0].set_xticklabels(spear.columns, rotation=45, ha="right")
axes[0].set_yticks(range(len(spear))); axes[0].set_yticklabels(spear.index)
for i in range(len(spear)):
    for j in range(len(spear)):
        axes[0].text(j, i, f"{spear.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
axes[0].set_title("Spearman correlation, numerics + target"); fig.colorbar(im, ax=axes[0], shrink=0.8)
im = axes[1].imshow(cvm.values, cmap="viridis", vmin=0, vmax=1)
axes[1].set_xticks(range(len(cvm))); axes[1].set_xticklabels(cvm.columns, rotation=45, ha="right")
axes[1].set_yticks(range(len(cvm))); axes[1].set_yticklabels(cvm.index)
for i in range(len(cvm)):
    for j in range(len(cvm)):
        axes[1].text(j, i, f"{cvm.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if cvm.values[i, j] < 0.6 else "k")
axes[1].set_title("Cramer's V between categoricals (missing = own level)"); fig.colorbar(im, ax=axes[1], shrink=0.8)
fig.suptitle("Fig 8. Correlation and redundancy (education vs education-num is an exact 1:1 map, V=1)")
fig.savefig(FIG / "fig08_correlation_redundancy.png"); plt.close(fig)

# ---------------------------------------------------------------- 5. outliers (descriptive)
out = {}
for c in NUM:
    s = D[c]
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    lo_, hi_ = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (s - s.mean()) / s.std()
    out[c] = {"iqr": float(iqr), "lower": float(lo_), "upper": float(hi_), "n_iqr_low": int((s < lo_).sum()),
              "n_iqr_high": int((s > hi_).sum()), "n_abs_z_gt3": int((z.abs() > 3).sum()),
              "rate_iqr_outliers": round(float(D.loc[(s < lo_) | (s > hi_), "y"].mean()), 4) if ((s < lo_) | (s > hi_)).any() else None}
S["outliers_univariate"] = out
S["capital_gain_max_z"] = round(float((D["capital-gain"].max() - D["capital-gain"].mean()) / D["capital-gain"].std()), 2)
S["share_not_married_civ_by_sex"] = {s_: round(float((~married[D["sex"] == s_]).mean()), 4) for s_ in ["Female", "Male"]}

# ---------------------------------------------------------------- 6. leakage smell test + ablations
cv5 = stratified_cv(SEED, 5)
probe = {}
for c in X_train.columns:
    pipe = make_model_pipeline(HistGradientBoostingClassifier(max_iter=100, random_state=SEED),
                               preprocessor=build_preprocessor(scale=False, max_categories=50))
    sc = cross_val_score(pipe, X_train[[c]], y_train, cv=cv5, scoring="roc_auc")
    probe[c] = {"mean": round(float(sc.mean()), 4), "std": round(float(sc.std()), 4)}
    print("probe", c, probe[c])
S["single_feature_probe_hgb_cv5"] = dict(sorted(probe.items(), key=lambda kv: -kv[1]["mean"]))
S["single_feature_probe_max"] = max(v["mean"] for v in probe.values())


def hgb():
    return make_model_pipeline(HistGradientBoostingClassifier(random_state=SEED),
                               preprocessor=build_preprocessor(scale=False, max_categories=50))


def lr():
    return make_model_pipeline(LogisticRegression(max_iter=3000, random_state=SEED))


sets = {
    "all_14": list(X_train.columns),
    "minus_fnlwgt": [c for c in X_train.columns if c != "fnlwgt"],
    "minus_capital": [c for c in X_train.columns if c not in ("capital-gain", "capital-loss")],
    "minus_fnlwgt_capital": [c for c in X_train.columns if c not in ("fnlwgt", "capital-gain", "capital-loss")],
    "minus_education_str": [c for c in X_train.columns if c != "education"],
    "minus_sex_race": [c for c in X_train.columns if c not in ("sex", "race")],
    "minus_sex_race_relationship_marital": [c for c in X_train.columns if c not in ("sex", "race", "relationship", "marital-status")],
}
abl = {}
for mname, mk in [("hgb", hgb), ("logreg", lr)]:
    for sname, cols in sets.items():
        r = cross_validate(mk(), X_train[cols], y_train, cv=cv5, scoring=["roc_auc", "average_precision"])
        abl[f"{mname}|{sname}"] = {"roc_auc": round(float(r["test_roc_auc"].mean()), 4), "roc_auc_std": round(float(r["test_roc_auc"].std()), 4),
                                    "pr_auc": round(float(r["test_average_precision"].mean()), 4),
                                    "pr_auc_std": round(float(r["test_average_precision"].std()), 4)}
        print("ablation", mname, sname, abl[f"{mname}|{sname}"])
S["ablation_cv5"] = abl
S["ablation_note"] = ("HistGradientBoosting (default params) on build_preprocessor(scale=False, max_categories=50); "
                      "logreg = dsagents default preprocessor (median impute + indicator, StandardScaler, one-hot max 20 levels). "
                      "Raw capital-* go into logreg untransformed. Exploratory, not model selection.")
# log1p capital for logreg (stateless transform inside the pipeline, to size the gain for the feature-engineer)
from sklearn.preprocessing import FunctionTransformer  # noqa: E402


def _log_cap(df):
    df = df.copy()
    for c in ("capital-gain", "capital-loss"):
        df[c] = np.log1p(df[c])
    return df


def _cap_bands(df):
    # Fixed (not fitted) band edges read off Fig 6. Stateless, so it cannot leak across CV folds,
    # but the edges were chosen by looking at the whole training split: treat the CV gain as slightly optimistic.
    df = df.copy()
    df["capital-gain"] = pd.cut(df["capital-gain"], [-1, 0, 3000, 7000, 1e6], labels=["cg0", "cg1_3k", "cg3_7k", "cg7k+"]).astype(str)
    df["capital-loss"] = pd.cut(df["capital-loss"], [-1, 0, 1800, 2000, 1e6], labels=["cl0", "cl1_1.8k", "cl1.8_2k", "cl2k+"]).astype(str)
    return df


for tag, fn in [("logreg_log1p_capital|all_14", _log_cap), ("logreg_capital_bands|all_14", _cap_bands)]:
    pipe = make_model_pipeline(LogisticRegression(max_iter=3000, random_state=SEED), features=FunctionTransformer(fn))
    r = cross_validate(pipe, X_train, y_train, cv=cv5, scoring=["roc_auc", "average_precision"])
    S["ablation_cv5"][tag] = {"roc_auc": round(float(r["test_roc_auc"].mean()), 4), "roc_auc_std": round(float(r["test_roc_auc"].std()), 4),
                              "pr_auc": round(float(r["test_average_precision"].mean()), 4), "pr_auc_std": round(float(r["test_average_precision"].std()), 4)}
    print("ablation", tag, S["ablation_cv5"][tag])

# sex / race recoverability from other features (fairness proxies). Target is not used here.
sex01 = (D["sex"] == "Male").astype(int)
prox = {}
for name, cols in [("relationship", ["relationship"]), ("relationship+marital", ["relationship", "marital-status"]),
                   ("all_except_sex", [c for c in X_train.columns if c != "sex"])]:
    sc = cross_val_score(hgb(), X_train[cols], sex01, cv=cv5, scoring="roc_auc")
    prox[f"sex_from_{name}"] = round(float(sc.mean()), 4)
white = (D["race"] == "White").astype(int)
for name, cols in [("native-country", ["native-country"]), ("all_except_race", [c for c in X_train.columns if c != "race"])]:
    sc = cross_val_score(hgb(), X_train[cols], white, cv=cv5, scoring="roc_auc")
    prox[f"race_white_from_{name}"] = round(float(sc.mean()), 4)
S["sensitive_attr_recoverability_auc"] = prox
print("proxies", prox)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
pr = S["single_feature_probe_hgb_cv5"]
ks = list(pr)[::-1]
axes[0].barh(ks, [pr[k]["mean"] for k in ks], xerr=[pr[k]["std"] for k in ks], color="tab:blue")
for i, k in enumerate(ks):
    axes[0].text(pr[k]["mean"] + 0.005, i, f"{pr[k]['mean']:.3f}", va="center", fontsize=7)
axes[0].axvline(0.85, c="orange", ls="--", label="auditor warn 0.85"); axes[0].axvline(0.95, c="red", ls="--", label="fail 0.95")
axes[0].set_xlim(0.45, 1.0); axes[0].set_xlabel("5-fold CV ROC-AUC, one feature only (HGB pipeline)")
axes[0].set_title("Single-feature leakage smell test"); axes[0].legend(fontsize=7, loc="lower right")
ab = S["ablation_cv5"]
names = list(sets)
xx = np.arange(len(names))
for off, m, col in [(-0.2, "hgb", "tab:green"), (0.2, "logreg", "tab:gray")]:
    vals = [ab[f"{m}|{n}"]["roc_auc"] for n in names]
    axes[1].bar(xx + off, vals, width=0.4, color=col, label=m)
    for i, v in enumerate(vals):
        axes[1].text(xx[i] + off, v + 0.002, f"{v:.3f}", ha="center", fontsize=6, rotation=90)
axes[1].set_xticks(xx); axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=7)
axes[1].set_ylim(0.8, 0.95); axes[1].set_ylabel("5-fold CV ROC-AUC"); axes[1].legend(fontsize=7)
axes[1].set_title("Feature-set ablations (exploratory)")
fig.suptitle("Fig 9. Leakage smell test and ablations: capital-*, fnlwgt, education, sensitive attributes")
fig.savefig(FIG / "fig09_probe_ablation.png"); plt.close(fig)

# ---------------------------------------------------------------- fairness base rates
fair = {"sex": tbl_to_dict(rates["sex"]), "race": tbl_to_dict(rates["race"]),
        "sex_x_race": tbl_to_dict(rate_table(D["sex"] + " | " + D["race"]))}
S["fairness_base_rates"] = fair
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
for ax, key in zip(axes[:2], ["sex", "race"]):
    t = rates[key].sort_values("rate")
    err = np.array([[r - ci[0], ci[1] - r] for r, ci in zip(t["rate"], t["ci"])]).T
    ax.barh(t.index.astype(str), t["rate"], xerr=err, capsize=3, color="tab:blue")
    for i, (r_, n) in enumerate(zip(t["rate"], t["n"])):
        ax.text(r_ + 0.02, i, f"{r_:.3f} (n={n})", va="center", fontsize=7)
    ax.axvline(BASE, ls="--", c="k", lw=0.8); ax.set_xlim(0, 0.6); ax.set_xlabel("P(>50K), 95% CI"); ax.set_title(f"Base rate by {key}")
ct = rel_sex.loc[:, ["Female", "Male"]]
im = axes[2].imshow(np.log10(ct.values + 1), cmap="Blues")
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        axes[2].text(j, i, f"{ct.values[i, j]}", ha="center", va="center", fontsize=8)
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["Female", "Male"]); axes[2].set_yticks(range(len(ct))); axes[2].set_yticklabels(ct.index)
axes[2].set_xlabel("sex"); axes[2].set_ylabel("relationship")
axes[2].set_title(f"relationship x sex counts (sex recoverable: AUC {prox['sex_from_relationship']:.3f})")
fig.suptitle("Fig 10. Fairness context: base rates by sex and race (with counts) and the relationship proxy for sex")
fig.savefig(FIG / "fig10_fairness_proxies.png"); plt.close(fig)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


(RUN_DIR / "eda_summary.json").write_text(json.dumps(S, indent=1, default=_default))
print(json.dumps({k: S[k] for k in ["n_train", "base_rate", "missingness", "mutual_info", "single_feature_probe_max",
                                     "ablation_cv5", "sensitive_attr_recoverability_auc", "capital_and_caps"]}, indent=1, default=_default)[:12000])
