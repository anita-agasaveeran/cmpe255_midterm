"""Stage 2: EDA on the Titanic TRAINING split only.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/titanic/02_eda.py

Nothing computed here is saved for modeling. All derived columns below exist only to
describe the data; the feature-engineer re-creates any transform inside the sklearn Pipeline.
Outputs: figures/fig01..fig09 PNGs and eda_summary.json (every number quoted in eda.md).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer

from dsagents import build_preprocessor, load_dataset, load_train, stratified_cv

SEED = 42
RUN_DIR = Path("runs/titanic")
FIG = RUN_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9, "figure.constrained_layout.use": True})

X, y, meta = load_dataset("titanic")
X_train, y_train = load_train(X, y, RUN_DIR)  # training rows only from here on
del X, y
y_train = y_train.astype(int)
N = len(X_train)
BASE = float(y_train.mean())
S: dict = {"n_train": N, "base_rate": BASE, "n_pos": int(y_train.sum())}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)


def rate_table(s: pd.Series) -> pd.DataFrame:
    g = pd.DataFrame({"lvl": s.astype("object").fillna("<missing>").astype(str), "y": y_train.values})
    t = g.groupby("lvl")["y"].agg(n="size", pos="sum").reset_index()
    t["rate"] = t["pos"] / t["n"]
    ci = [wilson(int(k), int(n)) for k, n in zip(t["pos"], t["n"])]
    t["ci_lo"] = [c[0] for c in ci]
    t["ci_hi"] = [c[1] for c in ci]
    t["small_n"] = t["n"] < 30
    return t.sort_values("n", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- describe-only derived columns
D = X_train.copy()
D["title_raw"] = D["name"].astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master", "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
D["title"] = D["title_raw"].map(TITLE_MAP).fillna("Rare")
D["has_cabin"] = D["cabin"].notna().astype(int)
D["deck"] = D["cabin"].map(lambda c: c[0] if isinstance(c, str) and c else np.nan)
D["family_size"] = D["sibsp"] + D["parch"] + 1
D["family_bucket"] = pd.cut(D["family_size"], [0, 1, 4, 20], labels=["1 (alone)", "2-4", "5+"]).astype(str)
D["age_missing"] = D["age"].isna().astype(int)
D["home_dest_missing"] = D["home.dest"].isna().astype(int)
# Ticket group size counted on TRAINING rows only (EDA description; in modeling this must be fit per fold)
D["ticket_count"] = D["ticket"].map(D["ticket"].value_counts())
D["fare_per_person"] = D["fare"] / D["ticket_count"]
D["log_fare"] = np.log1p(D["fare"])
D["ticket_prefix"] = D["ticket"].astype(str).str.replace(r"[\./ ]", "", regex=True).str.extract(r"^([A-Za-z]+)", expand=False).fillna("NUM")
D["age_band"] = pd.cut(D["age"], [0, 12, 18, 30, 45, 60, 100], labels=["0-12", "13-18", "19-30", "31-45", "46-60", "61+"]).astype(str).replace("nan", np.nan)

NUM = ["age", "fare", "sibsp", "parch"]

# ---------------------------------------------------------------- 1. univariate
num_stats = {}
for c in NUM + ["family_size", "log_fare", "fare_per_person"]:
    v = D[c].dropna()
    num_stats[c] = {
        "n_nonmissing": int(v.size), "mean": float(v.mean()), "median": float(v.median()),
        "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
        "skew": float(v.skew()), "kurtosis": float(v.kurt()),
    }
S["numeric_stats"] = num_stats
S["fare_zero_count"] = int((D["fare"] == 0).sum())
S["age_fractional_lt1"] = int((D["age"] < 1).sum())
S["age_estimated_x5"] = int(((D["age"] % 1) == 0.5).sum())

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, c, bins in zip(ax.flat, ["age", "fare", "log_fare", "sibsp", "parch", "family_size"], [40, 50, 40, None, None, None]):
    v = D[c].dropna()
    if bins is None:
        vc = v.value_counts().sort_index()
        a.bar(vc.index.astype(int).astype(str), vc.values, color="steelblue")
    else:
        a.hist(v, bins=bins, color="steelblue", edgecolor="white")
    a.set_title(f"{c}  (n={v.size}, skew={v.skew():.2f})")
    a.set_xlabel(c)
    a.set_ylabel("passengers")
fig.suptitle("Fig 1. Numeric distributions (training split, n=%d)" % N)
fig.savefig(FIG / "fig01_numeric_distributions.png")
plt.close(fig)

CATS = ["sex", "pclass", "embarked", "title", "deck", "family_bucket"]
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
cat_counts = {}
for a, c in zip(ax.flat, CATS):
    vc = D[c].astype("object").fillna("<missing>").astype(str).value_counts()
    cat_counts[c] = vc.to_dict()
    a.barh(vc.index[::-1], vc.values[::-1], color="slategray")
    for i, v in enumerate(vc.values[::-1]):
        a.text(v, i, f" {v}", va="center", fontsize=8)
    a.set_title(c)
    a.set_xlabel("passengers")
    a.set_ylabel(c)
fig.suptitle("Fig 2. Categorical level counts, sorted (training split)")
fig.savefig(FIG / "fig02_categorical_counts.png")
plt.close(fig)
S["categorical_counts"] = cat_counts
S["title_raw_counts"] = D["title_raw"].value_counts().to_dict()

# ---------------------------------------------------------------- 2. missingness
miss = {}
for c in X_train.columns:
    m = X_train[c].isna()
    if m.sum() == 0:
        continue
    r_m = float(y_train[m].mean())
    r_p = float(y_train[~m].mean()) if (~m).sum() else np.nan
    miss[c] = {"n_missing": int(m.sum()), "frac_missing": float(m.mean()),
               "rate_if_missing": r_m, "rate_if_present": r_p,
               "ci_missing": wilson(int(y_train[m].sum()), int(m.sum())),
               "ci_present": wilson(int(y_train[~m].sum()), int((~m).sum()))}
S["missingness"] = miss
# Is missingness confounded with class?
S["missing_by_pclass"] = {
    c: D.groupby("pclass")[c].apply(lambda s: float(s.isna().mean())).to_dict() for c in ["cabin", "age", "home.dest"]
}
# Within-class effect of cabin / home.dest missingness
within = {}
for c in ["cabin", "age", "home.dest"]:
    within[c] = {}
    for p, g in D.groupby("pclass"):
        m = g[c].isna()
        yy = y_train.loc[g.index]
        within[c][str(int(p))] = {"n_missing": int(m.sum()), "rate_missing": float(yy[m].mean()) if m.sum() else None,
                                  "n_present": int((~m).sum()), "rate_present": float(yy[~m].mean()) if (~m).sum() else None}
S["missing_within_pclass"] = within

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
cols = sorted(miss, key=lambda c: -miss[c]["frac_missing"])
ax[0].bar(cols, [100 * miss[c]["frac_missing"] for c in cols], color="indianred")
for i, c in enumerate(cols):
    ax[0].text(i, 100 * miss[c]["frac_missing"], f"{miss[c]['n_missing']}", ha="center", va="bottom")
ax[0].set_ylabel("% missing")
ax[0].set_xlabel("column")
ax[0].set_title("Missing share by column (label = count)")
w = 0.38
xs = np.arange(len(cols))
for off, key, ck, lab, colr in [(-w / 2, "rate_if_missing", "ci_missing", "value missing", "indianred"),
                                (w / 2, "rate_if_present", "ci_present", "value present", "seagreen")]:
    vals = [miss[c][key] for c in cols]
    err = np.array([[miss[c][key] - miss[c][ck][0], miss[c][ck][1] - miss[c][key]] for c in cols]).T
    ax[1].bar(xs + off, vals, w, yerr=err, capsize=3, label=lab, color=colr)
ax[1].axhline(BASE, ls="--", c="k", lw=1, label=f"base rate {BASE:.3f}")
ax[1].set_xticks(xs, cols)
ax[1].set_ylabel("survival rate (95% Wilson CI)")
ax[1].set_xlabel("column")
ax[1].set_title("Survival when the value is missing vs present")
ax[1].legend(fontsize=8)
fig.suptitle("Fig 3. Missingness and its relation to the target")
fig.savefig(FIG / "fig03_missingness.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. target relationships
RATE_FEATS = ["sex", "pclass", "embarked", "title", "deck", "has_cabin", "family_bucket", "age_band", "home_dest_missing"]
rates = {c: rate_table(D[c]) for c in RATE_FEATS + ["sibsp", "parch", "family_size", "ticket_prefix"]}
S["rates"] = {c: t.to_dict(orient="records") for c, t in rates.items()}

fig, ax = plt.subplots(3, 3, figsize=(14, 11))
for a, c in zip(ax.flat, RATE_FEATS):
    t = rates[c].sort_values("rate")
    err = np.array([t["rate"] - t["ci_lo"], t["ci_hi"] - t["rate"]])
    colors = ["lightgray" if s else "teal" for s in t["small_n"]]
    a.barh(t["lvl"], t["rate"], xerr=err, color=colors, capsize=2)
    for i, (r, n) in enumerate(zip(t["rate"], t["n"])):
        a.text(0.01, i, f"n={n}", va="center", fontsize=7, color="white" if n >= 30 else "black")
    a.axvline(BASE, ls="--", c="k", lw=1)
    a.set_xlim(0, 1)
    a.set_title(c)
    a.set_xlabel("survival rate (95% CI)")
    a.set_ylabel(c)
fig.suptitle("Fig 4. Survival rate by level (gray = n<30, interpret with caution; dashed = base rate %.3f)" % BASE)
fig.savefig(FIG / "fig04_survival_by_category.png")
plt.close(fig)

# Numeric distributions split by class
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
by_class = {}
for a, c in zip(ax.flat, ["age", "log_fare", "fare_per_person", "family_size"]):
    for lab, colr in [(0, "firebrick"), (1, "seagreen")]:
        v = D.loc[y_train == lab, c].dropna()
        a.hist(v, bins=30, alpha=0.55, density=True, color=colr, label=f"survived={lab} (n={v.size}, median={v.median():.2f})")
    a.set_title(c)
    a.set_xlabel(c)
    a.set_ylabel("density")
    a.legend(fontsize=8)
for c in ["age", "fare", "log_fare", "fare_per_person", "family_size", "sibsp", "parch"]:
    v0 = D.loc[y_train == 0, c].dropna()
    v1 = D.loc[y_train == 1, c].dropna()
    pooled = np.sqrt(((v0.size - 1) * v0.var() + (v1.size - 1) * v1.var()) / (v0.size + v1.size - 2))
    by_class[c] = {"median_died": float(v0.median()), "median_survived": float(v1.median()),
                   "mean_died": float(v0.mean()), "mean_survived": float(v1.mean()),
                   "cohens_d": float((v1.mean() - v0.mean()) / pooled)}
fig.suptitle("Fig 5. Numeric distributions by outcome (training split)")
fig.savefig(FIG / "fig05_numeric_by_class.png")
plt.close(fig)
S["numeric_by_class"] = by_class

# Interactions: sex x pclass, and age band x sex (children-first)
inter = D.assign(y=y_train.values).groupby(["pclass", "sex"])["y"].agg(n="size", rate="mean").reset_index()
S["sex_x_pclass"] = inter.to_dict(orient="records")
inter2 = D.assign(y=y_train.values).dropna(subset=["age"]).groupby(["age_band", "sex"], observed=True)["y"].agg(n="size", rate="mean").reset_index()
S["ageband_x_sex"] = inter2.to_dict(orient="records")
inter3 = D.assign(y=y_train.values).groupby(["title", "pclass"])["y"].agg(n="size", rate="mean").reset_index()
S["title_x_pclass"] = inter3.to_dict(orient="records")
inter4 = D.assign(y=y_train.values).groupby(["embarked", "pclass"])["y"].agg(n="size", rate="mean").reset_index()
S["embarked_x_pclass"] = inter4.to_dict(orient="records")
S["embarked_pclass_mix"] = pd.crosstab(D["embarked"], D["pclass"], normalize="index").round(3).to_dict(orient="index")
inter5 = D.assign(y=y_train.values).assign(child=lambda d: (d["age"] <= 12).astype(int)).dropna(subset=["age"]).groupby(["child", "sex"])["y"].agg(n="size", rate="mean").reset_index()
S["child_x_sex"] = inter5.to_dict(orient="records")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, df, xcol, order in [(ax[0], inter, "pclass", [1.0, 2.0, 3.0]), (ax[1], inter2, "age_band", ["0-12", "13-18", "19-30", "31-45", "46-60", "61+"])]:
    for i, (sx, colr) in enumerate([("female", "orchid"), ("male", "royalblue")]):
        sub = df[df["sex"] == sx].set_index(xcol).reindex(order)
        xs = np.arange(len(order)) + (i - 0.5) * 0.38
        a.bar(xs, sub["rate"], 0.38, color=colr, label=sx)
        for xx, r, n in zip(xs, sub["rate"], sub["n"]):
            if pd.notna(n):
                a.text(xx, r + 0.01, f"n={int(n)}", ha="center", fontsize=7, color="red" if n < 30 else "black")
    a.set_xticks(np.arange(len(order)), [str(int(o)) if isinstance(o, float) else o for o in order])
    a.set_ylim(0, 1.08)
    a.axhline(BASE, ls="--", c="k", lw=1)
    a.set_xlabel(xcol)
    a.set_ylabel("survival rate")
    a.legend()
ax[0].set_title("sex x pclass")
ax[1].set_title("age band x sex (age known only; red n = n<30)")
fig.suptitle("Fig 6. Interactions: sex dominates, but its effect depends on class and age")
fig.savefig(FIG / "fig06_interactions.png")
plt.close(fig)

# Mutual information (training split only). EDA-only encoding: ordinal codes for categoricals with
# missing as its own level, numeric NaNs filled with -1 (plus explicit missing indicators).
MI_COLS_DISC = ["sex", "pclass", "embarked", "title", "deck", "has_cabin", "sibsp", "parch", "family_size",
                "age_missing", "home_dest_missing", "ticket_count", "ticket_prefix"]
MI_COLS_CONT = ["age", "fare", "fare_per_person"]
M = pd.DataFrame(index=D.index)
for c in MI_COLS_DISC:
    s = D[c]
    M[c] = pd.factorize(s.astype("object").fillna("<missing>").astype(str))[0] if not pd.api.types.is_numeric_dtype(s) else s.fillna(-1)
for c in MI_COLS_CONT:
    M[c] = D[c].fillna(-1)
disc_mask = [c in MI_COLS_DISC for c in M.columns]
mi_runs = np.array([mutual_info_classif(M, y_train, discrete_features=disc_mask, random_state=s) for s in range(SEED, SEED + 5)])
mi = pd.Series(mi_runs.mean(0), index=M.columns).sort_values(ascending=False)
mi_sd = pd.Series(mi_runs.std(0), index=M.columns)
S["mutual_info"] = {c: {"mi": float(mi[c]), "sd_over_5_seeds": float(mi_sd[c])} for c in mi.index}
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(mi.index[::-1], mi.values[::-1], xerr=mi_sd[mi.index[::-1]].values, color="darkcyan")
ax.set_xlabel("mutual information with survived (nats, mean of 5 seeds)")
ax.set_ylabel("feature (EDA-only encoding)")
ax.set_title("Fig 7. Mutual-information ranking (training split only)")
fig.savefig(FIG / "fig07_mutual_info.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. correlation / redundancy
CORR_COLS = ["pclass", "age", "sibsp", "parch", "fare", "log_fare", "fare_per_person", "family_size", "ticket_count",
             "has_cabin", "age_missing", "home_dest_missing"]
C = D[CORR_COLS].assign(sex_male=(D["sex"] == "male").astype(int), survived=y_train.values).corr(method="spearman")
S["spearman_corr"] = C.round(3).to_dict()
pairs = []
cols = list(C.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        pairs.append((cols[i], cols[j], float(C.iloc[i, j])))
S["top_corr_pairs"] = sorted(pairs, key=lambda t: -abs(t[2]))[:12]
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, label="Spearman rho")
ax.set_xlabel("feature")
ax.set_ylabel("feature")
ax.set_title("Fig 8. Spearman correlation (numeric + flags, training split)")
fig.savefig(FIG / "fig08_correlation.png")
plt.close(fig)

# ---------------------------------------------------------------- 5. outliers
out = {}
for c in NUM:
    v = D[c].dropna()
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (v - v.mean()) / v.std()
    mask = (v < lo) | (v > hi)
    out[c] = {"q1": float(q1), "q3": float(q3), "iqr_lo": float(lo), "iqr_hi": float(hi),
              "n_iqr": int(mask.sum()), "n_z_gt3": int((z.abs() > 3).sum()),
              "rate_iqr_outliers": float(y_train.loc[mask[mask].index].mean()) if mask.sum() else None}
lv = D["log_fare"].dropna()
q1, q3 = lv.quantile([0.25, 0.75])
out["log_fare"] = {"n_iqr": int(((lv < q1 - 1.5 * (q3 - q1)) | (lv > q3 + 1.5 * (q3 - q1))).sum()),
                   "n_z_gt3": int((((lv - lv.mean()) / lv.std()).abs() > 3).sum())}
S["outliers"] = out
S["fare_top"] = D.nlargest(6, "fare")[["pclass", "fare", "ticket", "ticket_count", "fare_per_person"]].to_dict(orient="records")
S["fare_zero_rows"] = D.loc[D["fare"] == 0, ["pclass", "ticket", "age"]].assign(y=y_train[D["fare"] == 0]).to_dict(orient="records")
S["large_families"] = rate_table(D["family_size"]).query("lvl in ['5.0','6.0','7.0','8.0','11.0']").to_dict(orient="records")

# ---------------------------------------------------------------- 6. leakage smell test
# Single-feature 5-fold CV ROC-AUC on the training split. Each probe is a full Pipeline so
# nothing is learned outside the fold. High-cardinality strings use TargetEncoder (internally
# cross-fitted) to give them the best possible chance of looking leaky.
cv = stratified_cv(seed=SEED)
probe = {}
RAW = list(X_train.columns)
EXTRA = ["title", "has_cabin", "deck", "family_size", "ticket_count", "fare_per_person", "ticket_prefix"]
for c in RAW + EXTRA:
    Xi = D[[c]].copy()
    numeric = pd.api.types.is_numeric_dtype(Xi[c])
    scores = {}
    if numeric:
        for name, est in [("logreg", LogisticRegression(max_iter=1000)), ("tree_d4", DecisionTreeClassifier(max_depth=4, random_state=SEED))]:
            pipe = Pipeline([("pre", build_preprocessor()), ("m", est)])
            scores[name] = float(cross_val_score(pipe, Xi, y_train, cv=cv, scoring="roc_auc").mean())
    else:
        Xi[c] = Xi[c].astype("object").fillna("__missing__").astype(str)
        pipe = Pipeline([("pre", build_preprocessor()), ("m", LogisticRegression(max_iter=1000))])
        scores["onehot_logreg"] = float(cross_val_score(pipe, Xi, y_train, cv=cv, scoring="roc_auc").mean())
        pipe = Pipeline([("te", TargetEncoder(target_type="binary", cv=stratified_cv(seed=SEED))), ("m", LogisticRegression(max_iter=1000))])
        scores["target_enc"] = float(cross_val_score(pipe, Xi, y_train, cv=cv, scoring="roc_auc").mean())
    probe[c] = {"best_cv_auc": max(scores.values()), **scores, "n_unique": int(D[c].nunique())}
probe = dict(sorted(probe.items(), key=lambda kv: -kv[1]["best_cv_auc"]))
S["single_feature_probe"] = probe
S["leak_suspects_auc_ge_0.90"] = [c for c, v in probe.items() if v["best_cv_auc"] >= 0.90]

fig, ax = plt.subplots(figsize=(8, 6))
names = list(probe)[::-1]
vals = [probe[n]["best_cv_auc"] for n in names]
ax.barh(names, vals, color=["crimson" if v >= 0.9 else "gray" if v < 0.6 else "steelblue" for v in vals])
ax.axvline(0.5, c="k", lw=1)
ax.axvline(0.9, c="crimson", ls="--", lw=1, label="leak-suspect line (0.90)")
for i, v in enumerate(vals):
    ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("5-fold CV ROC-AUC using this single feature (training split)")
ax.set_ylabel("feature")
ax.set_title("Fig 9. Leakage smell test: single-feature CV AUC")
ax.legend(loc="lower right")
fig.savefig(FIG / "fig09_single_feature_auc.png")
plt.close(fig)

# home.dest specific check: how many training destinations are shared across survivors/non-survivors?
hd = D.assign(y=y_train.values).dropna(subset=["home.dest"]).groupby("home.dest")["y"].agg(n="size", rate="mean")
S["home_dest_groups"] = {"n_levels": int(len(hd)), "n_levels_size1": int((hd["n"] == 1).sum()),
                        "n_levels_size_ge2": int((hd["n"] >= 2).sum()),
                        "share_pure_groups_size_ge2": float(((hd["rate"].isin([0, 1])) & (hd["n"] >= 2)).sum() / max((hd["n"] >= 2).sum(), 1))}
tk = D.assign(y=y_train.values).groupby("ticket")["y"].agg(n="size", rate="mean")
S["ticket_groups"] = {"n_levels": int(len(tk)), "n_size_ge2": int((tk["n"] >= 2).sum()),
                     "rows_in_shared_tickets": int(tk.loc[tk["n"] >= 2, "n"].sum()),
                     "share_pure_groups_size_ge2": float(((tk["rate"].isin([0, 1])) & (tk["n"] >= 2)).sum() / max((tk["n"] >= 2).sum(), 1))}

with open(RUN_DIR / "eda_summary.json", "w") as f:
    json.dump(S, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: S[k] for k in ["n_train", "base_rate", "missingness", "mutual_info", "single_feature_probe",
                                    "leak_suspects_auc_ge_0.90", "outliers", "numeric_by_class", "top_corr_pairs",
                                    "home_dest_groups", "ticket_groups", "fare_zero_count", "age_fractional_lt1",
                                    "age_estimated_x5", "missing_by_pclass", "missing_within_pclass", "embarked_x_pclass", "embarked_pclass_mix", "title_x_pclass", "child_x_sex"]},
                 indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
