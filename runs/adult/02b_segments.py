"""Stage 2b: segmentation and outlier analysis on the Adult TRAINING split only.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/adult/02b_segments.py

Descriptive only. The target is never an input to clustering or outlier detection; it is used only afterwards
to describe each segment. No rows are dropped and nothing is saved for modeling.
Subsampling: PCA and IsolationForest use all 39,032 training rows. k-means sweep, silhouette, Ward, GMM and LOF
use a stratified 6,000-row subsample of the training split (seed 42) to keep runtime reasonable.
Outputs: figures/fig11..fig14 PNGs and segments_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from dsagents import build_preprocessor, load_dataset, load_train

SEED = 42
N_SUB = 6000
OUT_FRAC = 0.02
RUN_DIR = Path("runs/adult")
FIG = RUN_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 8, "figure.constrained_layout.use": True})

X, y, _ = load_dataset("adult")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
X_train = X_train.reset_index(drop=True)
y_train = y_train.astype(int).reset_index(drop=True)
BASE = float(y_train.mean())
NUM = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
S: dict = {"n_train": len(X_train), "base_rate": BASE, "n_subsample": N_SUB, "outlier_flag_fraction": OUT_FRAC}


# ---------------------------------------------------------------- 1. preprocess + PCA
def _prep_cols(df):
    # Stateless: drop the sampling weight and the duplicate education string; log1p the zero-inflated capital columns
    # so the 99,999 top-code does not dominate Euclidean distances.
    df = df.drop(columns=[c for c in ("fnlwgt", "education") if c in df.columns]).copy()
    for c in ("capital-gain", "capital-loss"):
        df[c] = np.log1p(df[c].astype(float))
    return df


prep = Pipeline([("cols", FunctionTransformer(_prep_cols)), ("preprocess", build_preprocessor())])
Z = prep.fit_transform(X_train)
feat_names = [n.split("__", 1)[1] for n in prep.named_steps["preprocess"].get_feature_names_out()]
S["n_features_after_preprocess"] = Z.shape[1]
S["preprocess_note"] = ("fnlwgt and education dropped, log1p on capital-*, then dsagents build_preprocessor() "
                        "(median impute + StandardScaler on numerics, '__missing__' + one-hot max 20 levels on categoricals), fit on the training split.")

pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
S["pca"] = {"evr_first10": evr[:10].round(4).tolist(), "cum_first10": cum[:10].round(4).tolist(),
            "n_for_80pct": int(np.searchsorted(cum, 0.80) + 1), "n_for_90pct": int(np.searchsorted(cum, 0.90) + 1)}
P = pca.transform(Z)
load = pd.DataFrame(pca.components_[:2].T, index=feat_names, columns=["PC1", "PC2"])
S["pca_top_loadings"] = {pc: [f"{n} ({load.loc[n, pc]:+.2f})" for n in load[pc].abs().sort_values(ascending=False).head(6).index]
                         for pc in ["PC1", "PC2"]}
# how well do the first 2 PCs separate the classes (descriptive): rank AUC of each PC
from sklearn.metrics import roc_auc_score  # noqa: E402
S["pc_class_auc"] = {f"PC{i+1}": round(float(max(roc_auc_score(y_train, P[:, i]), 1 - roc_auc_score(y_train, P[:, i]))), 4) for i in range(3)}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].bar(range(1, 21), evr[:20], color="tab:blue", label="per component")
axes[0].plot(range(1, 21), cum[:20], "o-", c="tab:red", label="cumulative")
axes[0].axhline(0.8, ls="--", c="gray", lw=0.8)
axes[0].set_xlabel("principal component"); axes[0].set_ylabel("explained variance ratio")
axes[0].set_title(f"Explained variance (80% at {S['pca']['n_for_80pct']} PCs, 90% at {S['pca']['n_for_90pct']} of {Z.shape[1]})")
axes[0].legend()
rng = np.random.default_rng(SEED)
show = rng.choice(len(P), 8000, replace=False)
for cls, col, lab in [(0, "tab:blue", "<=50K"), (1, "tab:red", ">50K")]:
    m = show[y_train.values[show] == cls]
    axes[1].scatter(P[m, 0], P[m, 1], s=3, alpha=0.35, c=col, label=lab)
axes[1].set_xlabel(f"PC1 ({evr[0]:.1%})"); axes[1].set_ylabel(f"PC2 ({evr[1]:.1%})")
axes[1].set_title("PC1 vs PC2 coloured by class (8,000 random training rows shown)"); axes[1].legend(markerscale=4)
fig.suptitle("Fig 11. PCA of the preprocessed training split")
fig.savefig(FIG / "fig11_pca.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. k-means sweep on a stratified subsample
sub_idx, _ = train_test_split(np.arange(len(y_train)), train_size=N_SUB, stratify=y_train, random_state=SEED)
sub_idx = np.sort(sub_idx)
Zs, ys, Xs = Z[sub_idx], y_train.values[sub_idx], X_train.iloc[sub_idx].reset_index(drop=True)
S["subsample_base_rate"] = round(float(ys.mean()), 4)
sweep = {}
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Zs)
    sweep[k] = {"inertia": round(float(km.inertia_), 1), "silhouette": round(float(silhouette_score(Zs, km.labels_, random_state=SEED)), 4)}
    print("kmeans", k, sweep[k])
S["kmeans_sweep"] = sweep
best_sil_k = max(sweep, key=lambda k: sweep[k]["silhouette"])
S["kmeans_best_silhouette_k"] = int(best_sil_k)

# GMM on the first 10 PCs (full covariance on raw one-hot columns is degenerate), select by BIC
P10s = P[sub_idx, :10]
bic = {}
for k in range(1, 11):
    g = GaussianMixture(n_components=k, covariance_type="full", random_state=SEED, n_init=2).fit(P10s)
    bic[k] = round(float(g.bic(P10s)), 1)
S["gmm_bic_pc10"] = bic
S["gmm_best_k"] = int(min(bic, key=bic.get))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ks = list(sweep)
axes[0].plot(ks, [sweep[k]["inertia"] for k in ks], "o-"); axes[0].set_xlabel("k"); axes[0].set_ylabel("inertia (within-cluster SS)")
axes[0].set_title("k-means elbow")
axes[1].plot(ks, [sweep[k]["silhouette"] for k in ks], "o-", c="tab:green"); axes[1].set_xlabel("k"); axes[1].set_ylabel("silhouette")
axes[1].set_title(f"k-means silhouette (best k={best_sil_k})")
axes[2].plot(list(bic), list(bic.values()), "o-", c="tab:purple"); axes[2].set_xlabel("components"); axes[2].set_ylabel("BIC (lower is better)")
axes[2].set_title(f"GMM on first 10 PCs (best k={S['gmm_best_k']})")
fig.suptitle(f"Fig 12. Cluster-count selection on a stratified {N_SUB:,}-row training subsample")
fig.savefig(FIG / "fig12_kmeans_sweep.png"); plt.close(fig)

# ---------------------------------------------------------------- cluster profiles
# k=2 has the best silhouette but only separates capital-gain>0 from the rest; k=5 (second local silhouette maximum)
# is profiled as well because it is more informative. Both are reported.
NUMP = NUM


def profile(labels, K):
    rows = {}
    for c in range(K):
        m = labels == c
        sub = Xs[m]
        rows[str(c)] = {
            "n": int(m.sum()), "pos_rate": round(float(ys[m].mean()), 4),
            **{f"mean_{f}": round(float(sub[f].mean()), 2) for f in NUMP},
            "share_married_civ": round(float(sub["marital-status"].eq("Married-civ-spouse").mean()), 3),
            "share_never_married": round(float(sub["marital-status"].eq("Never-married").mean()), 3),
            "share_male": round(float(sub["sex"].eq("Male").mean()), 3),
            "share_cg_pos": round(float((sub["capital-gain"] > 0).mean()), 3),
            "share_cl_pos": round(float((sub["capital-loss"] > 0).mean()), 3),
            "share_workclass_missing": round(float(sub["workclass"].isna().mean()), 3),
            "top_relationship": str(sub["relationship"].mode().iat[0]),
            "top_occupation": str(sub["occupation"].fillna("__missing__").mode().iat[0]),
        }
    return rows


S["cluster_results"] = {}
for K in sorted({int(best_sil_k), 5}):
    lab = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Zs).labels_
    ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(Zs).labels_
    gmmK = GaussianMixture(n_components=K, covariance_type="full", random_state=SEED, n_init=2).fit(P10s).predict(P10s)
    S["cluster_results"][str(K)] = {
        "ari_kmeans_vs_ward": round(float(adjusted_rand_score(lab, ward)), 4),
        "ari_kmeans_vs_gmm_pc10": round(float(adjusted_rand_score(lab, gmmK)), 4),
        "ari_kmeans_seed_stability": round(float(adjusted_rand_score(lab, KMeans(n_clusters=K, n_init=10, random_state=SEED + 1).fit(Zs).labels_)), 4),
        "silhouette_kmeans": sweep[K]["silhouette"],
        "silhouette_ward": round(float(silhouette_score(Zs, ward, random_state=SEED)), 4),
        "kmeans": profile(lab, K), "ward": profile(ward, K),
        "kmeans_vs_ward_crosstab": {str(i): {str(j): int(v) for j, v in r.items()} for i, r in pd.crosstab(lab, ward).iterrows()},
    }
K = 5
S["k_profiled_in_fig13"] = K
lab = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Zs).labels_
prof = {"kmeans": S["cluster_results"][str(K)]["kmeans"], "ward": S["cluster_results"][str(K)]["ward"]}
S["ari_kmeans_vs_ward"] = S["cluster_results"][str(K)]["ari_kmeans_vs_ward"]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
pk = pd.DataFrame(prof["kmeans"]).T
cols = ["pos_rate", "share_married_civ", "share_never_married", "share_male", "share_cg_pos", "share_cl_pos", "share_workclass_missing"]
numcols = [f"mean_{f}" for f in NUM]
zn = (pk[numcols].astype(float) - Xs[NUM].mean().values) / Xs[NUM].std().values
heat = pd.concat([pk[cols].astype(float), zn.rename(columns=lambda c: c.replace("mean_", "z_mean_"))], axis=1)
im = axes[0].imshow(heat.values.T, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
axes[0].set_yticks(range(heat.shape[1])); axes[0].set_yticklabels(heat.columns)
axes[0].set_xticks(range(K)); axes[0].set_xticklabels([f"c{c}\nn={pk.loc[str(c), 'n']}" for c in range(K)])
for i in range(K):
    for j in range(heat.shape[1]):
        axes[0].text(i, j, f"{heat.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
axes[0].set_xlabel("k-means cluster"); axes[0].set_title("Cluster profiles (shares; z-scored numeric means)")
fig.colorbar(im, ax=axes[0], shrink=0.8)
x = np.arange(K)
axes[1].bar(x - 0.2, [prof["kmeans"][str(c)]["pos_rate"] for c in range(K)], 0.4, label="k-means")
axes[1].bar(x + 0.2, [prof["ward"][str(c)]["pos_rate"] for c in range(K)], 0.4, label="Ward")
axes[1].axhline(ys.mean(), ls="--", c="k", lw=0.8, label="subsample base rate")
axes[1].set_xticks(x); axes[1].set_xlabel("cluster id (ids are not matched across methods)"); axes[1].set_ylabel("P(>50K)")
axes[1].set_title(f"Positive rate per cluster (described after clustering; ARI k-means vs Ward = {S['ari_kmeans_vs_ward']:.2f})")
axes[1].legend(fontsize=7)
Ps = P[sub_idx]
for c in range(K):
    m = lab == c
    axes[2].scatter(Ps[m, 0], Ps[m, 1], s=3, alpha=0.5, label=f"c{c}")
axes[2].set_xlabel("PC1"); axes[2].set_ylabel("PC2"); axes[2].set_title(f"k-means (k={K}) clusters in PC space"); axes[2].legend(markerscale=4, fontsize=7)
fig.suptitle(f"Fig 13. Segment profiles, stratified {N_SUB:,}-row training subsample")
fig.savefig(FIG / "fig13_clusters.png"); plt.close(fig)

# ---------------------------------------------------------------- 4. outliers: IQR, IsolationForest, LOF
iqr_flags = pd.DataFrame(index=X_train.index)
iqr_info = {}
for c in NUM + ["fnlwgt"]:
    s = X_train[c].astype(float)
    q1, q3 = s.quantile(.25), s.quantile(.75)
    i = q3 - q1
    f = (s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)
    iqr_flags[c] = f
    iqr_info[c] = {"n": int(f.sum()), "share": round(float(f.mean()), 4), "iqr": float(i)}
S["iqr_flags_full_train"] = iqr_info
# IQR is degenerate for zero-inflated capital-* (IQR=0 flags every non-zero) and for hours (IQR=5 around the 40h spike);
# use the "meaningful" IQR flags (age, education-num, fnlwgt) for overlap comparisons.
iqr_any_meaningful = iqr_flags[["age", "education-num"]].any(axis=1).values

iso = IsolationForest(n_estimators=300, contamination=OUT_FRAC, random_state=SEED).fit(Z)
iso_flag_full = iso.predict(Z) == -1
S["isoforest_full"] = {"n_flagged": int(iso_flag_full.sum()), "pos_rate_flagged": round(float(y_train[iso_flag_full].mean()), 4),
                       "pos_rate_unflagged": round(float(y_train[~iso_flag_full].mean()), 4)}
Xf = X_train[iso_flag_full]
S["isoforest_flagged_profile"] = {
    "share_cg_99999": round(float((Xf["capital-gain"] == 99999).mean()), 4),
    "share_cg_pos": round(float((Xf["capital-gain"] > 0).mean()), 4), "share_cl_pos": round(float((Xf["capital-loss"] > 0).mean()), 4),
    "share_hours_ge_80": round(float((Xf["hours-per-week"] >= 80).mean()), 4),
    "share_age_ge_75": round(float((Xf["age"] >= 75).mean()), 4),
    "share_workclass_missing": round(float(Xf["workclass"].isna().mean()), 4),
    "share_non_us": round(float((Xf["native-country"].fillna("?") != "United-States").mean()), 4),
    "share_race_non_white": round(float((Xf["race"] != "White").mean()), 4),
    "train_share_cg_pos": round(float((X_train["capital-gain"] > 0).mean()), 4),
    "train_share_cl_pos": round(float((X_train["capital-loss"] > 0).mean()), 4),
    "train_share_non_us": round(float((X_train["native-country"].fillna("?") != "United-States").mean()), 4),
    "train_share_race_non_white": round(float((X_train["race"] != "White").mean()), 4),
}
iso_flag = iso_flag_full[sub_idx]
iso_score = -iso.score_samples(Zs)
lof = LocalOutlierFactor(n_neighbors=35, contamination=OUT_FRAC)
lof_flag = lof.fit_predict(Zs) == -1
lof_score = -lof.negative_outlier_factor_
iqr_s = iqr_any_meaningful[sub_idx]


def jacc(a, b):
    return round(float((a & b).sum() / max((a | b).sum(), 1)), 4)


S["outlier_overlap_subsample"] = {
    "n_iso": int(iso_flag.sum()), "n_lof": int(lof_flag.sum()), "n_iqr_age_or_edu": int(iqr_s.sum()),
    "iso_and_lof": int((iso_flag & lof_flag).sum()), "jaccard_iso_lof": jacc(iso_flag, lof_flag),
    "iso_and_iqr": int((iso_flag & iqr_s).sum()), "lof_and_iqr": int((lof_flag & iqr_s).sum()),
    "all_three": int((iso_flag & lof_flag & iqr_s).sum()),
    "spearman_iso_lof_scores": round(float(pd.Series(iso_score).corr(pd.Series(lof_score), method="spearman")), 4),
    "pos_rate_iso": round(float(ys[iso_flag].mean()), 4) if iso_flag.any() else None,
    "pos_rate_lof": round(float(ys[lof_flag].mean()), 4) if lof_flag.any() else None,
}
Xl = Xs[lof_flag]
S["lof_flagged_profile"] = {
    "share_cg_pos": round(float((Xl["capital-gain"] > 0).mean()), 4), "share_cl_pos": round(float((Xl["capital-loss"] > 0).mean()), 4),
    "share_workclass_missing": round(float(Xl["workclass"].isna().mean()), 4),
    "share_rare_occupation": round(float(Xl["occupation"].isin(["Armed-Forces", "Priv-house-serv"]).mean()), 4),
    "share_rare_workclass": round(float(Xl["workclass"].isin(["Never-worked", "Without-pay"]).mean()), 4),
    "share_non_us": round(float((Xl["native-country"].fillna("?") != "United-States").mean()), 4),
    "share_race_non_white": round(float((Xl["race"] != "White").mean()), 4),
    "share_female": round(float((Xl["sex"] == "Female").mean()), 4),
    "median_age": float(Xl["age"].median()), "median_hours": float(Xl["hours-per-week"].median()),
    "share_hours_le20_or_ge60": round(float(((Xl["hours-per-week"] <= 20) | (Xl["hours-per-week"] >= 60)).mean()), 4),
    "share_edu_num_le6": round(float((Xl["education-num"] <= 6).mean()), 4),
    "share_marital_rare": round(float(Xl["marital-status"].isin(["Married-AF-spouse", "Married-spouse-absent", "Widowed", "Separated"]).mean()), 4),
    "top_relationship": {str(k): int(v) for k, v in Xl["relationship"].value_counts().head(4).items()},
    "top_occupation": {str(k): int(v) for k, v in Xl["occupation"].fillna("__missing__").value_counts().head(4).items()},
    "top_native_country": {str(k): int(v) for k, v in Xl["native-country"].fillna("__missing__").value_counts().head(5).items()},
}
# LOF diagnostic: exact duplicate points in the preprocessed space distort local densities.
dupmask = pd.DataFrame(np.round(Zs, 6)).duplicated(keep=False).values
S["lof_duplicate_diagnostic"] = {"share_subsample_rows_with_exact_twin": round(float(dupmask.mean()), 4),
                                 "share_lof_flagged_with_exact_twin": round(float(dupmask[lof_flag].mean()), 4),
                                 "share_iso_flagged_with_exact_twin": round(float(dupmask[iso_flag].mean()), 4)}
print(json.dumps(S["outlier_overlap_subsample"], indent=1))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(iso_score, bins=50, alpha=0.6, label="IsolationForest score", density=True)
axes[0].set_xlabel("IsolationForest anomaly score (higher = more anomalous)"); axes[0].set_ylabel("density")
axes[0].set_title(f"IsolationForest scores (top {OUT_FRAC:.0%} flagged)")
axes[1].scatter(iso_score, np.log(lof_score), s=3, alpha=0.3, c="gray")
both = iso_flag & lof_flag
axes[1].scatter(iso_score[iso_flag & ~lof_flag], np.log(lof_score[iso_flag & ~lof_flag]), s=6, c="tab:blue", label=f"IF only ({int((iso_flag & ~lof_flag).sum())})")
axes[1].scatter(iso_score[lof_flag & ~iso_flag], np.log(lof_score[lof_flag & ~iso_flag]), s=6, c="tab:orange", label=f"LOF only ({int((lof_flag & ~iso_flag).sum())})")
axes[1].scatter(iso_score[both], np.log(lof_score[both]), s=10, c="tab:red", label=f"both ({int(both.sum())})")
axes[1].set_xlabel("IsolationForest score"); axes[1].set_ylabel("log LOF score")
axes[1].set_title(f"IF vs LOF (Spearman {S['outlier_overlap_subsample']['spearman_iso_lof_scores']:.2f}, Jaccard {S['outlier_overlap_subsample']['jaccard_iso_lof']:.2f})")
axes[1].legend(fontsize=7, markerscale=2)
axes[2].scatter(Ps[:, 0], Ps[:, 1], s=2, c="lightgray", alpha=0.5)
axes[2].scatter(Ps[iso_flag, 0], Ps[iso_flag, 1], s=8, c="tab:blue", label="IsolationForest")
axes[2].scatter(Ps[lof_flag, 0], Ps[lof_flag, 1], s=8, c="tab:orange", marker="x", label="LOF")
axes[2].set_xlabel("PC1"); axes[2].set_ylabel("PC2"); axes[2].set_title("Flagged rows in PC space"); axes[2].legend(fontsize=7)
fig.suptitle(f"Fig 14. Outlier detectors compared on the {N_SUB:,}-row stratified subsample (no rows dropped)")
fig.savefig(FIG / "fig14_outliers.png"); plt.close(fig)

(RUN_DIR / "segments_summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps({k: S[k] for k in ["pca", "pca_top_loadings", "pc_class_auc", "kmeans_sweep", "gmm_bic_pc10", "k_profiled_in_fig13",
                                     "cluster_results", "isoforest_full", "isoforest_flagged_profile", "lof_flagged_profile", "lof_duplicate_diagnostic",
                                     "iqr_flags_full_train"]}, indent=1, default=str))
