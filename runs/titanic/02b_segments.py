"""Stage 2b: segmentation and outlier analysis on the Titanic TRAINING split only.

Run from the repo root:  PYTHONPATH=src .venv/bin/python runs/titanic/02b_segments.py

Descriptive only. The target is never an input to clustering or outlier detection; it is used
only afterwards to describe each segment. No rows are dropped and nothing is saved for modeling.
Outputs: figures/fig10..fig13 PNGs and segments_summary.json.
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
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline

from dsagents import TitanicFeatures, build_preprocessor, load_dataset, load_train

SEED = 42
RUN_DIR = Path("runs/titanic")
FIG = RUN_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9, "figure.constrained_layout.use": True})

X, y, _ = load_dataset("titanic")
X_train, y_train = load_train(X, y, RUN_DIR)
del X, y
y_train = y_train.astype(int).reset_index(drop=True)
X_train = X_train.reset_index(drop=True)
BASE = float(y_train.mean())
S: dict = {"n_train": len(X_train), "base_rate": BASE}

# ---------------------------------------------------------------- 1. preprocess + PCA
# Stateless TitanicFeatures (title, family_size, is_alone, deck; drops name/ticket/cabin/home.dest),
# then the shared build_preprocessor(), fit on the training split only.
prep = Pipeline([("features", TitanicFeatures()), ("preprocess", build_preprocessor())])
Z = prep.fit_transform(X_train)
feat_names = list(prep.named_steps["preprocess"].get_feature_names_out())
S["n_features_after_preprocess"] = Z.shape[1]
S["feature_names"] = feat_names

pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
S["pca"] = {"evr_first10": evr[:10].round(4).tolist(), "cum_first10": cum[:10].round(4).tolist(),
            "n_for_80pct": int(np.searchsorted(cum, 0.80) + 1), "n_for_90pct": int(np.searchsorted(cum, 0.90) + 1)}
P = pca.transform(Z)[:, :2]
load = pd.DataFrame(pca.components_[:2].T, index=feat_names, columns=["PC1", "PC2"])
S["pca_top_loadings"] = {pc: load[pc].abs().sort_values(ascending=False).head(6).index.map(lambda n: f"{n} ({load.loc[n, pc]:+.2f})").tolist()
                         for pc in ["PC1", "PC2"]}

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
k = np.arange(1, len(evr) + 1)
ax[0].bar(k, evr, color="steelblue", label="per component")
ax[0].plot(k, cum, "o-", c="darkorange", ms=3, label="cumulative")
ax[0].axhline(0.8, ls="--", c="gray", lw=1)
ax[0].set_xlabel("principal component")
ax[0].set_ylabel("explained variance ratio")
ax[0].set_title(f"Explained variance ({S['pca']['n_for_80pct']} PCs reach 80%)")
ax[0].legend()
for lab, colr in [(0, "firebrick"), (1, "seagreen")]:
    m = y_train.values == lab
    ax[1].scatter(P[m, 0], P[m, 1], s=9, alpha=0.5, c=colr, label=f"survived={lab} (n={m.sum()})")
ax[1].set_xlabel(f"PC1 ({evr[0]:.1%})")
ax[1].set_ylabel(f"PC2 ({evr[1]:.1%})")
ax[1].set_title("PC1 vs PC2 coloured by outcome (target not used in PCA)")
ax[1].legend()
fig.suptitle("Fig 10. PCA of the preprocessed training split")
fig.savefig(FIG / "fig10_pca.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. k-means sweep
ks = list(range(2, 11))
inertia, sil = [], []
labels_by_k = {}
for kk in ks:
    km = KMeans(n_clusters=kk, n_init=20, random_state=SEED).fit(Z)
    labels_by_k[kk] = km.labels_
    inertia.append(float(km.inertia_))
    sil.append(float(silhouette_score(Z, km.labels_, random_state=SEED)))
S["kmeans_sweep"] = [{"k": kk, "inertia": i, "silhouette": s} for kk, i, s in zip(ks, inertia, sil)]
best_k = ks[int(np.argmax(sil))]
S["kmeans_best_k_by_silhouette"] = best_k

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-")
ax[0].set_xlabel("k")
ax[0].set_ylabel("inertia (within-cluster SS)")
ax[0].set_title("Elbow curve")
ax[1].plot(ks, sil, "o-", c="darkorange")
ax[1].axvline(best_k, ls="--", c="gray")
ax[1].set_xlabel("k")
ax[1].set_ylabel("mean silhouette")
ax[1].set_title(f"Silhouette (best k={best_k})")
fig.suptitle("Fig 11. k-means sweep, k = 2..10 (training split)")
fig.savefig(FIG / "fig11_kmeans_sweep.png")
plt.close(fig)

# Profile clusters on interpretable raw / derived columns (described, not fed back).
F = TitanicFeatures().transform(X_train).reset_index(drop=True)
desc = pd.DataFrame({
    "pclass": F["pclass"], "male": (F["sex"] == "male").astype(int), "age": F["age"], "age_missing": F["age"].isna().astype(int),
    "fare": F["fare"], "family_size": F["family_size"], "has_cabin": X_train["cabin"].notna().astype(int),
    "emb_C": (F["embarked"] == "C").astype(int), "title_Master": (F["title"] == "Master").astype(int),
})


def profile(labels) -> pd.DataFrame:
    t = desc.assign(cluster=labels, survived=y_train.values).groupby("cluster").agg(
        n=("survived", "size"), pos_rate=("survived", "mean"), **{c: (c, "mean") for c in desc.columns})
    return t.sort_values("pos_rate")


profiles = {}
K_REPORT = sorted({best_k, 4, 6})
for kk in K_REPORT:
    profiles[f"kmeans_k{kk}"] = profile(labels_by_k[kk])

# ---------------------------------------------------------------- 3. non-centroid comparisons
bic = []
gmms = {}
for kk in range(1, 11):
    g = GaussianMixture(n_components=kk, covariance_type="diag", reg_covar=1e-3, n_init=3, random_state=SEED).fit(Z)
    gmms[kk] = g
    bic.append(float(g.bic(Z)))
best_g = int(np.argmin(bic)) + 1
S["gmm_bic"] = [{"k": kk, "bic": b} for kk, b in zip(range(1, 11), bic)]
S["gmm_best_k_by_bic"] = best_g
gmm_labels = gmms[best_g].predict(Z)
profiles[f"gmm_diag_k{best_g}"] = profile(gmm_labels)

ward = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(Z)
profiles[f"ward_k{best_k}"] = profile(ward)
S["agreement_ARI"] = {
    f"kmeans_k{best_k}_vs_ward_k{best_k}": float(adjusted_rand_score(labels_by_k[best_k], ward)),
    f"kmeans_k{best_k}_vs_gmm_k{best_g}": float(adjusted_rand_score(labels_by_k[best_k], gmm_labels)),
    f"ward_k{best_k}_vs_gmm_k{best_g}": float(adjusted_rand_score(ward, gmm_labels)),
}
if best_g in labels_by_k:
    S["agreement_ARI"][f"kmeans_k{best_g}_vs_gmm_k{best_g}"] = float(adjusted_rand_score(labels_by_k[best_g], gmm_labels))
S["silhouette_ward"] = float(silhouette_score(Z, ward, random_state=SEED))
S["silhouette_gmm"] = float(silhouette_score(Z, gmm_labels, random_state=SEED)) if best_g > 1 else None
S["cluster_profiles"] = {k_: v.round(3).reset_index().to_dict(orient="records") for k_, v in profiles.items()}

# Fig 12: GMM BIC + heatmap of the k-means profile at k=6 (more interpretable than best-silhouette k when small)
show = f"kmeans_k{6}"
pt = profiles[show]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2.2]})
ax[0].plot(range(1, 11), bic, "o-", c="purple")
ax[0].axvline(best_g, ls="--", c="gray")
ax[0].set_xlabel("number of components")
ax[0].set_ylabel("BIC (lower is better)")
ax[0].set_title(f"GMM (diag) model selection: best k={best_g}")
cols = ["pos_rate", "pclass", "male", "age", "age_missing", "fare", "family_size", "has_cabin", "emb_C", "title_Master"]
M = pt[cols]
Mn = (M - M.min()) / (M.max() - M.min()).replace(0, 1)
ax[1].imshow(Mn.values, cmap="YlGnBu", aspect="auto")
ax[1].set_xticks(range(len(cols)), cols, rotation=30, ha="right")
ax[1].set_yticks(range(len(pt)), [f"c{i} (n={n})" for i, n in zip(pt.index, pt["n"])])
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax[1].text(j, i, f"{M.iloc[i, j]:.2f}" if cols[j] != "fare" else f"{M.iloc[i, j]:.0f}", ha="center", va="center", fontsize=7)
ax[1].set_xlabel("cluster mean (colour = column-normalised)")
ax[1].set_ylabel("k-means cluster, sorted by survival rate")
ax[1].set_title("k-means k=6 cluster profiles (target used only for the pos_rate column)")
fig.suptitle("Fig 12. Non-centroid comparison (GMM BIC) and k-means cluster profiles")
fig.savefig(FIG / "fig12_clusters.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. outliers
NUM = ["age", "fare", "sibsp", "parch"]
iqr_flag = pd.Series(False, index=X_train.index)
iqr_counts = {}
for c in NUM:
    v = X_train[c]
    q1, q3 = v.quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    f = (v < lo) | (v > hi)
    iqr_counts[c] = int(f.sum())
    iqr_flag |= f.fillna(False)
# parch has IQR = 0, so its rule flags every parch > 0; report a variant without parch as well.
iqr_flag_noparch = pd.Series(False, index=X_train.index)
for c in ["age", "fare", "sibsp"]:
    v = X_train[c]
    q1, q3 = v.quantile([0.25, 0.75])
    iqr_flag_noparch |= ((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).fillna(False)

CONT = 0.05
iso = IsolationForest(n_estimators=300, contamination=CONT, random_state=SEED).fit(Z)
iso_flag = pd.Series(iso.predict(Z) == -1)
iso_score = -iso.score_samples(Z)
lof = LocalOutlierFactor(n_neighbors=20, contamination=CONT)
lof_flag = pd.Series(lof.fit_predict(Z) == -1)


def jacc(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


S["outliers"] = {
    "iqr_counts_per_column": iqr_counts,
    "iqr_any": int(iqr_flag.sum()), "iqr_any_excluding_parch": int(iqr_flag_noparch.sum()),
    "isoforest": int(iso_flag.sum()), "lof": int(lof_flag.sum()),
    "iso_and_lof": int((iso_flag & lof_flag).sum()),
    "iso_and_iqr_noparch": int((iso_flag & iqr_flag_noparch).sum()),
    "lof_and_iqr_noparch": int((lof_flag & iqr_flag_noparch).sum()),
    "all_three": int((iso_flag & lof_flag & iqr_flag_noparch).sum()),
    "jaccard_iso_lof": jacc(iso_flag, lof_flag),
    "jaccard_iso_iqr": jacc(iso_flag, iqr_flag_noparch),
    "jaccard_lof_iqr": jacc(lof_flag, iqr_flag_noparch),
    # Descriptive only: survival among flagged rows (never used to drop rows)
    "pos_rate_iso_flagged": float(y_train[iso_flag].mean()),
    "pos_rate_lof_flagged": float(y_train[lof_flag].mean()),
    "pos_rate_iqr_noparch_flagged": float(y_train[iqr_flag_noparch].mean()),
}
top_iso = desc.assign(survived=y_train.values, score=iso_score, ticket=X_train["ticket"].values).nlargest(10, "score")
S["isoforest_top10"] = top_iso.round(3).to_dict(orient="records")
S["isoforest_flagged_profile"] = desc[iso_flag].mean().round(3).to_dict()
S["lof_flagged_profile"] = desc[lof_flag].mean().round(3).to_dict()
S["all_rows_profile"] = desc.mean().round(3).to_dict()

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sets = {"IQR (age/fare/sibsp)": iqr_flag_noparch, "IsolationForest 5%": iso_flag, "LOF 5%": lof_flag}
names = list(sets)
O = np.array([[int((sets[a] & sets[b]).sum()) for b in names] for a in names])
ax[0].imshow(O, cmap="Oranges")
ax[0].set_xticks(range(3), names, rotation=15)
ax[0].set_yticks(range(3), names)
for i in range(3):
    for j in range(3):
        ax[0].text(j, i, str(O[i, j]), ha="center", va="center")
ax[0].set_xlabel("method")
ax[0].set_ylabel("method")
ax[0].set_title("Rows flagged by both methods (diagonal = total)")
ax[1].scatter(P[:, 0], P[:, 1], s=6, c="lightgray", label="not flagged")
for flag, mk, colr, lab in [(iqr_flag_noparch, "s", "royalblue", "IQR"), (iso_flag, "o", "red", "IsolationForest"), (lof_flag, "x", "black", "LOF")]:
    ax[1].scatter(P[flag.values, 0], P[flag.values, 1], s=22, marker=mk, facecolors="none" if mk != "x" else colr,
                  edgecolors=colr if mk != "x" else None, label=f"{lab} (n={int(flag.sum())})")
ax[1].set_xlabel("PC1")
ax[1].set_ylabel("PC2")
ax[1].set_title("Flagged rows in PCA space")
ax[1].legend(fontsize=8)
fig.suptitle("Fig 13. Outlier methods compared (training split, target not used)")
fig.savefig(FIG / "fig13_outliers.png")
plt.close(fig)

with open(RUN_DIR / "segments_summary.json", "w") as f:
    json.dump(S, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
out = {k_: S[k_] for k_ in ["n_features_after_preprocess", "pca", "pca_top_loadings", "kmeans_sweep", "kmeans_best_k_by_silhouette",
                            "gmm_bic", "gmm_best_k_by_bic", "agreement_ARI", "silhouette_ward", "silhouette_gmm", "outliers",
                            "isoforest_flagged_profile", "lof_flagged_profile", "all_rows_profile"]}
print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
for k_, v in profiles.items():
    print(k_)
    print(v.round(2).to_string())
print(top_iso.round(2).to_string())
