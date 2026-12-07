# Adult: segmentation and outliers (stage 2b, training split only, informational)

**Scope.** Script `02b_segments.py` (`PYTHONPATH=src .venv/bin/python runs/adult/02b_segments.py`). Numbers are in
`segments_summary.json`.
- **Preprocessing:** a stateless step drops `fnlwgt` (sampling weight) and `education` (duplicate of education-num) and applies log1p to capital-*. Then the shared `build_preprocessor()` is fit on the
  training split. The result has 69 columns: 5 scaled numerics and the one-hot categoricals with `__missing__` levels.
- **The target is never an input.** It is used only afterwards to describe the segments.
- **Subsampling (stated explicitly):** PCA and IsolationForest use all **39,032** training rows. The k-means sweep, silhouette, Ward, GMM and
  LOF use a **stratified 6,000-row subsample** of the training split (seed 42, base rate 0.2395) to keep runtime reasonable.
- No rows were dropped and nothing was saved for modeling.

## 1. PCA ([Fig 11](figures/fig11_pca.png))
- The first PCs explain 17.9%, 12.4%, 12.1%, 10.7% and 9.2%. It takes **10 PCs to reach 80%** and 18 to reach 90%, so variance is spread out and there is no low-dimensional structure.
- **PC1** loads on age (+0.50), hours (+0.47), capital-gain (+0.35), education-num (+0.34), Husband (+0.24) and Married-civ (+0.24).
  It is effectively an "established earner" axis. On its own it ranks the classes at **AUC 0.862**, while PC2 gives 0.543 and PC3 0.522.
- **PC2** contrasts education-num (+0.62) and capital-loss (+0.47) with age (−0.50).
- In the PC1–PC2 plot the classes overlap heavily, with positives shifted to high PC1. There is no clean separation.

## 2. Clustering ([Fig 12](figures/fig12_kmeans_sweep.png), [Fig 13](figures/fig13_clusters.png))
- **k-means sweep k = 2..10:** inertia falls smoothly from 45,914 to 26,133 with no sharp elbow.
  - Silhouette is best at **k = 2 (0.285)**, then drops to 0.149–0.169 for k = 3..10. There is a local maximum at k = 5 (0.169).
  - Structure is weak overall.
- **k = 2** splits off capital-gain > 0. Cluster 0 (n=502) is 100% capital-gain > 0 with positive rate 0.618. Cluster 1 (n=5,498) has 0% and rate 0.205.
  - It is stable: Ward agrees at ARI **0.983** and a reseeded k-means at ARI 1.0. GMM on 10 PCs agrees at ARI 0.709.
  - It is simply the zero/non-zero mass of log1p(capital-gain) dominating Euclidean distance.
- **k = 5** is profiled in Fig 13 because it is more informative. Positive rates are described after clustering.

| cluster | n | P(>50K) | profile |
|---|---|---|---|
| c0 | 1,224 | 0.097 | older (mean age 51.4), lower education (8.7), 35 h/wk, 41% male, 28% married-civ |
| c1 | 2,013 | 0.039 | young (26.3), 80% never-married, 36 h/wk |
| c2 | 1,984 | 0.395 | married men (89% married-civ, 95% male), 47 h/wk, no capital income |
| c3 | 495 | 0.626 | 100% capital-gain > 0 (mean 13,077) |
| c4 | 284 | 0.514 | 100% capital-loss > 0 (mean 1,911) |

  - k = 5 is reseed-stable (ARI 0.998), but Ward agrees only partially (ARI **0.539**), and GMM (10 PCs) less (ARI 0.411; Ward silhouette 0.154).
  - Ward reproduces the capital-gain (n=493, rate 0.623) and capital-loss (n=284, 0.514) clusters exactly, but splits the rest differently.
- **GMM (full covariance on the first 10 PCs)**: BIC decreases until k = 9 and rises at 10, so it never settles on a small k. The
  one-hot structure makes the density many small blobs, not a few natural segments.
- **Takeaway:** the segments re-encode signals already identified in [eda.md](eda.md): capital-gain > 0, capital-loss > 0, married men,
  young never-married people, and older less-educated people. They add no new information, so segment features are low priority (EDA hypothesis 11). If they are
  tried anyway, they must be a pipeline step (for example, a transformer that fits KMeans in `fit` and emits centroid distances) so CV refits them per fold.

## 3. Outliers ([Fig 14](figures/fig14_outliers.png))
- **IQR rules (full training split):**
  - age 170 (0.44%), education-num 1,424 (3.65%) and fnlwgt 1,164 (2.98%).
  - The IQR rule is **degenerate** for capital-gain (IQR = 0, so it flags all 3,210 non-zero values), capital-loss (all 1,856 non-zero) and hours-per-week (IQR = 5, so it flags 10,821 rows = 27.7%).
- **IsolationForest (contamination 2%, full training split):** 781 rows flagged.
  - Positive rate is 0.147 when flagged vs 0.241 when not.
  - The flags are dominated by **demographic minorities**: 75.0% non-US (vs 10.3% in train) and 81.2% non-White (vs 14.6%).
  - Only 1.0% of flagged rows are capital-gain = 99,999 and 1.3% work ≥ 80 h.
  - So IF mostly flags rare one-hot combinations of country and race, not extreme values.
- **LOF (n_neighbors=35, 2%, subsample):** 120 rows flagged, positive rate 0.242.
  - They sit near the dense married-male core: 107/120 Husband, 76/120 Craft-repair, 1.7% female, 0% capital income, 40.8% non-US.
  - So LOF flags points that are slightly unusual *relative to a very dense neighbourhood*.
  - Exact duplicates are not the explanation: 5.0% of LOF-flagged rows have an exact twin in preprocessed space, against 7.2% of all subsample rows.
- **Overlap (subsample):** IF 110, LOF 120, IQR(age or education-num) 246.
  - IF ∩ LOF = **0** (Jaccard 0.00), IF ∩ IQR = 15, LOF ∩ IQR = 2, all three = 0. The score rank correlation is 0.42.
  - The three detectors measure different things, and none of them points to data errors.
- **Decision: keep every row, and add no anomaly flag as a feature.**
  - The flagged rows are real people. The top-codes (capital-gain 99,999, hours 99, age 90) are valid values, and stage 1 found no impossible values.
  - Dropping IsolationForest outliers would disproportionately remove non-US and non-White people (75% and 81% of flags). That would bias the training data against groups the fairness report covers.
  - Heavy tails are handled inside the pipeline (bands for capital-*, splines or bins for age and hours; see eda.md hypotheses 3, 6 and 7).
  - **No training rows were dropped, and none would be dropped based on the target.**

## Verdict
Informational, **go**. No data-quality problem blocks modeling.
