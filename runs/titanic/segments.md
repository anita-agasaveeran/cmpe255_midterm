# Titanic: segmentation and outliers (stage 2b, training split only)

**Scope.** These are the 1,047 training rows (base rate 0.382). Script: `02b_segments.py`. Numbers are in
`segments_summary.json`. Inputs are `TitanicFeatures()` (stateless: title, family_size, is_alone and deck,
dropping name/ticket/cabin/home.dest) followed by the shared `build_preprocessor()`, fit on the training split.
That gives **28 columns**. The target was never an input to PCA, clustering or anomaly detection. It is
only used afterwards to describe the segments. No rows were dropped.

## 1. PCA ([Fig 10](figures/fig10_pca.png))
- Explained variance: PC1 30.1%, PC2 18.2%, PC3 9.4%. **6 PCs reach 80% and 9 reach 90%.**
- PC1 is a **family-size axis**: family_size +0.52, is_alone −0.47, sibsp +0.44, parch +0.43.
- PC2 is a **class/wealth/age axis**: pclass +0.62, fare −0.47, age −0.44, missingindicator_age +0.24,
  deck_missing +0.21.
- In PC1 vs PC2 the classes overlap heavily. Survivors lean toward low PC2 (1st class, high fare) but there is no
  clean separation. The strongest signal (sex/title) sits in one-hot columns that carry little variance after
  scaling, so a linear projection without labels is not where the predictive structure lives.

## 2. k-means, k = 2..10 ([Fig 11](figures/fig11_kmeans_sweep.png))
| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| inertia | 8813 | 7651 | 6598 | 5779 | 5034 | 4585 | 4249 | 3948 | 3748 |
| silhouette | 0.291 | 0.284 | 0.287 | 0.265 | 0.287 | 0.294 | 0.289 | **0.299** | 0.291 |

There is no clear elbow, and the silhouette is flat at 0.27–0.30 across all k, which means **weak cluster
structure**. The best silhouette is at k = 9, but the gain over k = 2 is only 0.008. The clusters are still
interpretable. At k = 6 ([Fig 12](figures/fig12_clusters.png), sorted by survival rate):

| cluster | n | survival | profile |
|---|---|---|---|
| c4 | **1** | 0.00 | The single row with missing `fare` (see §5). Artifact, not a segment. |
| c5 | 54 | **0.09** | Large 3rd-class families (family_size 6.9, 39% Master, mean age 13.8). |
| c1 | 445 | 0.27 | Travelling alone, age known, mostly male (79%), mixed class, low fare (13.8). |
| c2 | 182 | 0.27 | Age missing, mostly 3rd class (pclass mean 2.71), male 74%. |
| c3 | 200 | 0.53 | Small families (2.8), younger (23.2), 55% female, 2nd/3rd class. |
| c0 | 165 | **0.73** | 1st class (all), high fare (114), 88% have a cabin, 53% embarked at C. |

The k = 9 split separates out a very-high-fare 1st-class group (n = 36, fare 234, survival 0.69) and an older
1st-class lone-male group (n = 132, survival 0.42). The segments repeat what EDA already showed (class/wealth,
family size, age known vs missing). They do not reveal a new hidden population.

## 3. Non-centroid comparison ([Fig 12](figures/fig12_clusters.png))
- **GMM (diagonal covariance, reg_covar 1e-3), k = 1..10 by BIC:** BIC keeps falling through k = 10, so the
  minimum is at the edge of the range. With 19 of the 28 columns being 0/1 dummies, Gaussian components can
  collapse onto exact binary values, and the likelihood (and BIC) improves without limit. **BIC is therefore not a
  reliable k selector here.** The k = 10 GMM is still informative because it splits cleanly by sex (cluster 5:
  299 lone males, survival 0.15, vs cluster 8: 101 lone females, survival 0.66), which the k-means geometry blurs.
- **Ward agglomerative, k = 9:** silhouette 0.262 (k-means k=9: 0.299; GMM k=10: 0.223).
- **Agreement (ARI):** k-means k9 vs Ward k9 = **0.72**, k-means k10 vs GMM k10 = 0.68, k-means k9 vs GMM k10 = 0.58,
  Ward k9 vs GMM k10 = 0.55. The methods agree moderately. The stable parts are the 1st-class/high-fare group, the
  large-3rd-class-family group (Ward also finds n = 42, survival 0.07) and the age-missing group.

## 4. Outliers ([Fig 13](figures/fig13_outliers.png))
| method | rows flagged | survival among flagged | what it catches |
|---|---|---|---|
| IQR on age/fare/sibsp (any) | 181 | 0.514 | High fares (133) and sibsp ≥ 3 (48). |
| IQR incl. parch | 329 | – | parch has IQR = 0, so every parch > 0 is flagged. The rule is meaningless for parch. |
| IsolationForest (5%) | 53 | 0.642 | *Global* extremes: rich 1st-class groups (mean fare 122) and large families (mean family_size 4.4). |
| LOF (k = 20, 5%) | 53 | 0.264 | *Local* oddities: 3rd-class lone men (pclass 2.83, family_size 1.15) whose age is missing (75.5%). |

- **Overlap:** IsolationForest ∩ IQR = 42 (Jaccard 0.22). IsolationForest ∩ LOF = **1** (Jaccard 0.01).
  LOF ∩ IQR = 0. All three = 0. The methods measure different things. IsolationForest mostly re-finds
  the IQR fare/sibsp extremes. LOF reacts to sparse neighbourhoods created by the median-imputed age, so it is
  responding to imputation artefacts rather than to anomalous people.
- The top IsolationForest rows are real passengers: ticket `PC 17608` (party of 5, fare 262.4), ticket `19950`
  (fare 263) and ticket `CA. 2343` (family of 11, age missing).
- **Decision: keep every row.** None of the flagged rows is a data error (fares, family sizes and ages are all
  plausible). They are the rich and the large families, and those are exactly the groups with the most extreme
  survival rates (0.64 among IsolationForest flags). Dropping them would remove signal. Using the target to
  choose rows would also be leakage, so this analysis never does it. If a linear model is sensitive to the
  tails, use log1p(fare) and/or cap sibsp/parch **inside the pipeline**.

## 5. Data-quality finding (non-blocking)
The one training row with missing `fare` (pclass 3, male, age 60.5, ticket 3701) becomes a **singleton
cluster** at every k (k-means k4/k6/k9, GMM k10 and Ward k9 all isolate it). The cause is in the shared
preprocessor: `SimpleImputer(add_indicator=True)` creates a `missingindicator_fare` column that is non-zero for
one row. After `StandardScaler` that row sits at |z| = 32.3, while the largest value in any other column is 10.0.
Tree models are unaffected. kNN/SVM/k-means-style features and unregularised linear models would be distorted by it.
**Recommendation for the feature-engineer:** for `fare`, impute without an indicator (or by pclass median learned
in `fit`). Do not change `src/dsagents/`. Build a custom preprocessor in the run's own feature code instead.

## 6. Should segments become features?
Probably not as a priority. The silhouette is ≤ 0.30, the clusters mostly re-encode pclass/fare/family size/age-missing,
and the best clusters are already captured by hypotheses 2–7 in `eda.md`. If the feature-engineer tries it, it must be
a Pipeline step (for example a transformer that fits `KMeans(k=6)` in `fit` and adds distances to centroids in
`transform`), so that it is refit per CV fold, and it must beat the plain feature set on CV ROC-AUC.

**Verdict: go (informational).** No blocking data-quality problem. The fare-indicator scaling issue is noted for
the feature-engineer.
