---
name: segmentation-and-outliers
description: Optional unsupervised analysis on the training split — PCA/SVD projection, k-means / hierarchical / DBSCAN / GMM clustering with internal validity metrics, and outlier detection (IQR, Isolation Forest, LOF) — to describe segments and decide outlier handling. Use during EDA, or when clusters or anomaly scores are proposed as model features.
---

# Segmentation & Outliers (course tie-in: clustering, dimensionality reduction, anomaly detection)

## Procedure (training split only), `runs/<dataset>/02b_segments.py`
1. Preprocess with `build_preprocessor()` fit on the training split. Project with PCA and report the
   explained-variance curve. Plot PC1 vs PC2 colored by class.
2. **k-means:** sweep k = 2..10. Report the elbow (inertia) and silhouette for each k. Profile each cluster's
   size, mean features and positive rate.
3. Compare against at least one non-centroid method: agglomerative (Ward) or DBSCAN/HDBSCAN (tune
   `eps` with a k-distance plot), or a GMM (select by BIC).
4. **Outliers:** run IQR rules per column, Isolation Forest and LOF. Compare their overlap. Decide
   whether to keep, clip or flag, and justify it. **Never drop training rows based on the target.**
5. Write `segments.md` with figures in `figures/`.

## If segments or anomaly scores become model features
They must be pipeline steps (for example a transformer that fits `KMeans` in `fit` and adds the distance to each
centroid in `transform`), so CV refits them per fold. Validate them by CV like any other feature.

## Verdict
Informational, so `go`, unless you discover a data-quality problem that blocks modeling.
