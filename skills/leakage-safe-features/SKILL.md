---
name: leakage-safe-features
description: Turn EDA hypotheses into cleaning and feature-engineering steps that live inside a scikit-learn Pipeline (ColumnTransformer, custom transformers) so they are refit on every CV fold. Use when cleaning, imputing, encoding, scaling, binning or creating features for a supervised model.
---

# Leakage-safe Feature Engineering

## Inputs
`eda.md` (feature hypotheses), the training split from `load_train(...)`.

## The one rule
**Anything that learns from data is learned in `fit()` inside the Pipeline.** That covers imputation
values, scaler statistics, category lists, bin edges, target or frequency encodings, PCA
components and cluster centroids. Then `cross_validate` refits it per fold and the test set never
influences it.

## Procedure
Write `runs/<dataset>/features.py` exposing `make_features()`. It returns a transformer, or `None`.
1. Start from `dsagents.build_preprocessor()`:
   - numerics: median imputation plus a missing indicator, then scaling;
   - categoricals: a constant `__missing__` level, then one-hot encoding with rare levels grouped.
2. Add dataset features as transformers:
   - **Stateless** (row-wise, no learned values) → a plain transformer. Example:
     `dsagents.TitanicFeatures` (title, family size, is_alone, deck).
   - **Stateful** (learns from data) → a class whose `fit` stores state on `self`. Examples:
     quantile bin edges, rare-category maps, target encoding (use sklearn `TargetEncoder`, which
     cross-fits internally).
3. Adult ideas: `capital_net = capital-gain - capital-loss`; a log1p of the capital columns;
   drop `education` if keeping `education-num`, since they are redundant. Keep `fnlwgt` only if CV says it helps
   (it is a census sampling weight, not a personal attribute).
4. For each hypothesis from `eda.md`, record in `features.md`: what it is, whether it's stateless or stateful,
   and the evidence for it. Validate each one by CV with the `model-selection-cv` skill, not by intuition.
5. Sanity-run: fit `make_model_pipeline(LogisticRegression(), features=make_features())` on the
   training split and check there are no errors or NaNs.

## Forbidden
- `df.fillna(df.mean())`, `scaler.fit(X)`, `pd.get_dummies(X_all)` or `SelectKBest().fit(X, y)`
  run on data outside a Pipeline.
- Features built from the target, or from columns recorded after the outcome.
- Choosing features by looking at hold-out performance.

## Verdict → `verdicts/03_features.json`
`go` once the pipeline fits on the training split and `features.md` exists. `fix-first` if any learned transform
sits outside the Pipeline.
