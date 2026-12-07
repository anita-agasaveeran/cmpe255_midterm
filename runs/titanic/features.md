# Titanic: feature engineering (stage 3, training split only)

**Code:** `features.py` (importable module: `make_features()`, `make_preprocessor()`, `FEATURE_SETS`).
**Evidence:** `03b_feature_ablation.py` → `features_ablation.csv`, which is paired RepeatedStratifiedKFold CV
(5 folds × 5 repeats = 25 folds, seed 42, identical folds for every variant) on the 1,047 training rows.
**Sanity check:** `03_features_check.py`, which fits the pipeline, asserts there are no NaN/inf values and prints
5-fold CV for each feature set. Neither script writes `cv_results.csv`, and neither loads the hold-out.
Run with `PYTHONPATH=src .venv/bin/python runs/titanic/<script>.py`.

## Leakage controls
- Every learned value lives in a Pipeline step's `fit` and is refit on each CV training fold. That covers ticket
  counts, per-class fare medians, per-title age medians, numeric medians, the choice of which columns get a
  missing indicator, scaler statistics, one-hot category lists and the rare-level grouping. No transform is fitted
  on data outside a Pipeline.
- No step reads `y`. **No target encoding** of ticket, surname or home.dest (EDA section 6: shared groups are
  55–64% outcome-pure). Ticket information enters only as an unsupervised group **size**.
- `boat` and `body` are dropped at load time. Raw `name`, `ticket`, `cabin` and `home.dest` are dropped after the derived
  features are built, and `03_features_check.py` asserts that none of them reaches the model.
- Shuffled-label probe on the full pipeline (`dsagents.audit.check_shuffled_label_probe`, 3-fold): LR 0.516,
  HistGB 0.493. Nothing leaks around the folds, including through the stateful ticket-count step.
- `TicketGroupSize` semantics: `ticket_group_size` = 1 + the number of *other* training-fold passengers on the
  same ticket. `fit_transform` (training rows) and `transform` (new rows) both implement this definition.
  Like sklearn's `TargetEncoder`, `fit(X).transform(X)` on the same rows therefore gives +1. Pipelines always
  call `fit_transform`, so CV and the final fit are consistent. Hold-out rows are looked up against the training
  split only, which is the same thing CV simulates.

## Selected pipeline (`make_features()` + `make_preprocessor()`, the "full" set)
1. `TicketGroupSize` (stateful): `ticket_group_size`
2. `GroupMedianImputer(fare by pclass)` (stateful)
3. `_TitleForAge` (stateless) then `GroupMedianImputer(age by title, indicator="age_missing")` (stateful)
4. `TitanicExtraFeatures` (stateless): refined `title`, `family_size`, `is_alone`, `deck`, `sex_pclass`,
   `log_fare` (replaces `fare`), `family_bucket`, and drops the raw strings
5. `make_preprocessor()` (stateful, run-local): median imputation, with an indicator only for columns ≥ 1% missing in
   the fold; StandardScaler; constant `__missing__` imputation plus one-hot with `min_frequency=10`, so rare decks
   G/T are grouped as "infrequent". `scale=False` is available for trees.

This yields 36 columns after preprocessing. The design matrix has 0 NaN and max |z| = 9.99 (a real large
family; there is no 32-SD column any more).

## Hypothesis table
Δ is the paired mean change in CV ROC-AUC versus "full", over 25 folds. "k/25" is the number of folds where the variant
beat "full". Fold-to-fold SD of a single CV mean is about 0.02, so most single-feature effects here are below
one SD. Decisions combine a consistent sign across folds with the EDA rationale, and this is stated per row.

| # | Hypothesis | Implemented? | Stateless / stateful | CV evidence (Δ vs full) | Why |
|---|---|---|---|---|---|
| 1 | Title from name, with female noble titles → Mrs | **Yes** (in all sets; refinement in core/full) | Stateless (fixed map) | base→full as a bundle: LR +0.0059 (19/25 folds better with full). The refinement itself moves only 2 training rows (Dona, the Countess), so CV cannot resolve it | Highest MI (0.149) and single-feature AUC (0.783). Refinement keeps "Rare" a coherent male group |
| 2 | sex × pclass interaction (`sex_pclass`, 6 levels) | **Yes** | Stateless | Removing it: LR −0.0034 (better without it in only 8/25), HistGB −0.0021 (8/25), the largest single loss | Female survival 0.97→0.50 across classes vs male 0.34→0.16. An additive LR cannot express this |
| 3 | log1p(fare), replacing raw fare | **Yes** | Stateless | Neutral. Removing it: LR +0.0008 (16/25), HistGB −0.0001, kNN −0.0012, SVC +0.0019 | Kept as a robustness choice, not a CV win: skew 4.14→0.60, trees are invariant to it, distance models are within noise. Dropping it would also be defensible |
| 4 | fare_per_person = fare / ticket_group_size | **No** (`fare_per_person=False`, available as a flag) | Stateful (group size learned in fit) | Adding it: LR +0.0001, **HistGB −0.0090 (worse on 19/25)** | Hurts trees, does nothing for LR. Hold-out rows whose co-travellers are all in the hold-out get an under-counted group, so per-person fare is noisier at predict time |
| 5 | Family size buckets alone / 2–4 / 5+ | **Yes** (`family_bucket`; `family_size` and `is_alone` also kept) | Stateless (fixed cut-points from EDA, not learned) | Removing it: **LR −0.0029 (better without it in only 3/25)**, HistGB −0.0006 | The most consistent LR gain. The inverted-U pattern (0.29/0.59/0.18) is invisible to a linear term |
| 6 | has_cabin + deck with rare-level grouping | **Partly**: deck with `min_frequency=10` grouping = yes. has_cabin = no (flag) | Deck: stateless. Grouping: stateful (OneHotEncoder learns frequencies in fit) | has_cabin added: LR −0.0003, HistGB 0.0000. Rare grouping removed: LR 0.0000, HistGB 0.0000 | `has_cabin` is exactly `1 − deck___missing__`, so it is redundant. Grouping is CV-neutral but avoids n≤3 dummy columns (G, T) |
| 7 | Age imputed by title-group median (+ `age_missing`), child flag age ≤ 12 | **Partly**: title-median age + `age_missing` = yes (full). is_child = no (flag) | Age imputer: stateful (medians per title learned in fit: Master 4, Miss 21.5, Mr 29, Mrs 35.5, Rare 48.5). is_child: stateless | Title-age removed: LR −0.0007, HistGB +0.0012 (mixed). is_child added: LR −0.0005, HistGB 0.0000 | Title-age is better-founded than a global median but CV-neutral, so it is in "full" and not in "core". is_child duplicates `title=Master` |
| 8 | Ticket group size (`ticket_group_size`) | **Yes** (full; not in core) | Stateful (ticket counts learned in fit from ticket strings, no labels) | Removing it: LR −0.0007, **HistGB −0.0019 (better without it in only 6/25)** | Small but consistent for trees. A group-size feature is the leakage-safe alternative to target-encoding ticket |
| 9 | embarked one-hot, with imputation | **Yes** | Imputer + one-hot: stateful, inside the preprocessor | Not ablated separately (in every set). The probe in `03_features_check.py` scores a row with missing `embarked` without error | Residual C effect within class. Both missing `embarked` values are in the hold-out, so the constant `__missing__` imputer is required |
| 10 | Drop raw name/ticket/cabin/home.dest; `home_dest_missing` flag | **Drop: yes. Flag: no** (`home_dest_missing=False`, available as a flag) | Stateless | Flag added: LR +0.0016 (better on 19/25), HistGB −0.0004 | Left out deliberately. The gain is small (under 1 fold-SD). EDA shows it is mainly a class proxy (ρ +0.61). Also, home.dest was compiled after the voyage, so its *missingness* can depend on survival (better records for survivors), which is a post-outcome recording risk. Flagged for the auditor; the modeler may test it as an opt-in |
| 11 | Missing fare without the 32-SD indicator | **Yes**: `make_preprocessor()` adds indicators only for columns ≥ 1% missing; fare is also imputed by pclass median in features | Stateful (both learned in fit) | AUC-neutral, as expected for 1 row: shared vs run-local preprocessor on full LR +0.0001, kNN +0.0002, SVC +0.0001, HistGB −0.0013 | Hygiene fix. It removes a |z| = 32.3 column that formed a singleton cluster in segmentation and could distort margins and distances. It does not change ranking quality on these folds |
| 12 | Redundancy control (sibsp/parch/family_size; pclass/fare/deck) | **Via L2**: LR uses the default L2 (C=1). sibsp/parch kept | n/a (`drop_sibsp_parch` flag) | Dropping sibsp+parch: LR +0.0002, HistGB +0.0001 | Neutral, so the columns are kept and regularisation handles the collinearity. The modeler can tune C |

## Feature sets for the modeler (`FEATURE_SETS`)
| set | contents | LR 5-fold CV ROC-AUC (`03_features_check.py`) | 25-fold paired CV (`features_ablation.csv`) |
|---|---|---|---|
| `base` | `dsagents.TitanicFeatures` only | 0.8429 ± 0.0225 | LR 0.8449, HistGB 0.8413, kNN 0.8241, SVC 0.8342 |
| `core` | base + refined title, sex_pclass, log_fare, family_bucket, fare-by-class imputation | 0.8497 ± 0.0287 | LR 0.8495, HistGB 0.8424 |
| `full` (default) | core + ticket_group_size + title-median age with age_missing | 0.8517 ± 0.0289 | LR 0.8508, HistGB 0.8419, kNN 0.8373, SVC 0.8301 |

All sets use `make_preprocessor()`. Pass `make_preprocessor(scale=False)` for tree models.

**Notes for the modeler and auditor**
- The engineered features help LR (+0.006) and kNN (+0.013) clearly. They are neutral for untuned HistGB
  (+0.0006) and slightly negative for untuned RBF-SVC (−0.004 vs base). The best feature set therefore depends on
  the model, so compare `base`/`core`/`full` per model family by CV rather than assuming `full`.
- These feature choices were made from about 20 CV variants on the training split, so the winning variant's CV mean
  carries a small selection optimism (differences are ≤ 0.006). The hold-out was not used.
- All scores sit in the 0.82–0.85 range that `00_plan.md` calls credible, well below the 0.92 leakage alarm.
