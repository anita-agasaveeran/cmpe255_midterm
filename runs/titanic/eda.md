# Titanic: exploratory data analysis (stage 2, training split only)

**Scope.** Only the 1,047 training rows from `load_train(X, y, "runs/titanic")` were used (400 survivors,
base rate **0.382**). The 262 hold-out rows were never loaded into a variable. Script: `02_eda.py`, run with
`PYTHONPATH=src .venv/bin/python runs/titanic/02_eda.py`. Every number below is in `eda_summary.json`.
Derived columns (title, deck, family size, ticket counts…) were built only to *describe* the data. Nothing
was imputed, encoded or saved for modeling. Rates are reported with counts and 95% Wilson CIs, and
levels with n < 30 are marked as small.

> Environment note: `import dsagents` still fails from the venv (the hidden `.pth` flag issue reported in
> `verdicts/01_data.json`), so the scripts were run with `PYTHONPATH=src`. This uses the same source tree,
> and the venv was not modified.

## 1. Univariate distributions ([Fig 1](figures/fig01_numeric_distributions.png), [Fig 2](figures/fig02_categorical_counts.png))
- **fare** is heavily right-skewed: skew **4.14**, kurtosis 24.4, median 13.8, max 512.3. `log1p(fare)`
  brings the skew down to **0.60**, so it is a log-transform candidate. `fare` is the **ticket total**, not a
  per-person price: all 5 training rows on ticket `19950` show 263.0, and both rows on `PC 17755` show 512.33
  (`fare_top`).
- **sibsp / parch** are count variables with long tails (skew 3.60 / 3.71, max 8 / 9). family_size =
  sibsp + parch + 1 has skew 2.74 and a max of 11.
- **age** is close to symmetric (skew 0.44, median 28, range 0.33–80). It contains 9 infants with
  fractional ages (< 1) and 22 ages ending in .5 (the historical convention for estimated ages). Both are real
  values, not errors.
- **Categoricals:** male 675 / female 372. pclass 3 = 578, 1 = 249, 2 = 220. embarked S 730, C 214,
  Q 103. Raw titles are Mr 606, Miss 210, Mrs 156, Master 51, plus 10 rare titles with ≤ 6 rows each.

## 2. Missingness ([Fig 3](figures/fig03_missingness.png))
| column | missing (n, %) | survival if missing | survival if present |
|---|---|---|---|
| cabin | 822 (78.5%) | 0.308 [0.277, 0.340] | 0.653 [0.589, 0.712] |
| home.dest | 450 (43.0%) | 0.276 [0.236, 0.319] | 0.462 [0.423, 0.502] |
| age | 209 (20.0%) | 0.282 [0.226, 0.347] | 0.407 [0.374, 0.441] |
| fare | 1 (0.1%) | 0/1 (no information) | 0.382 |

- None of the training rows has a missing `embarked`. Both missing values in the full data are in the
  hold-out, so the pipeline **must** impute `embarked` at predict time (the constant-`__missing__` imputer in
  `build_preprocessor` already does this).
- **Missingness is strongly confounded with class** (`missing_by_pclass`). cabin is missing for 19.7% / 92.7% /
  98.4% of classes 1/2/3, and home.dest for 9.6% / 4.5% / 72.0%. Looking within a class (`missing_within_pclass`):
  - *cabin* keeps some signal of its own: in 1st class, survival is 0.65 with a cabin (n=200) and 0.49
    without (n=49). In 2nd and 3rd class almost nobody has a cabin (n=16 and n=9, too small to read).
  - *age* missing in 3rd class: 0.247 (n=170) vs 0.272 (n=408), nearly the same. So the marginal gap
    comes mostly from class.
  - *home.dest* missing goes in different directions by class: 0.75 vs 0.60 in 1st (n=24 missing), 0/10 vs
    0.44 in 2nd, 0.25 vs 0.29 in 3rd. It is mainly a class proxy.
  - Conclusion: keep missing indicators (they are cheap and `build_preprocessor` adds them for numerics),
    but expect most of their signal to overlap with `pclass`.

## 3. Target relationships ([Fig 4](figures/fig04_survival_by_category.png), [Fig 5](figures/fig05_numeric_by_class.png), [Fig 6](figures/fig06_interactions.png), [Fig 7](figures/fig07_mutual_info.png))
- **sex:** female 0.720 (n=372) vs male 0.196 (n=675).
- **pclass:** 1st 0.618 (249), 2nd 0.423 (220), 3rd 0.265 (578).
- **title:** Mrs 0.788 (156), Miss 0.668 (214), Master 0.490 (51), Mr 0.170 (606), Rare 0.300 (n=20, *small*).
  Title splits boys (Master) from adult men, which `sex` cannot do.
- **sex × pclass (Fig 6):** female 0.973 / 0.857 / 0.500 (n=110/84/178) vs male 0.338 / 0.154 / 0.160
  (n=139/136/400). The female advantage shrinks sharply in 3rd class, which is a clear interaction.
- **age:** the marginal effect is weak (median 27 survived vs 28 died, Cohen's d = −0.15). It matters for
  children: age ≤ 12 boys survive at 0.548 (n=42) vs 0.179 for males over 12 (n=486). Age 13–18 males survive at
  only 0.091 (n=44). Master boys: 1.00 in 1st and 2nd class (n=4 and 8, *small*) but 0.333 in 3rd (n=39).
- **family size** is non-monotonic: alone 0.294 (643), 2–4 0.592 (336), 5+ 0.176 (68). Every size ≥ 5 has
  n < 30 (sizes 5/6/7/8/11: 4/20, 4/20, 4/15, 0/6, 0/7). Because of this shape the linear effect is tiny
  (d = 0.10) even though MI is 0.051.
- **fare:** median 26.0 survived vs 10.5 died. Cohen's d is 0.52 on raw fare and **0.66 on log1p(fare)**.
- **cabin / deck:** has_cabin 0.653 (225) vs 0.308 (822). Decks B/C/D/E (n=48/73/41/31) are at 0.62–0.74.
  A, F, G and T have n = 16, 12, 3 and 1 (*small*).
- **embarked:** C 0.579 (214), S 0.332 (730), Q 0.330 (103). 51.4% of C passengers are 1st class, compared with
  18.6% of S. The C advantage persists within class (1st: C 0.700, n=110 vs S 0.551, n=136; 3rd: C 0.420,
  n=81 vs S 0.219, n=402), so there is some residual signal beyond class.
- **Mutual information** (training split, mean over 5 seeds, Fig 7): title 0.149 > sex 0.136 > fare 0.127 ≈
  fare_per_person 0.123 > family_size 0.051 ≈ ticket_count 0.050 > pclass 0.045 ≈ deck 0.044 > has_cabin
  0.042 > ticket_prefix 0.032 > sibsp 0.023 ≈ parch 0.023 > embarked 0.021 > age 0.019 ≈ home_dest_missing
  0.018 > age_missing 0.005.

## 4. Correlation and redundancy ([Fig 8](figures/fig08_correlation.png), Spearman)
- sibsp–family_size **0.84** and parch–family_size **0.81**. family_size is a sum of the other two, so it is
  redundant for linear models. Keep family_size + is_alone, or keep sibsp + parch, but not all three without regularisation.
- pclass–fare_per_person **−0.81**, pclass–fare −0.71, pclass–has_cabin −0.69 and pclass–home_dest_missing
  +0.61. Cabin, fare and home.dest missingness are all partly proxies for class.
- ticket_count–parch 0.62 and ticket_count–sibsp 0.60. Shared tickets are mostly families.

## 5. Outliers (IQR and |z| > 3, raw columns; full comparison in segments.md)
| column | IQR fences | n beyond IQR | n with \|z\|>3 | decision |
|---|---|---|---|---|
| age | [−5.1, 64.4] | 11 | 3 | Real (max 80). Keep. |
| fare | [−26.6, 65.5] | 133 | 28 | Real 1st-class group tickets. Keep. Use log1p inside the pipeline (33 IQR / 14 z outliers remain on the log scale). |
| sibsp | [−1.5, 2.5] | 48 | 31 | Real large families. Keep (or cap at 5 inside the pipeline). |
| parch | [0, 0] | 245 | 19 | IQR = 0, so the IQR rule flags every parent/child and is meaningless here. Keep. |

- **fare = 0** in 12 training rows (1 survived): `LINE` tickets and the `2398xx` / `1120xx` ticket series
  (`fare_zero_rows`). These look like complimentary or company tickets, so they are real, not errors. A
  `fare_is_zero` flag is possible, but n=12 is *small*.
- **The 1 missing fare** turns into a pathological feature in the shared preprocessor:
  `SimpleImputer(add_indicator=True)` + `StandardScaler` produce a `missingindicator_fare` column that reaches
  |z| = **32.3** for that one row (the largest other value is 10.0). In segments.md it forms a singleton k-means
  cluster. This doesn't matter for trees, but it can hurt distance or margin models (kNN, SVM) and the
  coefficients of an unregularised linear model.
- No value looks like an entry error. **No rows should be dropped.** Any clipping belongs in the pipeline.

## 6. Leakage smell test ([Fig 9](figures/fig09_single_feature_auc.png))
Single-feature 5-fold stratified CV ROC-AUC on the training split, with each probe a full Pipeline.
High-cardinality strings were also tried with a cross-fitted `TargetEncoder` to give them the best chance of
looking leaky. Top results: title **0.783**, sex 0.755, fare 0.672, ticket (target-encoded) 0.668,
pclass 0.659, family_size 0.656, home.dest (target-encoded) 0.651. Everything else is ≤ 0.648, and `name` is
0.500. **No feature reaches the 0.90 suspect line, so there is no new leak suspect.**

For the auditor (soft cautions, not leaks):
- **Group outcome sharing.** 157 tickets are shared by 2+ training passengers, covering 415 rows. **64.3%** of
  those groups are *pure* (everyone survived or everyone died). For home.dest, 119 destinations are shared,
  and 54.6% of them are pure. Any target encoding of ticket, surname or home.dest therefore passes the outcomes
  of family members to each other. That information was not available at boarding. Even when fold-fitted it
  uses co-travellers' labels, so prefer unsupervised group features (group size), not target encodings.
- `home.dest` (flagged by the profiler) scores only 0.651 even when target-encoded, so it is not a strong
  leak on its own.

## 7. Feature hypotheses for the feature-engineer
Each must be a Pipeline step (stateless, or learned in `fit` on the training fold) and validated by CV.

1. **Title from name** (Mr / Mrs / Miss / Master / Rare). It has the highest MI (0.149) and the highest single-feature
   AUC (0.783, above sex at 0.755). Master 0.490 (n=51) vs Mr 0.170 (n=606) separates boys from men. Already in
   `TitanicFeatures`. Possible refinement: map the female noble titles (`Dona`, `the Countess`, n=1 each) to Mrs
   rather than Rare, because Rare (n=20, *small*) currently mixes them with Rev/Dr/Col/Capt.
2. **sex × pclass interaction** for linear models. Female survival falls from 0.973 → 0.857 → 0.500 across
   classes, while male survival goes 0.338 → 0.154 → 0.160 (Fig 6). An additive logistic model cannot represent
   this. Trees get it for free.
3. **log1p(fare)** (stateless). Skew 4.14 → 0.60, and Cohen's d 0.52 → 0.66. Mainly helps linear models.
4. **fare_per_person = fare / ticket group size**, with group size learned in `fit` from training-fold tickets. Fare
   is a per-ticket total (ticket 19950: 5 rows × 263.0). Per-person fare tracks class more closely (ρ with
   pclass −0.81 vs −0.71) and has MI 0.123, similar to raw fare at 0.127, so keep it only if CV improves.
5. **Non-linear family size:** buckets alone / 2–4 / 5+ (0.294 / 0.592 / 0.176, n=643/336/68), or keep
   `family_size` + `is_alone` for trees. The relationship is inverted-U, so a single linear term (d = 0.10) misses it.
   Sizes ≥ 5 all have n < 30, so bucket them together rather than one-hot each size.
6. **has_cabin flag** (0.653 vs 0.308; also 0.65 vs 0.49 within 1st class) plus **deck with rare-level
   grouping** (A/F/G/T have n=16/12/3/1). Use `min_frequency` / `max_categories` in the encoder, or merge rare
   decks. Do not use raw `cabin` (155 levels, single-feature AUC 0.623, no better than has_cabin).
7. **Age with a missing indicator and a child flag (age ≤ 12).** Boys ≤ 12 survive at 0.548 (n=42) vs 0.179
   for older males (n=486). Age alone is weak (AUC 0.564), so the main value is the child effect, which partly
   overlaps with title = Master. Candidate: impute age by **title-group median learned in `fit`** instead of the
   global median, because Master/Miss vs Mr/Mrs have very different ages.
8. **Group size from ticket (`ticket_count`)**, learned in `fit` on the training fold. MI 0.050 and single-feature
   AUC 0.643, and it overlaps with family_size (ρ 0.60–0.62 with sibsp/parch). **Do not target-encode ticket,
   surname or home.dest.** Groups are 64% / 55% outcome-pure, so target encoding passes co-travellers' outcomes
   through (Section 6).
9. **embarked** as a one-hot feature. C 0.579 vs S 0.332, and the effect persists within class (1st 0.700 vs 0.551;
   3rd 0.420 vs 0.219). It must keep an imputer, because the 2 missing `embarked` values are in the hold-out.
10. **Drop raw high-cardinality strings** (`name`, `ticket`, `cabin`, `home.dest`). `name` has AUC 0.500 and is
    ID-like. The others are only useful through the derived features above. A `home_dest_missing` flag (0.276 vs
    0.462) is mostly a class proxy (ρ +0.61 with pclass), so it is low priority and should be tested by CV.
11. **Handle the single missing fare without the 32-SD indicator.** For distance-based models, use a custom
    numeric step for `fare` with no `add_indicator` (or impute by pclass median learned in `fit`). The
    shared `build_preprocessor` produces a `missingindicator_fare` column at |z| = 32.3.
12. **Redundancy control for linear models:** sibsp/parch/family_size (ρ 0.81–0.84) and pclass/fare/has_cabin
    (ρ −0.69 to −0.81) overlap. Use L2 regularisation, or keep one representative per group.

## 8. Figures
fig01_numeric_distributions, fig02_categorical_counts, fig03_missingness, fig04_survival_by_category,
fig05_numeric_by_class, fig06_interactions, fig07_mutual_info, fig08_correlation, fig09_single_feature_auc
(all in `figures/`). Segmentation figures fig10–fig13 are described in `segments.md`.
