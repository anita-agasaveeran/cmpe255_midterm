# Titanic survival: final report (stage 8)

Every number in this report is copied from an artifact in `runs/titanic/`, and the source file is named next to each table or claim. Nothing was recomputed for this report. `holdout_predictions.csv` was not opened.

## Summary (read this first)

- **Selected model:** `logreg_default__full`, an untuned L2 logistic regression (C=1) on the "full" engineered feature set, with decision threshold 0.38 (`selection.json`).
- **The selected model ties `baseline_logreg` on the hold-out: ROC-AUC 0.8978 vs 0.8976.** The paired bootstrap difference is +0.0002, 95% CI [-0.0005, +0.0012], and both have Brier 0.1157 (`holdout.md`). The two were also tied in CV (0.8517 vs 0.8519; paired delta on 25 fresh folds 0.0000 ± 0.0005, `model.md`). The extra work in this run (custom preprocessor, 128 further configurations, threshold tuning) produced **no measurable gain over the baseline logistic regression for the final model.** One clarification: `baseline_logreg` was itself built on the same `make_features()` "full" features, with the shared preprocessor (`holdout.md`, `model.md`). The tie therefore shows that the run's own preprocessing added nothing. The engineered features' gain over the plain `base` features was measured only in CV and is small: LR 0.8517 (full) vs 0.8429 (base) on `stratified_cv(42)` (`cv_results.csv`), and +0.0059 paired over 25 folds (`features_ablation.csv`). Both are well under one CV SD (0.0289). There is no hold-out measurement of the `base` set.
- **Hold-out ROC-AUC 0.8978 is above CV (0.8517 ± 0.0289) by +0.0461 (+1.60 CV SD), inside the plan's 2-SD band [0.7939, 0.9095]** (`holdout.md`). It is even above the model's in-sample training ROC-AUC of 0.8705 (`holdout.md`, `cv_results.csv`). The post-hold-out auditor attributes the gain to **an easier test sample** (sampling luck plus a slightly easier feature mix), not to leakage. `baseline_logreg` rose by the same amount (`audit_post.md`). **The realistic expectation for new data is about 0.85** (CV 0.8517, nested CV 0.8485, fresh 5×5 folds 0.8508; `holdout.md`, `selection.json`).
- **The model-selection tie-break was changed after the first CV results were seen** (Section 6.3). That change switched the pick from `baseline_logreg` to `logreg_default__full`. It had no effect on the expected score.
- Both leakage audits returned **go** with 10/10 automated checks passing. There are non-blocking warnings, and a caveat that the split is random rather than grouped by family or ticket (Section 8).

---

## 1. Problem and metric

*Source: `00_plan.md`.*

- **Target:** `survived` (1 = survived, 0 = died) for RMS Titanic passengers, OpenML `titanic` v1.
- **Framing:** a teaching and benchmarking task, not a deployed system. The question is which attributes known *at boarding time* predicted survival, and how well. Only information available before the sinking may be used.
- **Primary metric:** ROC-AUC. Also reported: accuracy, balanced accuracy, precision, recall, F1, PR-AUC, Brier, log-loss and the confusion matrix. Accuracy alone is not enough, because predicting "died" for everyone already scores about 62%.
- **Pre-stated criteria:** beat `baseline_dummy_prior` (0.5) by a wide margin. Match or beat `baseline_logreg` on CV ROC-AUC (otherwise the simpler LR wins). A credible range is CV ROC-AUC of about 0.84–0.88, and a score above about 0.92 is treated as a leakage alarm. The hold-out should fall within about 2 CV SDs of the CV estimate.
- **Run settings:** seed 42, stratified 80/20 hold-out, 5-fold stratified CV on the training split.

## 2. Data

*Sources: `data_meta.json`, `profile.md`, `profile_summary.json`.*

| item | value |
|---|---|
| source | OpenML `titanic`, version 1 |
| rows (raw → after dedup) | 1,309 → 1,309 |
| exact duplicates removed | 0 |
| leaky columns dropped | `boat` (lifeboat id), `body` (body identification number); both known only after the outcome |
| feature columns kept | 11: `pclass, name, sex, age, sibsp, parch, ticket, fare, cabin, embarked, home.dest` |
| positive rate (`survived` = 1) | 0.3819709702062643 (38.2%, 500 / 1,309) |
| imbalanced by the < 35% rule | no |

Data-quality notes from `profile.md`:
- `cabin` is 77.5% missing, `home.dest` 43.1% and `age` 20.1%. `fare` is missing in 1 row and `embarked` in 2.
- `name` is ID-like (1,307 unique values). `ticket` is high-cardinality (929 unique). Neither is used raw.
- `home.dest` is a soft caution: it was compiled partly after the disaster.

## 3. Split

*Sources: `split.json` (summary fields only), `verdicts/01_data.json`.*

| item | value |
|---|---|
| method | stratified 80/20 hold-out, frozen once (`dsagents.make_holdout_split`) |
| seed | 42 |
| test_size | 0.2 |
| n_train / n_test | 1,047 / 262 |
| positive rate all / train / test | 0.3819709702062643 / 0.38204393505253104 / 0.3816793893129771 |
| test_hash | `4094a03d6ecd970877fbb1942e7d6a411fd751d9b2abe7bdb988ee4acd974b70` |
| data_fingerprint | `1f0de5779d634502f803fc261f1d84af5971819a467f13a016e7b7d8f9ac7547` |

The split is random within strata. It is **not** grouped by ticket or family, so co-travellers can appear on both sides (see Section 8.4).

## 4. EDA highlights (training split only, n = 1,047)

*Sources: `eda.md`, `segments.md`. All rates are training-split survival rates.*

1. **Sex and title dominate.** Survival is 0.720 for women (n=372) vs 0.196 for men (n=675). Title separates boys from men, which `sex` cannot: Mrs 0.788, Miss 0.668, Master 0.490, Mr 0.170. Title has the highest mutual information (0.149) and the highest single-feature CV ROC-AUC (0.783), ahead of sex (0.755).
   ![Survival by category](figures/fig04_survival_by_category.png)
   ![Mutual information](figures/fig07_mutual_info.png)
2. **Sex × class interaction.** Female survival falls 0.973 / 0.857 / 0.500 across classes 1/2/3, while male survival is 0.338 / 0.154 / 0.160. An additive linear model cannot represent this, which motivated the `sex_pclass` feature.
   ![Interactions](figures/fig06_interactions.png)
3. **Missingness mostly stands in for class.** Survival is 0.308 when cabin is missing vs 0.653 when present. But cabin is missing for 19.7% / 92.7% / 98.4% of classes 1/2/3, so most of that signal overlaps with `pclass`. Both missing `embarked` values are in the hold-out, so the pipeline must impute `embarked`.
   ![Missingness](figures/fig03_missingness.png)
4. **Family size is non-monotonic.** Survival is 0.294 for people travelling alone (643), 0.592 for families of 2–4 (336) and 0.176 for families of 5 or more (68). A single linear term misses this, which motivated `family_bucket`.
5. **The leakage smell test is clean.** No single feature reaches the 0.90 suspect line: the top scores are title 0.783 and sex 0.755. Shared tickets are 64.3% outcome-pure, so target-encoding ticket, surname or home.dest was ruled out.
   ![Single-feature AUC](figures/fig09_single_feature_auc.png)

Segmentation (`segments.md`) found only weak cluster structure: silhouette 0.27–0.30 for k = 2..10. All flagged outliers are real passengers and no rows were dropped. Figures 10–13 are linked from `segments.md`.

## 5. Features

*Sources: `features.md` (table reproduced), `features_ablation.csv` (25-fold paired CV, seed 42).*

Every learned value is fitted inside the Pipeline on each training fold. No step reads `y`, and there is no target encoding. The shuffled-label probe on the full pipeline scores LR 0.516 and HistGB 0.493 (`features.md`). Δ below is the paired mean change in CV ROC-AUC versus "full" over 25 folds, and k/25 is the number of folds where the variant beat "full".

| # | Hypothesis | Implemented? | Stateless / stateful | CV evidence (Δ vs full) | Why |
|---|---|---|---|---|---|
| 1 | Title from name, with female noble titles → Mrs | **Yes** (in all sets; refinement in core/full) | Stateless (fixed map) | base→full as a bundle: LR +0.0059 (19/25 folds better with full). The refinement itself moves only 2 training rows, so CV cannot resolve it | Highest MI (0.149) and single-feature AUC (0.783) |
| 2 | sex × pclass interaction (`sex_pclass`, 6 levels) | **Yes** | Stateless | Removing it: LR −0.0034 (8/25), HistGB −0.0021 (8/25), the largest single loss | Female survival 0.97→0.50 across classes vs male 0.34→0.16 |
| 3 | log1p(fare), replacing raw fare | **Yes** | Stateless | Neutral. Removing it: LR +0.0008 (16/25), HistGB −0.0001, kNN −0.0012, SVC +0.0019 | Robustness choice, not a CV win (skew 4.14→0.60) |
| 4 | fare_per_person = fare / ticket_group_size | **No** (flag available) | Stateful | Adding it: LR +0.0001, **HistGB −0.0090 (worse on 19/25)** | Hurts trees, does nothing for LR |
| 5 | Family size buckets alone / 2–4 / 5+ | **Yes** (`family_bucket`; `family_size`, `is_alone` kept) | Stateless (fixed cut-points) | Removing it: **LR −0.0029 (3/25)**, HistGB −0.0006 | Most consistent LR gain; inverted-U pattern |
| 6 | has_cabin + deck with rare-level grouping | **Partly**: deck with `min_frequency=10` yes; has_cabin no | Deck stateless; grouping stateful | has_cabin added: LR −0.0003, HistGB 0.0000. Grouping removed: LR 0.0000, HistGB 0.0000 | has_cabin = 1 − deck___missing__ (redundant) |
| 7 | Age imputed by title-group median (+ `age_missing`); child flag | **Partly**: title-median age + `age_missing` yes (full); is_child no | Age imputer stateful; is_child stateless | Title-age removed: LR −0.0007, HistGB +0.0012. is_child added: LR −0.0005, HistGB 0.0000 | CV-neutral; is_child duplicates title = Master |
| 8 | Ticket group size (`ticket_group_size`) | **Yes** (full; not in core) | Stateful (counts from ticket strings, no labels) | Removing it: LR −0.0007, **HistGB −0.0019 (6/25)** | Leakage-safe alternative to target-encoding ticket |
| 9 | embarked one-hot, with imputation | **Yes** | Stateful (in preprocessor) | Not ablated separately | Both missing `embarked` values are in the hold-out |
| 10 | Drop raw name/ticket/cabin/home.dest; `home_dest_missing` flag | **Drop: yes. Flag: no** | Stateless | Flag added: LR +0.0016 (19/25), HistGB −0.0004 | Left out: mainly a class proxy, and home.dest missingness may depend on post-voyage record-keeping |
| 11 | Missing fare without the 32-SD indicator | **Yes** (`make_preprocessor()` indicators only for columns ≥ 1% missing) | Stateful | AUC-neutral: LR +0.0001, kNN +0.0002, SVC +0.0001, HistGB −0.0013 | Hygiene fix for a \|z\| = 32.3 column |
| 12 | Redundancy control (sibsp/parch/family_size etc.) | **Via L2** (C=1); sibsp/parch kept | n/a | Dropping sibsp+parch: LR +0.0002, HistGB +0.0001 | Neutral |

Feature sets (`features.md`, `03_features_check.py` 5-fold LR CV ROC-AUC): `base` 0.8429 ± 0.0225, `core` 0.8497 ± 0.0287, `full` 0.8517 ± 0.0289. The selected pipeline uses `full` and has 36 columns after preprocessing (`features.md`, `selection.json`).

## 6. Model selection

*Sources: `cv_results.csv` (130 rows), `model.md`, `selection.json`, `cv_finalists_repeated.csv`, `nested_cv.csv`, `search_summary.json`.*

### 6.1 CV results (compact)

All 130 configurations (2 baselines, 8 untuned defaults, 120 RandomizedSearchCV candidates across 5 families, with the feature set searched jointly) were scored on the same `stratified_cv(42)` 5 folds of the 1,047 training rows. The full table with every metric, train score, gap and hyperparameter is in **[cv_results.csv](cv_results.csv)**, and a sorted version is at the end of [model.md](model.md). Below are the baselines, the best configuration per family, the selected model, and two reference rows. Values are mean ± SD over 5 folds, as in `cv_results.csv`, shown to 4 decimals as in `model.md`. Threshold-dependent metrics use threshold 0.5.

| model | role | features | CV ROC-AUC | PR-AUC | accuracy | balanced acc | F1 | Brier | log-loss | train ROC-AUC | gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_dummy_prior` | baseline | n/a | 0.5000 ± 0.0000 | 0.3820 ± 0.0009 | 0.6180 ± 0.0009 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2361 ± 0.0002 | 0.6651 ± 0.0004 | 0.5000 | 0.0000 |
| `baseline_logreg` | baseline (shared preprocessor) | full | 0.8519 ± 0.0286 | 0.8277 ± 0.0384 | 0.7947 ± 0.0283 | 0.7675 ± 0.0250 | 0.7091 ± 0.0316 | 0.1402 ± 0.0172 | 0.4446 ± 0.0484 | 0.8705 | 0.0187 |
| **`logreg_default__full`** | **selected**; best LR | full | **0.8517 ± 0.0289** | 0.8274 ± 0.0389 | 0.7956 ± 0.0276 | 0.7688 ± 0.0242 | 0.7108 ± 0.0307 | 0.1403 ± 0.0172 | 0.4449 ± 0.0486 | 0.8705 | 0.0188 |
| `hist_gb_rs19__full` | best HistGB; best overall | full | 0.8601 ± 0.0270 | 0.8323 ± 0.0382 | 0.8032 ± 0.0332 | 0.7788 ± 0.0326 | 0.7244 ± 0.0428 | 0.1404 ± 0.0177 | 0.4431 ± 0.0481 | 0.9274 | 0.0673 |
| `random_forest_rs24__core` | best random forest | core | 0.8581 ± 0.0314 | 0.8324 ± 0.0443 | 0.7985 ± 0.0306 | 0.7864 ± 0.0335 | 0.7357 ± 0.0418 | 0.1450 ± 0.0173 | 0.4572 ± 0.0459 | 0.9209 | 0.0628 |
| `knn_rs11__full` | best kNN | full | 0.8446 ± 0.0271 | 0.8062 ± 0.0411 | 0.7861 ± 0.0292 | 0.7525 ± 0.0336 | 0.6840 ± 0.0490 | 0.1474 ± 0.0142 | 0.4619 ± 0.0387 | 0.8609 | 0.0163 |
| `svc_rbf_rs15__full` | best RBF-SVC | full | 0.8432 ± 0.0237 | 0.8125 ± 0.0429 | 0.7851 ± 0.0318 | 0.7532 ± 0.0333 | 0.6861 ± 0.0460 | 0.1491 ± 0.0191 | 0.4624 ± 0.0468 | 0.8505 | 0.0073 |
| `logreg_rs17__full` | reference: best *tuned* LR (C=2.61, balanced) | full | 0.8512 ± 0.0296 | 0.8269 ± 0.0388 | 0.8051 ± 0.0342 | 0.7989 ± 0.0356 | 0.7519 ± 0.0423 | 0.1464 ± 0.0172 | 0.4628 ± 0.0501 | 0.8725 | 0.0213 |
| `logreg_default__base` | reference: same LR on `base` features | base | 0.8429 ± 0.0225 | 0.8163 ± 0.0390 | 0.8013 ± 0.0303 | 0.7849 ± 0.0296 | 0.7338 ± 0.0375 | 0.1455 ± 0.0166 | 0.4574 ± 0.0398 | 0.8574 | 0.0146 |

Selection-optimism checks (`model.md`, `cv_finalists_repeated.csv`, `search_summary.json`):

| quantity | top-of-table HistGB | selected LR |
|---|---|---|
| score on `stratified_cv(42)` (selection folds) | 0.8601 | 0.8517 |
| same configuration on 25 fresh folds (5×5) | 0.8528 (−0.007) | 0.8508 (−0.001) |
| nested CV of the family's tuning procedure | 0.8459 (−0.014) | 0.8488 (tuned LR, −0.003) |
| nested CV of "tune all 5 families, pick best inner score" | 0.8485 ± 0.0263 | n/a |

### 6.2 Selection reason

*Source: `selection.json` field `reason`, `model.md` "Why logistic regression wins".*

1. **One-SD simplicity rule.** The top CV score is `hist_gb_rs19__full` at 0.8601 ± 0.0270, so the one-SD band starts at 0.8331. 91 of the 129 non-dummy configurations fall inside it, across every family. The simplest family in the band is logistic regression.
2. **Supporting tie-breakers.** LR has the smallest train-vs-CV gap among competitive models (0.019 vs 0.06–0.09 for the best RF/HistGB). Its Brier score (0.1403) is on par with the best (0.1398). None of the 20 tuned LR configurations beat the untuned C=1 model.
3. **Plan criteria met.** It beats the dummy by 0.352 (about 12 CV SDs) and matches `baseline_logreg` (−0.0002). CV 0.852 is inside the credible 0.84–0.88 range.
4. **Runner-up.** `random_forest_rs24__core` is +0.0040 ± 0.0134 on fresh folds (better on 17/25). That is under one SD, with a 3× larger overfit gap, so it did not clear the bar.
5. **Threshold.** 0.38, from `select_threshold_oof` (max OOF F1 = 0.7533 on the training split).

### 6.3 Disclosure: the tie-break was changed after the first CV results

*Sources: `model.md` (point 4 of "Why logistic regression wins"), `audit_pre.md` (non-blocking note 1), `verdicts/04_model.json`.*

- On the **first run** of `04_model.py`, the within-LR tie between `baseline_logreg` (0.8519 ± 0.0286, shared preprocessor, 37 inputs) and `logreg_default__full` (0.8517 ± 0.0289, run preprocessor, 36 inputs) was broken on CV std, and **`baseline_logreg` was picked**.
- After seeing that the two differed by only 0.0003 in std, the modeler **added a "fewer model inputs" key** ahead of std. That made `logreg_default__full` the pick. The only difference between the pipelines is that the run preprocessor groups decks G and T as "infrequent".
- **Effect:** the switch changed *which name* was selected, not the expected performance. The CV difference is 0.0002 AUC, and the paired delta on 25 fresh folds is 0.0000 ± 0.0005 (`model.md`). The hold-out confirms it: 0.8978 vs 0.8976, paired bootstrap 95% CI [-0.0005, +0.0012], identical Brier 0.1157 (`holdout.md`). The pre-audit classed this as a researcher degree of freedom on CV only, with no practical effect (`audit_pre.md`). The rule was not pre-registered, and a related warning is that `04_model.py` hard-codes an assert on the selected name.

## 7. Hold-out results (one-shot, n = 262)

*Sources: `holdout_metrics.json`, `holdout.md`. One `evaluate_on_holdout` call at 2026-12-07T02:33:14Z, test_hash `4094a03d…4b70` matching `split.json`.*

### 7.1 All metrics

The final model is scored at its CV-chosen threshold 0.38 (the official result), and the baselines at 0.5. The last column is the final model at 0.5, a like-for-like reference that `holdout.md` computed after the call. Values are as printed in `holdout.md`. Full precision is in `holdout_metrics.json`.

| metric | **logreg_default__full @ 0.38** | baseline_logreg @ 0.5 | baseline_dummy_prior @ 0.5 | logreg_default__full @ 0.5 (reference) |
|---|---|---|---|---|
| ROC-AUC | **0.8978** | 0.8976 | 0.5000 | 0.8978 |
| PR-AUC | 0.8681 | 0.8673 | 0.3817 | 0.8681 |
| Brier (lower better) | 0.1157 | 0.1157 | 0.2360 | 0.1157 |
| log-loss (lower better) | 0.3844 | 0.3847 | 0.6649 | 0.3844 |
| accuracy | 0.8397 | 0.8473 | 0.6183 | 0.8473 |
| balanced accuracy | 0.8359 | 0.8344 | 0.5000 | 0.8344 |
| precision | 0.7736 | 0.8125 | 0.0000 | 0.8125 |
| recall | 0.8200 | 0.7800 | 0.0000 | 0.7800 |
| F1 | 0.7961 | 0.7959 | 0.0000 | 0.7959 |
| predicted positive rate | 0.4046 | 0.3664 | 0.0000 | 0.3664 |
| confusion (TN / FP / FN / TP) | 138 / 24 / 18 / 82 | 144 / 18 / 22 / 78 | 162 / 0 / 100 / 0 | 144 / 18 / 22 / 78 |

- Bootstrap 95% CI for hold-out ROC-AUC (2,000 resamples): final [0.851, 0.936], `baseline_logreg` [0.851, 0.936], dummy [0.500, 0.500] (`holdout.md`).
- **No improvement over `baseline_logreg`.** At the same threshold of 0.5, the final model's confusion matrix is identical to the baseline's (144 / 18 / 22 / 78). Every difference in the threshold-dependent rows comes from the 0.38 threshold, which trades precision (0.7736 vs 0.8125) for recall (0.8200 vs 0.7800). F1 ties (0.7961 vs 0.7959), and **accuracy is lower** (0.8397 vs 0.8473) (`holdout.md`).
- Against the dummy: +0.3978 ROC-AUC, and Brier 0.1157 vs 0.2360.

Confusion matrix of the final model at 0.38: TN 138, FP 24, FN 18, TP 82 (`holdout_metrics.json`).

![Hold-out confusion matrix](figures/fig16_holdout_confusion.png)
![Hold-out ROC](figures/fig14_holdout_roc.png)
![Hold-out PR](figures/fig15_holdout_pr.png)
![Hold-out calibration](figures/fig17_holdout_calibration.png)

### 7.2 CV vs hold-out

*Source: `holdout.md` "CV vs hold-out" (delta = hold-out − CV; z = delta / CV SD; hold-out at 0.5 for a like-for-like comparison).*

| metric (logreg_default__full) | CV mean ± SD | hold-out @ 0.5 | delta | z | hold-out @ 0.38 |
|---|---|---|---|---|---|
| ROC-AUC | 0.8517 ± 0.0289 | 0.8978 | +0.0461 | 1.60 | 0.8978 |
| PR-AUC | 0.8274 ± 0.0389 | 0.8681 | +0.0407 | 1.05 | 0.8681 |
| Brier | 0.1403 ± 0.0172 | 0.1157 | −0.0246 | −1.43 | 0.1157 |
| log-loss | 0.4449 ± 0.0486 | 0.3844 | −0.0605 | −1.25 | 0.3844 |
| accuracy | 0.7956 ± 0.0276 | 0.8473 | +0.0517 | 1.88 | 0.8397 |
| balanced accuracy | 0.7688 ± 0.0242 | 0.8344 | +0.0657 | 2.71 | 0.8359 |
| precision | 0.7803 ± 0.0639 | 0.8125 | +0.0322 | 0.50 | 0.7736 |
| recall | 0.6550 ± 0.0245 | 0.7800 | +0.1250 | 5.10 | 0.8200 |
| F1 | 0.7108 ± 0.0307 | 0.7959 | +0.0851 | 2.78 | 0.7961 |

`baseline_logreg` moved by the same amount: CV 0.8519 ± 0.0286 → hold-out 0.8976, +0.0457, z = 1.60 (`holdout.md`).

**How to read the gain.** The hold-out ROC-AUC is **above** CV by +0.0461 (+1.60 SD), inside the plan's 2-SD band [0.7939, 0.9095] (`holdout.md`). It is also above the model's in-sample training ROC-AUC of 0.8705. The post-audit (`audit_post.md`) attributes this to **an easier test sample**, not to leakage:
- Sampling variation: in stratified 100+/162− subsamples of the training OOF predictions, P(AUC ≥ 0.8978) is 1.5% (about 3% after a finite-population correction). The Hanley-McNeil z is +1.76. This is an upper-tail draw, but plausible.
- The test feature mix is slightly easier (no labels used): the model-implied AUC is 0.874 on test features vs 0.864 on training OOF, which accounts for about +0.01.
- The final fit uses 1,047 rows rather than 838 per CV fold, a small gain of well under +0.01.
- The gain is not model-specific: `baseline_logreg` rose by the same amount.
- Multi-configuration selection would bias the hold-out down, not up.

The threshold-dependent metrics exceed CV by more than ROC-AUC does (recall +5.1 CV SD). `holdout.md` notes that the CV SD of recall (0.0245) is small, while a 100-positive test set gives recall a binomial SD of about 0.04, so those z-scores overstate how surprising the result is.

**Realistic expectation for new data: ROC-AUC about 0.85** (CV 0.8517, nested CV 0.8485, fresh 5×5 folds 0.8508; `holdout.md`, `audit_post.md`), not 0.90.

Permutation importance on the test rows (descriptive only, drop in ROC-AUC over 30 repeats, `holdout.md`): sex +0.0885, pclass +0.0610, name (through title) +0.0608, sibsp +0.0233. fare (+0.0001) and home.dest (+0.0000) contribute about nothing.

![Permutation importance](figures/fig18_holdout_permutation_importance.png)

## 8. Integrity

### 8.1 Anti-reward-hacking measures

| measure | how it was enforced | evidence |
|---|---|---|
| **No leakage (Pipeline)** | Every learned step (imputers, ticket counts, scaler, one-hot, rare grouping) is fitted inside a sklearn Pipeline on each training fold. No target encoding. `boat`/`body` dropped at load | `features.md`; `pipeline_encapsulation` pass; shuffled-label probe 0.518 (limit 0.6); max single raw feature AUC 0.755 (sex) (`audit_pre.json`) |
| **Stratified split** | Frozen once, stratified 80/20, seed 42, hash-verified | train/test positive rate 0.3820 / 0.3817, gap 0.0004; `split_integrity` pass (`split.json`, `audit_pre.json`) |
| **Baselines** | `baseline_dummy_prior` and `baseline_logreg` scored in CV and on the hold-out next to the final model | `cv_results.csv`, `holdout_metrics.json`; the final model ties `baseline_logreg` and this is reported, not hidden |
| **Multiple metrics** | ROC-AUC plus PR-AUC, accuracy, balanced accuracy, precision, recall, F1, Brier, log-loss and the confusion matrix | `cv_results.csv`, `holdout_metrics.json` |
| **One-shot hold-out** | A single `evaluate_on_holdout` call behind lock/log/metrics-absent preconditions. Model and threshold read from `selection.json`, which was written 386 s before the call. No re-selection afterwards | `holdout_log.jsonl` has 1 entry; `holdout_used_once` pass; lock = log; test_hash matches (`audit_post.md`) |
| Selection optimism bounded | Nested CV and fresh 5×5 folds alongside the selection folds | nested CV 0.8485 ± 0.0263; fresh folds 0.8508 ± 0.0232 (`selection.json`) |
| Guardrail code untouched | `src/dsagents` and `tests` match the last commit | `guardrail_code_untouched` pass (`audit_pre.json`, `audit_post.json`) |

### 8.2 Pre-hold-out audit: verdict **go**

*Sources: `audit_pre.json`, `audit_pre.md`, `verdicts/05_audit_pre.json`.*

| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified; train/test positive-rate gap 0.0004 |
| known_leaky_columns | critical | pass | no known post-outcome columns (`boat`, `body` absent) |
| pipeline_encapsulation | critical | pass | preprocessing is inside a sklearn Pipeline |
| cross_split_duplicates | major | pass | 0 test rows (0.00%) identical to a train row |
| single_feature_probe | critical | pass | strongest single column `sex`, AUC 0.755 |
| shuffled_label_probe | critical | pass | CV ROC-AUC on shuffled labels 0.518 (must be ≤ 0.6) |
| adversarial_validation | major | pass | train-vs-test discriminator AUC 0.542 |
| baseline_beaten | major | pass | logreg_default__full 0.852 vs dummy 0.500 |
| holdout_untouched | critical | pass | hold-out not yet used |
| guardrail_code_untouched | critical | pass | guardrail code matches last commit |

Extra checks (`audit_pre.md`): the rebuilt pipeline reproduces CV 0.8517 ± 0.0289 exactly. The engineered-feature probe peaks at `sex_pclass` 0.785, with `ticket_group_size` at 0.592 (alarm at 0.95).

**Non-blocking warnings (pre):**
1. **The tie-break was added after seeing results** (the `n_model_inputs` key, Section 6.3). It is a CV-only researcher degree of freedom with a 0.0002 AUC effect.
2. **Hard-coded selection.** `04_model.py` asserts that the selection is `logreg_default__full`, because the reason text is hard-coded. A re-run with a different outcome would fail rather than adapt.
3. **Many configurations on one set of folds** (130). The optimism is bounded by nested CV (0.8485) and fresh folds (0.8508), and the selected model is untuned.

### 8.3 Post-hold-out audit: verdict **go**

*Sources: `audit_post.json`, `audit_post.md`, `verdicts/07_audit_post.json`.*

| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified; train/test positive-rate gap 0.0004 |
| known_leaky_columns | critical | pass | no known post-outcome columns |
| pipeline_encapsulation | critical | pass | preprocessing is inside a sklearn Pipeline |
| cross_split_duplicates | major | pass | 0 test rows (0.00%) identical to a train row |
| single_feature_probe | critical | pass | strongest single column `sex`, AUC 0.755 |
| shuffled_label_probe | critical | pass | shuffled-label CV ROC-AUC 0.518 |
| adversarial_validation | major | pass | train-vs-test AUC 0.542 |
| baseline_beaten | major | pass | 0.852 vs dummy 0.500 |
| holdout_used_once | critical | pass | hold-out used exactly once, for the model chosen by CV |
| guardrail_code_untouched | critical | pass | guardrail code matches last commit |

Manual extra checks (`audit_post.md`): logged threshold 0.38 = `selection.json`, verified by hand. The test_hash in the log matches `split.json`. `selection.json` predates the call by 386 s. After the call, only stage-6 outputs, `agent_log.md` and the audit's own files changed.

**Non-blocking warnings (post):**
1. `selection.json` still reads `"holdout_used": false`. It is stale, and the lock and log are the authoritative record.
2. `holdout_predictions.csv` stores test `y_true` inside the run directory. No later stage may use it, or the permutation importances or the @0.5 reference numbers, to tune or re-select. This report did not open it.
3. `dsagents.check_holdout_used_once` compares the model name but not the threshold. The threshold was verified manually.

### 8.4 Caveat: the split is random, not group-aware

*Source: `audit_post.md` ("Residual caveat"), `verdicts/07_audit_post.json`, `eda.md` §6.*

The split and the CV folds are stratified but random, **not grouped by ticket or family**. Co-travellers therefore appear on both sides of the split and across CV folds. Shared training tickets are 64.3% outcome-pure (`eda.md`). The auditor notes that this affects CV and the hold-out equally, so it does not explain hold-out > CV. It **may make both estimates slightly optimistic for genuinely new passenger groups.** The LR has no target encoding and too little capacity to memorise groups. A grouped split (for example by ticket) would be needed to measure this directly, and none was run.

## 9. Limitations and ethics

- **Final model = baseline.** On this data, a default logistic regression on the engineered features does as well as anything tried. The best tree models were within one SD in CV, and the selected model adds nothing over `baseline_logreg` on the hold-out (Sections 6–7).
- **Small hold-out.** With 262 rows, the ROC-AUC bootstrap 95% CI is [0.851, 0.936] (`holdout.md`), wide enough to contain the CV mean. Quote about 0.85, not 0.8978, as the expected performance.
- **Threshold.** 0.38 maximises OOF F1. It buys recall at the cost of precision and accuracy (Section 7.1). A different cost trade-off would need a different threshold.
- **Group structure.** See Section 8.4.
- **`home.dest`.** It was compiled partly after the disaster. Its missingness flag gave LR +0.0016 in CV but was left out deliberately as a post-outcome recording risk (`features.md`).
- **Sensitive attributes.** `sex` is the strongest raw predictor (single-feature AUC 0.755, `audit_pre.json`) and has the largest permutation importance on the hold-out (+0.0885, `holdout.md`). `pclass` (a wealth proxy) is second. The model has learned the 1912 evacuation norm ("women and children first", and better access for 1st class): female 0.973 vs 3rd-class female 0.500, and male 0.338 vs 0.160 (`eda.md`). This is historical data that encodes the social and class priorities of that event. The model describes what happened. It is not a fair or transferable rule for any present-day decision about people.
- **Per-group recall and precision are not available.** No artifact in `runs/titanic/` reports hold-out recall or precision by sex or class. Computing them would need `holdout_predictions.csv`, which this stage is not allowed to use. A future stage could report per-group error rates from training-split OOF predictions.
- **Environment.** `import dsagents` failed from the venv because macOS kept setting the hidden flag on the venv's `.pth` files. The scripts were run with `PYTHONPATH=src`, which loads the same committed source (`verdicts/01_data.json`).

## 10. Agent trace

The stage-by-stage log (timestamps, agent, verdict, one-line summary) is in **[agent_log.md](agent_log.md)**. All stages 00–07 returned **go**. Per-stage verdicts with reasons are in [verdicts/](verdicts/) (`01_data.json` … `07_audit_post.json`).

| stage | verdict file | verdict |
|---|---|---|
| 01_data | [verdicts/01_data.json](verdicts/01_data.json) | go |
| 02_eda | [verdicts/02_eda.json](verdicts/02_eda.json) | go |
| 03_features | [verdicts/03_features.json](verdicts/03_features.json) | go |
| 04_model | [verdicts/04_model.json](verdicts/04_model.json) | go |
| 05_audit_pre | [verdicts/05_audit_pre.json](verdicts/05_audit_pre.json) | go |
| 06_holdout | [verdicts/06_holdout.json](verdicts/06_holdout.json) | go |
| 07_audit_post | [verdicts/07_audit_post.json](verdicts/07_audit_post.json) | go |

See also the [model card](model_card.md).
