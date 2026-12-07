# Adult Income (>50K): final report

**Run:** `runs/adult`, seed 42. **Selected model:** `baseline_logreg`, decision threshold 0.39.
**Headline (hold-out, n = 9,758):** ROC-AUC **0.9241** (bootstrap 95% CI 0.9184–0.9298), PR-AUC **0.8139** (CI 0.7997–0.8279). Conservative figure without capital-gain/loss: ROC-AUC **0.8901**, PR-AUC **0.7027**. *(holdout_metrics.json, holdout_summary.json, holdout.md)*

---

## 1. Problem and metric
*(Source: [00_plan.md](00_plan.md))*

- **Target:** `class`, where 1 means income above $50K/year. Data: OpenML `adult` v2, an extract of the 1994 US Census.
- **Use:** this is a benchmarking and teaching task, not a deployed system. The question is how well census demographic and employment attributes predict high income, and which attributes drive the prediction.
- **Leakage rule:** use only attributes that describe the person at survey time. The profiler and auditor also look for proxies of the target.
- **Primary metric:** ROC-AUC. **PR-AUC** is emphasised because the positive class is a minority of about 24%.
- **Also reported:** accuracy, balanced accuracy, precision, recall, F1, Brier score, log-loss and the confusion matrix.
- **Why not accuracy:** predicting "≤50K" for everyone already scores about 76% accuracy and finds no high earners.
- **Pass criteria:**
  - Beat `baseline_dummy_prior` by a wide margin.
  - Match or beat `baseline_logreg` on CV ROC-AUC.
  - Land in a credible CV ROC-AUC range of about 0.90–0.93. A score above about 0.95 is treated as a leakage alarm.
  - Hold-out within about 2 CV SDs of CV, with ±0.01 treated as normal.
- **Fairness reporting:** recall, precision and positive-prediction rate per `sex` and per `race` group, with group sizes. This is descriptive only, and nothing is tuned on it.

## 2. Data
*(Sources: [data_meta.json](data_meta.json), [profile.md](profile.md), [verdicts/01_data.json](verdicts/01_data.json))*

| item | value |
|---|---|
| source | OpenML `adult`, version 2 (UCI Census Income) |
| raw rows | 48,842 |
| exact duplicates removed | 52 |
| rows after dedup | 48,790 × 14 features |
| leaky columns dropped | none (`leaky_columns_dropped: []`) |
| positive rate (>50K) | 23.94% (11,681 / 48,790) |
| missing ('?') | workclass 2,795 (5.73%), occupation 2,805 (5.75%), native-country 856 (1.75%); 3,615 rows (7.41%) have at least one gap |
| label conflicts | 5 groups (10 rows, 0.02%) with identical features but opposite labels |

Profiling notes that shape the later stages *(profile.md)*:
- **`fnlwgt`** is a census sampling weight, not an attribute of the person. It is excluded by default.
- **`education` and `education-num`** map exactly one-to-one (16 levels). Only `education-num` is kept.
- **`capital-gain` is zero-inflated and top-coded.** It is 0 in 91.73% of rows and capped at 99,999 (244 rows).
- **`capital-gain` and `capital-loss` are the closest target proxies** (see §7.2).
- **`relationship` nearly encodes `sex`.** Husband is 19,702 male and 1 female; Wife is 2,308 female and 3 male.

## 3. Split
*(Source: [split.json](split.json) summary fields; [verdicts/01_data.json](verdicts/01_data.json))*

| field | value |
|---|---|
| method | stratified 80/20 hold-out, frozen once |
| seed | 42 |
| test_size | 0.2 |
| n_train / n_test | 39,032 / 9,758 |
| positive rate train / test | 0.2394 / 0.2394 (gap 0.003 pp) |
| data_fingerprint | `354c972abc67bf336ef2daeeab83655926d7592c0895ae4a7e7617cbd04e8a85` |
| test_hash | `89339050dc17f99fd3eee90e26835a159527d5525a28895aea70f0e510e368ab` |

All model selection used 5-fold stratified CV (`StratifiedKFold(5, shuffle=True, random_state=42)`) on the 39,032 training rows (model.md, selection.json).

## 4. EDA highlights (training split only)
*(Sources: [eda.md](eda.md), [segments.md](segments.md), [verdicts/02_eda.json](verdicts/02_eda.json))*

1. **Marriage and household role are the strongest single signals.** Single-feature CV ROC-AUC is highest for relationship (0.781), then marital-status (0.771) and occupation (0.730). No feature reaches the 0.85 warn level.
   - Positive rate is 0.447 for Married-civ-spouse and 0.045 for Never-married.
   - By relationship, it ranges from Wife 0.474 and Husband 0.449 down to Own-child 0.015.
   - Figures: [Fig 4](figures/fig04_rate_by_category.png), [Fig 7](figures/fig07_mutual_info.png), [Fig 9](figures/fig09_probe_ablation.png).
2. **capital-gain is a step function with a near-deterministic pocket.** It is 0 in 91.78% of training rows.
   - The 1–3k band has 0/562 positives.
   - **≥ 7,000 is 98.8% positive** (1,617 / 1,636 rows, 17.3% of all positives).
   - **99,999 is a top-code with 202/202 positive.** The next largest value is 41,310.
   - Figure: [Fig 6](figures/fig06_capital_caps_fnlwgt.png).
3. **Age and hours have non-linear effects.**
   - Age is an inverted U: 0.0014 at 17–20, a peak of 0.382 at 41–50, then 0.173 at 71–89.
   - Hours-per-week peaks at 51–60 (0.437), then falls to 0.360 at 61–98 and 0.286 at 99.
   - This motivated the in-fold splines in stage 3. Figures: [Fig 5](figures/fig05_numeric_by_class.png), [Fig 6](figures/fig06_capital_caps_fnlwgt.png).
4. **Missing workclass/occupation is informative.** These rows have a 0.094 positive rate against 0.248 when present (2,233 / 2,241 rows).
   - They are mostly people outside the labour force: 31.2% are aged ≤ 22 and 26.7% are aged ≥ 60.
   - Missingness is kept as its own level. Figure: [Fig 3](figures/fig03_missingness.png).
5. **The sex gap is largely a marriage gap, and sex is recoverable from other features.**
   - Base rates are Male 0.303 and Female 0.111.
   - Among Married-civ-spouse, the rates are Female 0.454 (n = 1,987) and Male 0.446 (n = 15,869).
   - Sex can be predicted from relationship alone (AUC 0.866) and from all other features (**AUC 0.936**).
   - Figure: [Fig 10](figures/fig10_fairness_proxies.png).

Segmentation (informational, [segments.md](segments.md); [Fig 11](figures/fig11_pca.png)–[Fig 14](figures/fig14_outliers.png)):
- Silhouette is best at k = 2 (0.285), and that split is essentially capital-gain > 0.
- 80% of the variance needs 10 PCs.
- IsolationForest outliers are mostly non-US and non-White rows. Dropping them would bias the data against minority groups, so no rows were dropped.

## 5. Features
*(Source: [features.md](features.md), paired evidence in [features_ablation.csv](features_ablation.csv))*

Feature sets defined in `features.py`. Every learned value is fit inside the sklearn Pipeline and refit on each CV fold.

| set | what it is | use |
|---|---|---|
| `base` | drop `fnlwgt` and the `education` string, nothing else (stateless) | floor / reference |
| **`full`** | base + in-fold capital bands (raw capital kept) + in-fold age and hours splines | **selected** |
| `full_unsupervised` | full, but capital band edges are quantiles of non-zero values, so no feature step reads `y` | reviewer option (costs logreg −0.007) |
| `full_bands_only` | full with raw capital columns dropped after banding | SVM / kNN; same as full for logreg |
| `no_capital` | full without capital-gain/capital-loss | **conservative ablation** |
| `no_sex_race` | full without sex and race | **ablation only** |

Decisions from the paired 5×3 repeated-CV ablation (Δ = logreg ROC / PR when the step is removed; features.md):

| hypothesis | decision | evidence |
|---|---|---|
| H3 in-fold supervised capital bands | selected | removing them: −0.0157 / −0.0452 (0/15 folds better); log1p is worse (−0.0220 / −0.0696) |
| H6 age spline | selected | removing it: −0.0027 / −0.0058 |
| H7 hours spline | selected (flag rejected) | removing it: −0.0009 / −0.0020 |
| H1 / H2 drop `education` string / `fnlwgt` | drop both | education: exact 1:1 duplicate; fnlwgt: sampling weight (policy) |
| H4 / H8 `__missing__` level, `min_frequency=10` rare grouping | selected | no CV cost; adds robustness |
| H5, H9, H11, country/semantic maps | rejected | below the 0.0005 bar or worse for HGB |
| H10 keep sex/race; `no_sex_race` as ablation | kept | removing them: −0.0009 / −0.0012; sex stays recoverable (AUC 0.936) |

Leakage controls:
- The only step that reads `y` is `CapitalBinner(method="tree")`. It is fit on training-fold rows only.
- With labels permuted, the full pipeline scores CV ROC-AUC **0.5015 ± 0.0035** (features.md).
- Caveat: the band count and leaf floor were chosen on the same repeated-CV folds. The gain plateaus at 16 bands with a 25-row floor; 24 bands adds only +0.0001.
- Source difference: the no_capital PR-AUC is 0.7135 in `features.md` (stage 3) and 0.7141 in `cv_results.csv` (stage 4). This report uses 0.7141.

## 6. Model selection
*(Sources: [cv_results.csv](cv_results.csv) (all 69 rows), [model.md](model.md), [selection.json](selection.json), [search_summary.json](search_summary.json), [nested_cv.csv](nested_cv.csv), [cv_finalists_repeated.csv](cv_finalists_repeated.csv))*

There are 69 rows: 2 baselines, 9 untuned defaults, 50 RandomizedSearchCV rows (LR 20, HGB 20, RF 10) and 8 ablation rows (never eligible). SVC and kNN were not tried because of their cost on 39k rows.

### 6.1 Compact CV table
Values are from model.md and match `cv_results.csv`. The PR-AUC std is shown only where an artifact prints it (selection.json, holdout.md); every std is in `cv_results.csv`. gap = train − CV ROC-AUC.

| model | role | features | CV ROC-AUC | CV PR-AUC | gap | Brier |
|---|---|---|---|---|---|---|
| baseline_dummy_prior | baseline | – | 0.5000 ± 0.0000 | 0.2394 ± 0.0000 | 0.000 | 0.1821 |
| **baseline_logreg (SELECTED)** | baseline | full | **0.9282 ± 0.0032** | **0.8267 ± 0.0057** | 0.0015 | 0.0883 |
| logreg_default__base | candidate | base | 0.9072 ± 0.0028 | 0.7680 | 0.0014 | 0.1016 |
| logreg_default__full | candidate | full | 0.9282 ± 0.0031 | 0.8266 | 0.0018 | 0.0883 |
| logreg_rs15__full (C=73.9), best LR | candidate | full | 0.9285 ± 0.0031 | 0.8271 | 0.0021 | 0.0882 |
| **hist_gb_default__full, best overall** | candidate | full | **0.9301 ± 0.0033** | 0.8323 ± 0.0075 | 0.0145 | 0.0872 |
| hist_gb_rs19__full, best HGB search | candidate | full | 0.9301 ± 0.0035 | 0.8321 | 0.0089 | 0.0871 |
| random_forest_rs07__base, best RF | candidate | base | 0.9198 ± 0.0034 | 0.8083 | 0.0256 | 0.1131 |
| random_forest_default__full (400 trees) | candidate | full | 0.9011 ± 0.0036 | 0.7686 | 0.0965 | 0.1027 |
| baseline_logreg__ABL_no_capital | ablation | no_capital | 0.8934 ± 0.0027 | 0.7141 ± 0.0097 | 0.0015 | 0.1094 |
| baseline_logreg__ABL_no_sex_race | ablation | no_sex_race | 0.9272 ± 0.0034 | 0.8255 | 0.0015 | 0.0887 |
| hist_gb_default__full__ABL_no_capital / no_sex_race | ablation | | 0.8943 / 0.9295 | 0.7194 / 0.8311 | 0.018 / 0.014 | – |
| random_forest_rs07__base__ABL_no_capital / no_sex_race | ablation | | 0.8897 / 0.9203 | 0.7109 / 0.8116 | – | – |

CV metrics of the selected model at a 0.5 cut *(selection.json)*: accuracy 0.872, balanced accuracy 0.794, precision 0.7826, recall 0.6444, F1 0.7068, log-loss 0.2781. Nothing in the table comes near the 0.95 alarm; the maximum is 0.9301.

### 6.2 Selection rule and why `baseline_logreg` won
*(selection.json, model.md)*

The rule is recorded in the `04_model.py` docstring and in `selection.json.selection_rule`:
- **R1.** Take the best eligible CV ROC-AUC. The floor is that row's mean minus its std.
- **R2.** Of the rows at or above the floor, keep the simplest family: logreg (1) < random forest (4) < HistGB (5).
- **R3.** Within that pool, rows within 0.0005 of the top are tied. Ties are broken by the smallest overfit gap, then PR-AUC, then name.
- **R4.** The pick must beat the dummy by more than one CV std.

How it played out:
- **R1.** The best row is `hist_gb_default__full` at 0.9301 ± 0.0033, so the floor is **0.9268**.
- **R2.** 31 eligible rows clear the floor. LR is the simplest family among them, which leaves a pool of 11 LR rows.
- **R3.** 9 LR rows are tied (0.9281–0.9285). `baseline_logreg` has the smallest overfit gap (0.0015).
- **R4.** The margin over the dummy is 0.4282, about 134 CV SDs.

The selected pipeline is `features.make_features()` ("full") → `dsagents.build_preprocessor()` → `LogisticRegression(max_iter=2000, random_state=42)` (L2, C=1). The threshold is **0.39**: the maximum out-of-fold F1 (0.7287), found on the training split only.

How optimistic is the selection? *(search_summary.json, nested_cv.csv, cv_finalists_repeated.csv)*
- Nested CV of the whole rule gives **0.9285 ± 0.0030**, and it picked logreg in 5/5 outer folds. The optimism is −0.0009 for LR.
- Fresh 5×3 folds (seed 2026) give **0.9280 ± 0.0031** for the selected model.
- The R3 tie-break is decided by noise: `baseline_logreg` 0.92816 against `logreg_default__full` 0.92815 (model.md).

### 6.3 What the simplicity rule cost
*(cv_finalists_repeated.csv, model.md, holdout_summary.json, holdout.md)*

The rule passed over HistGB, which is better by a small but consistent margin:

| comparison | CV (selection folds) | fresh 5×3 folds (paired) | hold-out (paired bootstrap) |
|---|---|---|---|
| ROC-AUC, HGB − LR | +0.0019 | +0.0017 ± 0.0009, HGB better on **15/15** folds | **+0.0026** (95% CI **+0.0010 to +0.0042**, excludes 0) |
| PR-AUC, HGB − LR | +0.0055 | +0.0052 | **+0.0068** (95% CI +0.0027 to +0.0109) |
| Brier | 0.0872 vs 0.0883 | – | 0.0900 vs 0.0913 |

**Cost:**
- About 0.002–0.003 ROC-AUC and 0.005–0.007 PR-AUC of ranking quality.
- Slightly worse calibration.

The gap is below one unpaired CV SD (0.0031), which is why R2 treats the two as equivalent. But the paired evidence shows it is systematic, not noise.

**What the rule bought** (model.md):
- A far smaller train/CV gap: 0.0015 against 0.0145 for HGB.
- Fits about 15–20× faster: 0.2 s against 3–4 s.
- Coefficients that can be read directly, which serves the plan's goal of seeing which attributes drive the prediction.

**Not acted on.** Switching to HGB after seeing hold-out results would be test-set selection, and any change would require a fresh run with a new hold-out (audit_post.md).

### 6.4 Caveat: the files cannot prove the rule was fixed before the results
*(audit_pre.md §"Points the plan asked to be addressed" item 3; audit_post.md minor note 6)*

- `runs/adult` is untracked in git.
- `04_model.py` was last modified at **20:25:26**, after `cv_results.csv` was written (**20:18:50**), and in the same second that `selection.json` was rewritten.
- `model.md` and `verdicts/04_model.json` describe this as a post-run fix to the *wording* of `selection.json["reason"]` only.
- The auditor confirmed:
  - re-applying R1–R4 independently to `cv_results.csv` gives the same pick, band (31), pool (11) and tie count (9);
  - the docstring, `RULE_TEXT` and the code implement the same rule.
- The rule picks the *less* flattering model (LR 0.9282 over HGB 0.9301). That argues against the rule having been tuned toward a high score, but it is not proof.
- The auditor treats this as a process caveat, not a leak.

## 7. Hold-out results
*(Sources: [holdout_metrics.json](holdout_metrics.json), [holdout_summary.json](holdout_summary.json), [holdout.md](holdout.md))*

There was **one** `evaluate_on_holdout` call with four models, all fit on the 39,032 training rows:
- the selected model;
- the dummy baseline;
- two reference-only models, which were not candidates and from which nothing was re-selected.

Here the selected model *is* `baseline_logreg`, so one row covers both "final model" and "baseline_logreg".

| model | role | thr | ROC-AUC | PR-AUC | accuracy | bal. acc | precision | recall | F1 | Brier | log-loss | pred. pos. rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`baseline_logreg`** | **SELECTED (final)** | 0.39 | **0.9241** | **0.8139** | 0.8603 | 0.8158 | 0.6995 | 0.7303 | 0.7146 | 0.0913 | 0.2867 | 0.2499 |
| `baseline_logreg` @ 0.5 | same predictions, default cut | 0.5 | 0.9241 | 0.8139 | 0.8675 | 0.7885 | 0.7698 | 0.6370 | 0.6971 | 0.0913 | 0.2867 | 0.1981 |
| `baseline_dummy_prior` | baseline | 0.5 | 0.5000 | 0.2394 | 0.7606 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.1821 | 0.5504 | 0.0000 |
| `ref_no_capital` | reference only (conservative) | 0.5 | 0.8901 | 0.7027 | 0.8354 | 0.7441 | 0.6893 | 0.5689 | 0.6234 | 0.1113 | 0.3444 | 0.1976 |
| `ref_hist_gb_default__full` | reference only (CV runner-up) | 0.5 | 0.9267 | 0.8207 | 0.8681 | 0.7939 | 0.7629 | 0.6515 | 0.7028 | 0.0900 | 0.2808 | 0.2044 |

The threshold-dependent columns of the reference and dummy rows use 0.5. Compare them with the `@ 0.5` row, not the 0.39 row (holdout.md).

**Confusion matrix of the selected model at 0.39** *(holdout_metrics.json; [Fig 17](figures/fig17_holdout_confusion.png))*

| | predicted ≤50K | predicted >50K |
|---|---|---|
| **actual ≤50K** | TN 6,689 | FP 733 |
| **actual >50K** | FN 630 | TP 1,706 |

The model finds 1,706 of 2,336 high earners and misses 630 (27%) (holdout.md).

Figures:
- [ROC (Fig 15)](figures/fig15_holdout_roc.png)
- [PR (Fig 16)](figures/fig16_holdout_pr.png)
- [Calibration (Fig 18)](figures/fig18_holdout_calibration.png): the reliability curve lies close to the diagonal (holdout.md).

![ROC](figures/fig15_holdout_roc.png)
![PR](figures/fig16_holdout_pr.png)

### 7.1 CV vs hold-out
*(holdout.md; holdout_summary.json)*

| model | CV ROC-AUC | hold-out ROC-AUC | Δ | Δ / CV SD | CV PR-AUC | hold-out PR-AUC | Δ | CV Brier | hold-out Brier |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_logreg` (selected) | 0.9282 ± 0.0032 | 0.9241 | −0.0041 | −1.29 | 0.8267 ± 0.0057 | 0.8139 | −0.0128 | 0.0883 | 0.0913 |
| `baseline_dummy_prior` | 0.5000 ± 0.0000 | 0.5000 | +0.0000 | n/a | 0.2394 ± 0.0000 | 0.2394 | −0.0000 | 0.1821 | 0.1821 |
| `ref_no_capital` | 0.8934 ± 0.0027 | 0.8901 | −0.0033 | −1.19 | 0.7141 ± 0.0097 | 0.7027 | −0.0113 | 0.1094 | 0.1113 |
| `ref_hist_gb_default__full` | 0.9301 ± 0.0033 | 0.9267 | −0.0034 | −1.04 | 0.8323 ± 0.0075 | 0.8207 | −0.0115 | 0.0872 | 0.0900 |

**Hold-out ROC-AUC (0.9241) and PR-AUC (0.8139) are slightly below CV.**
- **ROC-AUC** is within 2 CV SDs (−1.29), within ±0.01 of the expected 0.928, and inside the pre-audit's investigate-if-outside band of 0.915–0.94 (holdout_summary.json).
- **PR-AUC** falls outside 2 *fold-level* CV SDs. holdout_summary.json flags `pr_within_2_cv_sd: false`.

**The post-auditor attributes the gap to sampling variation** (audit_post.md E6 and manual review):
- Against a test-size sampling SD estimated on training data (ROC 0.0028, PR 0.0066), the gaps are z = −1.33 and −1.81, both inside 2 SD.
- The drop is downward. Leaks and selection optimism push scores up, not down.
- Both unselected reference models drop by nearly the same amounts.
- Nested CV (0.9285) rules out selection optimism.
- Adversarial validation AUC 0.499 rules out distribution shift.

### 7.2 Conservative figure: no capital-gain/capital-loss
*(holdout.md, holdout_summary.json, eda.md, profile.md, audit_pre.md)*

Without the capital columns, **hold-out ROC-AUC is 0.8901 and PR-AUC 0.7027** (CV 0.8934 / 0.7141). Removing them costs 0.0339 ROC-AUC on hold-out (95% CI 0.0302–0.0381) and about 0.11 PR-AUC.

**Why capital-gain is a near-target proxy:**
- It is a *component of the same-year income* that the target measures (profile.md). The plan's survey-time rule allows it, but it is the closest thing to a proxy.
- On the training split, capital-gain ≥ 7,000 is 98.8% positive (1,617 / 1,636), which covers 17.3% of all positives (eda.md).
- **The 99,999 top-code** marks 244 rows in the full data (profile.md). All 202 such training rows are positive, and the next largest value is 41,310 (eda.md). Any record at the cap is effectively labelled >50K.
- It is not a perfect global separator: raw single-column AUC is 0.606 for capital-gain and 0.552 for capital-loss (audit_pre.json).

Read 0.8901 as the score of a model that predicts from demographics and employment alone.

## 8. Integrity
*(Sources: [audit_pre.json](audit_pre.json), [audit_pre.md](audit_pre.md), [audit_post.json](audit_post.json), [audit_post.md](audit_post.md), [verdicts/](verdicts/), [holdout_lock.json](holdout_lock.json), [holdout_log.jsonl](holdout_log.jsonl))*

### 8.1 Anti-reward-hacking measures

| measure | how it was enforced | evidence |
|---|---|---|
| **No leakage (Pipeline)** | Every learned step (capital bands, splines, imputation, scaling, one-hot, rare grouping) is inside one sklearn Pipeline and refit per CV fold | `pipeline_encapsulation` pass (audit_pre/post.json); shuffled-label probes 0.498 (audit_pre.json), 0.5013 (audit_pre.md), 0.5015 (features.md) |
| **Stratified split, frozen once** | Stratified 80/20, seed 42, test_hash recorded | train/test positive-rate gap 0.0000; adversarial validation AUC 0.499 (audit_pre.json) |
| **Baselines** | `baseline_dummy_prior` and `baseline_logreg` scored in CV and on hold-out | dummy 0.5000; the selected model *is* the logreg baseline |
| **Multiple metrics** | ROC-AUC, PR-AUC, accuracy, balanced accuracy, precision, recall, F1, Brier, log-loss, confusion matrix | §6.1, §7 |
| **One-shot hold-out** | Guardrail lock and log; exactly one `evaluate_on_holdout` call; model and threshold taken from selection.json | `holdout_used_once` pass; 1 log line at 2026-12-07T04:33:37Z (holdout_log.jsonl, audit_post.md E1) |
| Selection rule recorded before scoring | R1–R4 in the 04_model.py docstring | re-applied independently, same pick (audit_pre.md); *timing not provable from the files* (§6.4) |
| Honest optimism checks | Nested CV; fresh repeated folds | 0.9285 ± 0.0030; 0.9280 ± 0.0031 |
| Leakage alarm | CV > 0.95 is treated as a leak | max CV 0.9301 |
| No labels on disk | No per-row predictions or labels saved | audit_post.md E7 |
| Guardrail code untouched | `src/dsagents`, `tests` match the last commit | `guardrail_code_untouched` pass (both audits) |

### 8.2 Pre-hold-out audit: verdict **go**
*(audit_pre.json, audit_pre.md, verdicts/05_audit_pre.json)*

| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified; train/test positive-rate gap 0.0000 |
| known_leaky_columns | critical | pass | no known post-outcome columns |
| pipeline_encapsulation | critical | pass | preprocessing inside an sklearn Pipeline |
| **cross_split_duplicates** | major | **warn** | 2 test rows (0.02%) have features identical to a train row; negligible |
| single_feature_probe | critical | pass | strongest raw column `relationship` AUC 0.778 |
| shuffled_label_probe | critical | pass | 0.498 (must be ≤ 0.6) |
| adversarial_validation | major | pass | train-vs-test AUC 0.499 |
| baseline_beaten | major | pass | baseline_logreg 0.928 vs dummy 0.500 |
| holdout_untouched | critical | pass | hold-out not yet used |
| guardrail_code_untouched | critical | pass | guardrail code matches last commit |

Non-blocking warnings and caveats from the pre-audit (audit_pre.md):
1. **cross_split_duplicates warn.** 2 test rows (0.02%) match a training row's features.
2. **Rule-before-results not provable from the files.** See §6.4.
3. **`train_test_split` import in 04_model.py.** It is used only in SMOKE mode on the training split, with output forced outside `runs/adult`. That breaks the "only inside dsagents" convention, but it is not a leak.
4. **01_profile.py describes the full 48,842-row dataset before the split.** This is descriptive only and produced no feature parameters.
5. **Stage-3 feature choices sit outside the nested loop.** The 16 capital bands, the ≥ 25-row leaves and `min_frequency` were chosen on the same training-split CV. Optimism is ≤ about 0.001.
6. **The R3 tie-break is noise-level.** `baseline_logreg` 0.92816 vs `logreg_default__full` 0.92815; either is acceptable.
7. **The capital-gain/loss proxy caution stands.** The conservative no_capital figure must be reported with the headline (done in §7.2).

### 8.3 Post-hold-out audit: verdict **go**
*(audit_post.json, audit_post.md, verdicts/07_audit_post.json)*

| check | severity | status | detail |
|---|---|---|---|
| split_integrity | critical | pass | frozen split verified; gap 0.0000; test_hash matches split.json, audit_pre.json and the hold-out log |
| known_leaky_columns | critical | pass | no known post-outcome columns |
| pipeline_encapsulation | critical | pass | preprocessing inside an sklearn Pipeline |
| **cross_split_duplicates** | major | **warn** | 2 test rows (0.02%) identical to a train row (unchanged) |
| single_feature_probe | critical | pass | `relationship` AUC 0.778 |
| shuffled_label_probe | critical | pass | 0.498 (≤ 0.6) |
| adversarial_validation | major | pass | train-vs-test AUC 0.499 |
| baseline_beaten | major | pass | baseline_logreg CV 0.928 vs dummy 0.500 |
| holdout_used_once | critical | pass | exactly one log entry; the final model on test is the CV selection |
| guardrail_code_untouched | critical | pass | `src/dsagents`, `tests` match the last commit |

Extra post-audit checks (audit_post.md E1–E7):
- Single use and chronology: selection.json predates the hold-out log by 491 s.
- No re-selection, and the threshold reproduces from training OOF (0.39, F1 0.7287).
- Confusion counts reconcile for all 4 models (sum 9,758, 2,336 positives).
- Per-group metrics reconcile with the overall confusion (TP 1,706, predicted positives 2,439).
- Plausibility against CV is covered in §7.1.
- No labels on disk.

Non-blocking warnings from the post-audit (audit_post.md "Minor notes"):
1. **cross_split_duplicates warn**, as in the pre-audit (2 rows, 0.02%).
2. **holdout.md was hand-edited after the run.** About 41 s after stage 6 wrote it, an "Interpretation" section was added. It is disclosed in the text and its numbers match the JSONs.
3. **The 2-SD PR flag in holdout_summary.json uses the fold-level CV SD.** The test-size sampling SD is the better yardstick, and under it both gaps are within 2 SD.
4. **One causal phrase in holdout.md overreaches.** Interpretation item 7 says the score distributions "reflect the 1994 pay gaps". Descriptive per-group metrics cannot show that. This report does not repeat the claim (§9).
5. **`selection.json` still reads `"holdout_used": false`.** That is by design: stage 6 must not edit it, and the lock and log are the authoritative record.
6. **Optional fitted-model pickle path.** 06_holdout.py has an optional `ADULT06_FITTED_PICKLE` path. No such file exists in `runs/adult`.
7. **The rule-before-results caveat** carries over from the pre-audit (§6.4).

All stage verdicts (01–07) are **go** ([verdicts/](verdicts/), [agent_log.md](agent_log.md)).

## 9. Limitations and ethics
*(Sources: [holdout_groups.json](holdout_groups.json), [holdout.md](holdout.md), [eda.md](eda.md), [features.md](features.md), [audit_post.md](audit_post.md))*

**Per-group metrics of the selected model** (hold-out, threshold 0.39; [Fig 19](figures/fig19_holdout_groups.png)).
- These are **descriptive only**: nothing was tuned or re-selected on them.
- \* marks groups with fewer than 50 positives, whose metrics are noisy.

| attribute | group | n | positives | base rate | pred. pos. rate | recall | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| sex | Male | 6,526 | 2,000 | 0.3065 | 0.3256 | 0.7465 | 0.7026 | 0.9064 |
| sex | Female | 3,232 | 336 | 0.1040 | 0.0972 | 0.6339 | 0.6783 | 0.9371 |
| race | White | 8,376 | 2,120 | 0.2531 | 0.2665 | 0.7373 | 0.7003 | 0.9211 |
| race | Black | 923 | 108 | 0.1170 | 0.1073 | 0.6296 | 0.6869 | 0.9544 |
| race | Asian-Pac-Islander | 291 | 89 | 0.3058 | 0.3299 | 0.7303 | 0.6771 | 0.8810 |
| race | Amer-Indian-Eskimo * | 93 | 9 | 0.0968 | 0.0538 | 0.4444 | 0.8000 | 0.8664 |
| race | Other * | 75 | 10 | 0.1333 | 0.0933 | 0.6000 | 0.8571 | 0.9600 |
| overall | – | 9,758 | 2,336 | 0.2394 | 0.2499 | 0.7303 | 0.6995 | 0.9241 |

What the table shows (description, not cause):
- At one global threshold, recall is lower for women than for men (0.634 vs 0.747), and lower for Black than for White respondents (0.630 vs 0.737).
- In this sample, the groups with lower recall are also the groups with lower base rates.
- For sex, positive-prediction rates are close to base rates: women 0.097 vs 0.104, men 0.326 vs 0.307.
- Within-group ROC-AUC is not lower for women (0.937) or Black respondents (0.954) than overall.
- These metrics do **not** show *why* the recall gaps exist. The post-audit flagged a causal "pay gap" explanation as overreaching (audit_post.md note 3).
- Amer-Indian-Eskimo (9 positives) and Other (10 positives) are too small to interpret, and that includes their ROC-AUC.

Further limitations:
- **Sensitive attributes are kept as inputs, and removing them would not remove the information.**
  - Dropping `sex` and `race` costs only 0.0010 CV ROC-AUC (0.9282 → 0.9272; cv_results.csv).
  - Sex is recoverable from relationship alone (AUC 0.866) and from all other features (**AUC 0.936**) (eda.md).
  - So "fairness through unawareness" would not work here. Per-group reporting is the control the plan chose.
- **Historical data.** The data is a 1994 US Census extract. Its income labels and attribute distributions are three decades old and reflect the society and data-collection choices of that time. The model should not be used to make or inform decisions about individuals.
- **Target proxy.** About 0.034 of the ROC-AUC depends on capital-gain/capital-loss, which are parts of the income being predicted (§7.2).
- **Threshold.** 0.39 maximises OOF F1. Other operating points trade precision for recall: at 0.5, recall is 0.637 and precision 0.770 (holdout_summary.json).
- **The simpler model was chosen.** HGB is slightly but consistently better (§6.3).
- **Process caveats.** The rule's timing is not provable from the files (§6.4). The stage-3 band choices sit outside the nested loop (§8.2 item 5).
- **Environment.** `import dsagents` failed from the venv because macOS kept setting the hidden flag on the venv's `.pth` files. All scripts were run with `PYTHONPATH=src:runs/adult`, which loads the same committed source.

## 10. Agent trace
The full stage-by-stage trace with UTC timestamps, agents and verdicts is in **[agent_log.md](agent_log.md)**. Every stage from `00_plan` to `07_audit_post` was **go**. The per-stage reasons are in [verdicts/](verdicts/). See also the [model card](model_card.md).
