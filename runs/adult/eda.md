# Adult: exploratory data analysis (stage 2, training split only)

**Scope.** Only the **39,032 training rows** from `load_train(X, y, "runs/adult")` were used (9,345 positives,
base rate **0.2394**). The 9,758 hold-out rows were never loaded into a variable. Script: `02_eda.py`, run with
`PYTHONPATH=src .venv/bin/python runs/adult/02_eda.py`. Every number below is in `eda_summary.json`. Nothing was
imputed, encoded, dropped or saved for modeling. All CV numbers come from 5-fold stratified CV (seed 42) on the training split, with every
transform inside a Pipeline. Rates come with counts and 95% Wilson CIs (in the JSON), and levels with n < 30 are marked *small*.
Supporting segmentation and outlier analysis: [segments.md](segments.md).

> Environment note: as in stage 1, scripts were run with `PYTHONPATH=src` because the venv `.pth` file is hidden.
> The venv was not modified.

## 1. Univariate distributions ([Fig 1](figures/fig01_numeric_distributions.png), [Fig 2](figures/fig02_categorical_counts.png))
- **capital-gain** is 0 in **91.78%** of rows (skew 11.79, kurtosis 149). The non-zero values (n=3,210, median 7,298)
  sit on only 121 distinct values, and the top 10 values cover 55.6% of them (15,024 ×407, 7,688 ×323, 7,298 ×295, 99,999 ×202).
  So it behaves like a coded or bracketed variable rather than a continuous amount.
- **capital-loss** is 0 in **95.24%** of rows (skew 4.51). The non-zero values (n=1,856, median 1,887) cluster at 1,902 ×249,
  1,977 ×213 and 1,887 ×192. log1p does not fix the skew of either column (log1p skew 3.12 and 4.26), because the problem is the point mass at zero.
- **age** is mildly right-skewed (skew 0.55, median 37, range 17–90). **fnlwgt** has skew 1.47; log1p gives −0.84.
  **education-num** has a median of 10 (HS-grad = 9 is the mode).
- **hours-per-week:** **46.8%** of rows are exactly 40. The IQR is only 5 (40–45), so IQR rules flag 27.7% of rows (see §5).
- **Categoricals:** Private is 27,088 of 39,032 workclass values. Male 26,088 / Female 12,944. Race: White 33,338, Black 3,760,
  Asian-Pac-Islander 1,226, Amer-Indian-Eskimo 377, Other 331. Married-civ-spouse 17,856, Never-married 12,888.

## 2. Missingness ([Fig 3](figures/fig03_missingness.png))
| column | missing (n, %) | P(>50K) if missing | P(>50K) if present |
|---|---|---|---|
| workclass | 2,233 (5.72%) | **0.0945** [0.083, 0.107] | 0.2482 [0.244, 0.253] |
| occupation | 2,241 (5.74%) | **0.0942** [0.083, 0.107] | 0.2483 [0.244, 0.253] |
| native-country | 674 (1.73%) | 0.2507 [0.220, 0.285] | 0.2392 [0.235, 0.244] |

- **Patterns:** workclass+occupation missing together in 2,198 rows (rate 0.094), native-country only in 639 (0.258),
  all three in 35 (0.114), and occupation only in 8 (0/8 positive, *small*). All 8 occupation-only rows have
  `workclass = Never-worked`, so occupation is structurally not applicable for them.
- The workclass+occupation-missing rows are **people outside the labour force**. 31.2% are aged ≤ 22 (vs 10.9% of
  others) and 26.7% are aged ≥ 60 (vs 7.2%). Median hours are 36 vs 40. Missingness is therefore informative (positive
  rate falls by 2.6×) and should stay visible as its own level. This is not MCAR.
- native-country missingness carries **no signal** (0.251 vs 0.239, the CIs overlap).

## 3. Target relationships ([Fig 4](figures/fig04_rate_by_category.png), [Fig 5](figures/fig05_numeric_by_class.png), [Fig 6](figures/fig06_capital_caps_fnlwgt.png), [Fig 7](figures/fig07_mutual_info.png))
- **relationship:** Wife 0.474 (n=1,873), Husband 0.449 (15,726), Not-in-family 0.103 (10,039), Unmarried 0.057 (4,119),
  Other-relative 0.034 (1,200), Own-child **0.015** (6,075).
- **marital-status:** Married-civ-spouse **0.447** (17,856), Married-AF-spouse 0.357 (n=28, *small*), Divorced 0.102,
  Married-spouse-absent 0.090, Widowed 0.089, Separated 0.063, Never-married 0.045 (12,888).
- **education-num** rises almost monotonically: 1 → 0.016 (n=63), 9 (HS-grad) → 0.159 (12,672), 13 (Bachelors) → 0.412
  (6,406), 14 → 0.552, 15 → 0.741 (649), 16 → 0.741 (464). Ranks 3–8 are flat at 0.047–0.077. Cohen's d = 0.83, Spearman with y = 0.33.
- **occupation:** Exec-managerial 0.481 (4,901), Prof-specialty 0.452 (4,913), … Other-service 0.042 (3,919),
  Priv-house-serv 0.011 (184). Armed-Forces 0.417 has n=12 (*small*).
- **workclass:** Self-emp-inc 0.547 (1,330), Federal-gov 0.394 (1,137), Private 0.219 (27,088), missing 0.094.
  Without-pay 2/20 and Never-worked 0/8 are *small*.
- **age** follows an inverted U ([Fig 6](figures/fig06_capital_caps_fnlwgt.png)): 17–20 **0.0014** (n=2,874), 21–25 0.030, 31–40 0.281,
  41–50 **0.382** (8,327), 51–60 0.363, 61–70 0.259, 71–89 0.173. Cohen's d = 0.56 (0.65 on log1p).
- **hours-per-week** is non-linear: 1–20 0.068 (3,574), exactly 40 0.212 (18,265), 46–50 0.425, 51–60 0.437, then
  it **falls** to 0.360 at 61–98 and 0.286 at 99 (n=112). d = 0.55.
- **capital-gain** shows a sharp step ([Fig 6](figures/fig06_capital_caps_fnlwgt.png)). The 0 band has rate 0.205 (35,822). The 1–3k band has **0 positives out of 562**.
  3k–5k is 0.324 (685) and 5k–7k is 0.459 (327). For **≥ 7,000 the rate is 0.988 (1,617 / 1,636), which is 17.3% of all positives**.
  99,999 is 202/202. Non-zero overall is 0.620 (n=3,210).
- **capital-loss** is non-monotonic: 1.5k–1.8k 0.072 (475), **1.8k–2k 0.866 (806)**, 2k–2.5k 0.384 (354), >2.5k 0.686 (n=51).
  No row has both capital columns non-zero, and when both are zero the rate is 0.189 (33,966).
- **native-country:** among levels with n ≥ 100, India 0.429 (119), England 0.386 (101), Canada 0.331 (145), US 0.245 (35,006),
  Puerto-Rico 0.113 (150), El-Salvador 0.056 (125), **Mexico 0.051 (759)**.
- **Interactions ([Fig 5](figures/fig05_numeric_by_class.png))**
  - *education × marriage:* at education-num 13 (Bachelors), married-civ 0.673 (n=3,278) vs not 0.139 (3,128). At 9 (HS-grad), 0.311 (5,796) vs 0.030 (6,876). The marriage gap is multiplicative, not additive.
  - *age × sex:* the male–female gap widens with age. 25–34: 0.201 vs 0.099. 45–54: **0.484 vs 0.175**.
- **Mutual information ([Fig 7](figures/fig07_mutual_info.png)), kNN estimator, mean of 3 seeds:** relationship 0.115 > marital-status 0.109
  > capital-gain 0.081 > age 0.066 ≈ education-num 0.066 ≈ education 0.064 ≈ occupation 0.064 > hours 0.045 > capital-loss 0.037
  ≈ fnlwgt 0.037 > sex 0.025 > workclass 0.015 > native-country 0.006 ≈ race 0.006.
  - A plug-in cross-check on 20 quantile bins gives the same order, with **fnlwgt at 0.001**, not 0.037. The kNN value for fnlwgt is an artifact of exact ties (§4). It falls from 0.036 at k=3 to 0.013 at k=10 and 0.003 at k=50. With y permuted it is 0.001.

## 4. Correlation and redundancy ([Fig 8](figures/fig08_correlation_redundancy.png))
- **education vs education-num:** an exact 1:1 map on the training split (Cramér's V = 1.0). Dropping the `education` string changes
  CV ROC-AUC by +0.0002 (HGB 0.9283 → 0.9285) and −0.0001 (logreg 0.9074 → 0.9073). **Keep `education-num` only.**
- **Numerics are nearly uncorrelated with each other** (Spearman |ρ| ≤ 0.16, e.g. hours–education-num 0.16, age–hours 0.15).
  Linear redundancy is not a concern there.
- **Categorical redundancy (Cramér's V):** relationship–sex **0.648**, marital-status–relationship 0.488, marital-status–sex 0.458,
  occupation–sex 0.424, race–native-country 0.400, workclass–occupation 0.400.
  - Husband/Wife rows are 99.85% Married-civ-spouse, and 98.4% of Married-civ-spouse rows are Husband/Wife. relationship ⊃ marital-status for married people.
  - Husband is 15,725 male / 1 female and Wife 1,871 female / 2 male.
- **fnlwgt** is a sampling weight with no smooth signal: Spearman with y is −0.006, decile rates range 0.217–0.259 with overlapping CIs
  ([Fig 6](figures/fig06_capital_caps_fnlwgt.png)), single-feature AUC 0.531, and Cohen's d −0.01.
  - However, 22,145 rows share an exact fnlwgt value with another row (7,798 groups), and within those groups sex is identical in 93.8% and race in 94.9%. That fits post-stratification weighting by demographic cells.
  - Tie groups are 59.5% label-pure against 52.4% under a label permutation. So fnlwgt is a weak, memorisable lookup channel for sex and race, not a person attribute.
  - Removing it *improves* HGB slightly (0.9283 → 0.9294) and leaves logreg unchanged (0.9074 → 0.9072).

## 5. Outliers (IQR and |z| > 3 on raw columns; IsolationForest/LOF in [segments.md](segments.md))
| column | IQR flags | \|z\|>3 | verdict |
|---|---|---|---|
| age | 170 high (>78) | 147 | real (older workers; 48 rows at the 90 top-code) |
| fnlwgt | 1,164 high | 409 | real weights; column excluded anyway |
| education-num | 1,424 low (<4.5) | 260 | real (≤ 4th grade); the ordinal scale is fine |
| capital-gain | 3,210 (every non-zero, IQR = 0) | 266 | rule degenerate; real values; 99,999 = top-code |
| capital-loss | 1,856 (every non-zero, IQR = 0) | 1,802 | rule degenerate; real values |
| hours-per-week | 10,821 (IQR = 5 around the 40-h spike) | 539 | rule degenerate; 99 = cap |

- **Top-codes**
  - **capital-gain = 99,999**: 202 rows, all positive. The next largest value is 41,310, so this is a top-code, not an error.
  - **hours = 99**: 112 rows, rate 0.286, in line with the 61–98 band (0.360). 422 rows work ≥ 80 h.
  - **age = 90**: 48 rows, rate 0.229 (CI 0.133–0.365), against only 12 rows aged 85–89. That is heaping at the cap.
- **Decision:** no value looks like a data-entry error. **Keep all rows.** Any clipping or binning happens inside the pipeline. Univariate IQR is not a usable
  outlier rule for three of the six numerics.

## 6. Leakage smell test ([Fig 9](figures/fig09_probe_ablation.png))
- **Single-feature probe:** each feature alone goes through a full HGB pipeline with 5-fold CV ROC-AUC. Max is **relationship 0.781**, then
  marital-status 0.771, occupation 0.730, education / education-num 0.717, age 0.711, hours 0.677, capital-gain 0.621, sex 0.617,
  workclass 0.583, capital-loss 0.560, race 0.536, fnlwgt 0.531, native-country 0.527. **No feature reaches the auditor warn level
  of 0.85.** There is no new leak suspect.
- **capital-gain / capital-loss (the profiler's soft caution).** They are not global separators (AUC 0.62 and 0.56), but capital-gain ≥ 7,000 is a
  near-deterministic rule for a subset: 98.8% positive, 1,636 rows, 17.3% of all positives. This fits them being part of the same-year
  income the target measures. Ablation:

| model (5-fold CV) | ROC-AUC all 14 | ROC-AUC w/o capital-* | PR-AUC all 14 | PR-AUC w/o capital-* |
|---|---|---|---|---|
| HGB (default) | 0.9283 ± 0.003 | **0.8945** ± 0.004 | 0.8296 | **0.7211** |
| logreg (dsagents default prep) | 0.9074 ± 0.003 | 0.8877 ± 0.002 | 0.7686 | 0.6963 |

  - Without them, HGB loses **0.034 ROC-AUC and 0.109 PR-AUC**. Most of the PR-AUC gain comes from the capital-gain ≥ 7k subset.
  - The full model sits at 0.928, inside the plan's credible 0.90–0.93 band and well below the 0.95 alarm.
  - Recommendation: keep them, as the plan allows. The audit should still report the "without capital-*" scores (0.894 / 0.721) as the conservative figure.
- **Other ablations (HGB / logreg ROC-AUC):**
  - minus fnlwgt: 0.9294 / 0.9072
  - minus sex+race: 0.9279 / 0.9064
  - minus sex+race+relationship+marital: 0.8874 / 0.8481

## 7. Fairness context ([Fig 10](figures/fig10_fairness_proxies.png))
- **By sex:** Male **0.303** (7,912 / 26,088) vs Female **0.111** (1,433 / 12,944), a 2.7× ratio.
- **By race:** Asian-Pac-Islander 0.261 (1,226), White 0.254 (33,338), Amer-Indian-Eskimo 0.122 (377), Black 0.122 (3,760),
  Other 0.121 (331). Every group has n ≥ 331. The smallest sex×race cell is Female|Other with n=132 (rate 0.061).
- **The sex gap is mostly a marriage gap.** Among Married-civ-spouse the rates are Female 0.454 (n=1,987) vs Male 0.446 (15,869).
  Among everyone else they are 0.049 (10,957) vs 0.082 (10,219). The marginal gap comes from 84.6% of women not being married-civ (vs 39.2% of men)
  and from the age × sex gap above.
- **Proxies:** sex can be predicted from relationship alone with **AUC 0.866**, from relationship+marital 0.878, and from all other features
  **0.936**. White vs non-White can be predicted from native-country with AUC 0.608 and from all other features 0.784.
  - Dropping `sex` and `race` costs almost nothing (HGB −0.0004) and **does not remove the information**. "Fairness through unawareness" will not work here.
  - The per-group hold-out report in the plan is the right control.

## 8. Feature hypotheses for the feature-engineer (numbered; each must be validated by CV inside the Pipeline)
1. **Drop the `education` string and keep `education-num` as an ordinal.** Evidence: exact 1:1 map (V = 1.0). The ablation Δ is +0.0002 HGB and −0.0001 logreg. The
   rate is monotone in the number (0.016 → 0.741, §3). Optionally collapse ranks ≤ 8 (flat 0.047–0.077) for linear models.
2. **Exclude `fnlwgt` by default** and keep "with fnlwgt" as an ablation only. Evidence: AUC 0.531, Spearman −0.006, binned MI 0.001,
   flat deciles. Removing it slightly helps HGB (+0.0011). Its exact-value ties encode sex (93.8%) and race (94.9%) cells.
3. **Represent capital-gain and capital-loss as bands or flags, not log1p, for linear models.**
   - Logreg ROC-AUC / PR-AUC: raw 0.9074 / 0.7686, **log1p 0.9010 / 0.7421 (worse)**, fixed bands **0.9126 / 0.7921**.
   - The bands used were capital-gain {0, 1–3k, 3–7k, ≥7k} and capital-loss {0, <1.8k, 1.8–2k, ≥2k}.
   - log1p hurts because the 1–3k gain band has 0/562 positives, yet log1p places it near the high bands.
   - Caveat: the band edges were read off the whole training split, so that +0.005 is slightly optimistic. Prefer edges learned inside each fold (a depth-limited tree or
     `KBinsDiscretizer`, or splines) or let tree models handle the raw values.
   - Keep the **"without capital-*" ablation** in the audit (HGB 0.8945 / PR 0.7211).
4. **Keep workclass/occupation missingness as its own level** (the constant `__missing__` imputer in `build_preprocessor` already does this). Optionally add
   a single `not_in_labour_force` flag (workclass missing OR Never-worked OR Without-pay). Evidence: rate 0.094 vs 0.248 (n=2,233). Ages concentrate at ≤ 22 (31.2%) and
   ≥ 60 (26.7%), and median hours are 36. The 8 occupation-only-missing rows are all Never-worked (0/8). native-country missingness has no signal (0.251 vs 0.239), so a
   level is enough there.
5. **Married-civ-spouse flag and a married × education-num interaction for linear models.** Evidence: relationship and marital have the top MI
   (0.115 / 0.109) and the top single-feature AUC (0.781 / 0.771). At Bachelors, married 0.673 vs not married 0.139, and at HS-grad 0.311 vs 0.030, so the effect
   is multiplicative. Note that HGB already reaches 0.928 without this.
6. **Model age as non-linear** (splines, bins, or age + age² for logreg). Evidence: inverted U, from 0.0014 (17–20) to 0.382 (41–50) and down to 0.173 (71–89).
7. **Model hours-per-week as non-linear, plus an `hours > 40` flag.** Evidence: 46.8% sit exactly at 40, and the rate rises to 0.437 (51–60) then falls to 0.360 and 0.286 (99).
   No clipping is needed for trees. For linear models, a spline or bins fitted in-fold.
8. **Collapse rare levels inside the pipeline** (`OneHotEncoder(min_frequency=…)` or an explicit map). native-country has 41 levels, 11 with n < 30 (189 rows,
   Holand-Netherlands n=1). A fixed US / Mexico / Other / missing grouping keeps most of the signal (0.245 / **0.051** / 0.223 / 0.251, all n ≥ 674).
   Also merge Married-AF-spouse (n=28) into Married-civ-spouse, Never-worked (8) + Without-pay (20) into one "unpaid" level, and Armed-Forces (12) into Other. The
   shared `build_preprocessor(max_categories=20)` already lumps native-country down to 20 columns. native-country is a low-priority feature in any case (AUC 0.527, MI 0.006).
9. **Keep the top-coded rows and add no cap flags.** capital-gain = 99,999 (202/202 positive) already falls inside the ≥ 7k band. hours = 99 (n=112) and
   age = 90 (n=48) behave like their neighbouring bands. A cap indicator would duplicate information.
10. **Sensitive-attribute policy (ablation, not tuning).** Keep `sex` and `race` as inputs by default; dropping them costs about 0.0004 AUC, and the information
    survives through relationship (sex AUC 0.866) and all other features (0.936). If the feature-engineer runs a "no sex/race" variant, it should be reported as an
    ablation only, alongside the per-group metrics the plan requires.
11. **Segment features are low priority.** k-means (k = 5) clusters mostly re-encode capital-gain > 0, capital-loss > 0, married men, young never-married people,
    and older low-education people ([segments.md](segments.md)). If cluster distances are tried, they must be a pipeline step that refits per fold, and they must beat
    the baseline by CV.
12. **Scale-sensitive models need the capital columns transformed.** Raw capital-gain reaches |z| = 13.09 after StandardScaler (99,999 against mean 1,090), so for logreg, SVM and kNN
    use the bands or flags (hypothesis 3) instead of raw or log1p values. Tree and boosting models can take raw values.

## Verdict
**go.** No new leak suspect was found: the max single-feature AUC is 0.781, and the full HGB scores 0.928, below the 0.95 alarm. The profiler's capital-* caution is quantified (−0.034 ROC-AUC
and −0.109 PR-AUC without them) and stays an ablation for the auditor. The verdict file is `verdicts/02_eda.json`.
