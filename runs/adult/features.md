# Adult: leakage-safe features (stage 3, training split only)

**Files:** `features.py` (module `features`), `03_features_check.py` (sanity check), `03b_feature_ablation.py` → `features_ablation.csv` (paired CV evidence).
Run from the repo root with `PYTHONPATH=src:runs/adult .venv/bin/python <script>`. The scripts touch only the 39,032 training rows from `load_train`. The hold-out is never loaded, and neither script writes `cv_results.csv`.

## API for the modeler
```python
import features as F                       # PYTHONPATH=src:runs/adult; pickles fine in joblib workers
pipe = make_model_pipeline(est, features=F.make_features(), preprocessor=F.make_preprocessor(scale=True))   # linear / SVM / kNN
pipe = make_model_pipeline(hgb, features=F.make_features(), preprocessor=F.make_preprocessor(scale=False))  # trees
F.FEATURE_SETS  # {"base", "full", "full_unsupervised", "full_bands_only", "no_capital", "no_sex_race"}
```
| set | what it is | use |
|---|---|---|
| `base` | drop `fnlwgt` and the `education` string, nothing else (stateless) | floor / reference |
| **`full`** | base + in-fold capital bands (raw capital kept) + in-fold age and hours splines | **selected** |
| `full_unsupervised` | full, but the capital band edges are quantiles of the non-zero values, so no feature step reads `y` | reviewer option (costs logreg −0.007) |
| `full_bands_only` | full with raw capital columns dropped after banding (EDA H12; max \|z\| falls from 13.09) | SVM / kNN; same as full for logreg |
| `no_capital` | full without capital-gain/capital-loss | **conservative ablation for the auditor** |
| `no_sex_race` | full without sex and race | **ablation only** (H10) |

`make_preprocessor(scale, min_frequency=10)`: median imputation with a missing indicator, plus StandardScaler if `scale`; for categoricals, a constant `__missing__` level then one-hot, with levels seen fewer than 10 times in the training fold grouped into an "infrequent" column. It is defined in `features.py`; `src/dsagents/` is unchanged.

## Leakage controls
- **Learned in `fit`, refit per fold:** the capital band edges (`CapitalBinner.edges_`), spline knots (`SplineExpand.splines_`), imputation medians, scaler statistics, one-hot categories and rare-level grouping. The k-means centroids for H11 are also learned this way, but H11 was not selected. **No band edge or knot is hard-coded from the EDA.**
  - The two CV training folds checked learn different capital-gain edges: fold 0 cuts at 7,436.5, fold 1 at 6,389 and 6,618.5. The edges are therefore really refit per fold.
  - `transform()` does not change the learned state (asserted).
- **Only one feature step reads `y`:** `CapitalBinner(method="tree")`, which is supervised discretisation fit on the training fold's non-zero values.
  - The zero band is fixed because of the point mass at 0 (92% / 95% of rows), not because of the target.
  - **Permuted-label test:** with `y` shuffled, the full pipeline's CV ROC-AUC is **0.5015 ± 0.0035**. Nothing leaks from the validation rows.
- **Fixed maps:** the only fixed maps are semantic merges (Married-AF→Married-civ, Never-worked/Without-pay→Unpaid). They are off in `full`. The EDA's target-rate-driven US/Mexico/Other country map is only an opt-in ablation.
- **Sanity check (`03_features_check.py`):** the fit on the training split succeeds. The design matrix is 39,032 × 136 with 0 NaN/inf. `fnlwgt` and `education` do not reach the model. Unseen, missing and out-of-range values still score. The logreg train/CV ROC-AUC gap is 0.0018, and the HGB gap is 0.014.

## CV of the feature sets (5-fold stratified, seed 42, `cross_validate_models`, from `03_features_check.py`)
| set | logreg ROC-AUC | logreg PR-AUC | HGB ROC-AUC | HGB PR-AUC |
|---|---|---|---|---|
| base | 0.9072 ± 0.0028 | 0.7680 | 0.9294 ± 0.0029 | 0.8315 |
| **full** | **0.9282 ± 0.0031** | **0.8266** | **0.9301 ± 0.0033** | **0.8323** |
| full_unsupervised | 0.9212 | 0.8111 | 0.9291 | 0.8310 |
| full_bands_only | 0.9281 | 0.8268 | 0.9292 | 0.8295 |
| no_capital (conservative) | 0.8934 | 0.7135 | 0.8943 | 0.7194 |
| no_sex_race (ablation) | 0.9272 | 0.8254 | 0.9295 | 0.8311 |

Everything sits below the 0.95 alarm.

**Logreg on `full` (0.928) beats the plan's "logreg ≈ 0.90" expectation.** The whole gain comes from representing capital-gain/capital-loss with fine in-fold bands:
- Removing the bands costs logreg −0.0157 ROC-AUC and −0.045 PR-AUC.
- The capital ≥ 7k step is the near-deterministic subset the EDA described (98.8% positive).
- The permuted-label test and the small train/CV gap show this is not a leak. The capital-* caution itself still applies, so the auditor should report `no_capital` as the conservative figure.

For trees, `full` adds only +0.0007 over `base` (ROC on 14/15 folds, PR on 12/15). The modeler may treat `base` and `full` as equivalent for HGB.

## Per-hypothesis evidence (paired RepeatedStratifiedKFold 5×3, seed 42; `features_ablation.csv`)
Δ is the paired mean difference against `full` over 15 folds, written as ROC / PR. "w" is the number of folds (out of 15) where the variant beats `full`.

**Selection rule:** a hypothesis enters `full` only if it meets both conditions:
- it raises logreg ROC-AUC or PR-AUC by ≥ 0.0005 on ≥ 12/15 folds;
- it does not lower HGB by ≥ 0.0005 on ≥ 12/15 folds.

H2 is the one policy exception (see its row).

| # | hypothesis (eda.md §8) | implemented? | stateless / stateful | CV evidence (Δ vs full; logreg \| HGB) | decision and why |
|---|---|---|---|---|---|
| 1 | Drop the `education` string, keep `education-num`; optionally collapse ranks ≤ 8 | yes (`drop_education`); collapse as `edu_floor=8` | stateless | +education: +0.0001 / +0.0002 (w 9) \| +0.0001 / +0.0002 (w 9). edu_floor8: −0.0006 / −0.0007 (w 1) \| −0.0000 / +0.0001 | **Drop the string** (no measurable value, exact 1:1 duplicate). **Rank collapse rejected**: it hurts logreg on 14/15 folds. |
| 2 | Exclude `fnlwgt`; keep "with fnlwgt" as an ablation | yes (`drop_fnlwgt`) | stateless | +fnlwgt: +0.0001 / +0.0005 (w 12 / 13) \| −0.0003 / −0.0005 (w 4 / 5) | **Excluded (policy).** Logreg PR is borderline +0.0005, while HGB is consistently worse. The plan excludes it as a sampling weight, and its exact-value ties encode sex (93.8%) and race (94.9%). |
| 3 | Capital-gain and capital-loss as bands, not log1p; edges learned in-fold | yes (`CapitalBinner`: tree edges on the training fold's non-zero values; 0 is its own band; ≤ 16 bands, ≥ 25 rows per band; raw kept) | **stateful** (edges in `fit`; uses training-fold `y`) | no bands: −0.0157 / −0.0452 (w 0) \| −0.0011 / −0.0017 (w 0). log1p, no bands: −0.0220 / −0.0696 (w 0) \| −0.0011 / −0.0017. Quantile (unsupervised) bands: −0.0069 / −0.0158 (w 0) \| −0.0010 / −0.0015 (w 0). Band count (the EDA's 4–6 bands = `bands6_leaf50`): −0.0068 / −0.0129; 12 bands: −0.0018; 16 bands with a 50-row floor: −0.0017; 24 bands with a 25-row floor: +0.0001 / +0.0003 (saturated) | **Selected.** This is the largest single gain for logreg and also helps HGB on 15/15 folds. log1p confirmed worse. **Caveat:** the band count and leaf floor were chosen on these same folds. The gain plateaus by 16/25, and the next settings differ by ≤ 0.0002, so the selection optimism is small, but the modeler's nested CV and the hold-out are the honest check. Conservative `no_capital`: logreg 0.8934 / 0.7137, HGB 0.8944 / 0.7198. |
| 4 | Keep workclass/occupation missing as its own level; optional `not_in_lf` flag | level: yes (constant `__missing__` imputer). Flag: yes (`not_in_lf`) | level: stateful (preprocessor); flag: stateless | +not_in_lf: −0.0000 / +0.0000 (w 7) \| −0.0001 / −0.0001 (w 5) | **Keep the `__missing__` level; reject the flag.** The level already carries the information, and the flag is redundant. |
| 5 | Married flag and married × education-num for linear models | yes (`married`: `is_married`, `married_x_edu`) | stateless | +married: +0.0000 / +0.0000 (w 9) \| −0.0000 / +0.0000 (w 9) | **Rejected.** A multiplicative effect on the rate is roughly additive in log-odds, so logreg with one-hot relationship/marital already captures it. |
| 6 | Non-linear age (splines/bins) | yes (`SplineExpand`: cubic B-spline, knots at training-fold quantiles; raw age kept) | **stateful** (knots in `fit`) | no age spline: −0.0027 / −0.0058 (w 0) \| +0.0002 / +0.0005 (w 9) | **Selected.** It is a clear logreg gain (inverted U), and the HGB difference is within noise (9/15). |
| 7 | Non-linear hours plus an `hours > 40` flag | spline: yes. Flag: yes (`hours_gt40`) | spline: **stateful** (unique quantile knots, robust to the 47% spike at 40). Flag: stateless | no hours spline: −0.0009 / −0.0020 (w 1 / 0) \| +0.0001 / +0.0001 (w 8). +hours_gt40: +0.0001 / +0.0002 (w 13 / 12) \| exactly 0 | **Spline selected. Flag rejected:** it is below the 0.0005 bar because the spline (knot at 40) already covers it. HGB is unchanged because it already splits at 40. |
| 8 | Collapse rare levels inside the pipeline | yes. `OneHotEncoder(min_frequency=10)` is learned per fold. Semantic merges (`semantic_merges`) and the US/Mexico/Other map (`country_group`) are opt-in | min_frequency: **stateful**. Maps: stateless (fixed) | min_frequency None vs 10: identical (Δ 0.0000); 30: −0.0002 / −0.0005 (w 1) \| −0.0002 / −0.0003. +semantic merges: +0.0000 / +0.0000 \| +0.0001 / +0.0003 (w 9). +country_group: −0.0001 / −0.0002 (w 5) \| −0.0000 / +0.0001 | **min_frequency=10 selected** for robustness at no CV cost. It groups the training-fold singletons (Never-worked, Holand-Netherlands n=1), and unseen hold-out levels map to "infrequent". **Fixed maps rejected:** no gain, and the country map was chosen from target rates on the whole training split. |
| 9 | No top-code / cap flags | tested as an ablation (`cap_flags`: capital-gain 99,999, hours 99, age 90) | stateless | +cap_flags: −0.0000 / −0.0000 \| exactly 0 | **Not added**, which confirms the EDA. The 99,999 values already fall in the top capital band. |
| 10 | Keep sex and race; "no sex/race" only as an ablation | yes (`drop_sex_race`; set `no_sex_race`) | stateless | no_sex_race: −0.0009 / −0.0012 (w 2) \| −0.0005 / −0.0006 (w 2) | **Kept in `full`. `no_sex_race` is reported as an ablation only.** Sex stays recoverable from other features (EDA: AUC 0.936), so dropping it is not a fairness control. The per-group hold-out report stays. |
| 11 | Segment/cluster features, low priority | yes (`ClusterDistances`: an internal preprocessor plus k-means k=5, both fit in `fit`) | **stateful** | +clusters5: +0.0002 / +0.0004 (w 14 / 10) \| −0.0006 / −0.0010 (w 2 / 3); fit time ×1.25 (HGB) to ×2.2 (logreg) | **Rejected.** The logreg gain is below the bar, and HGB is worse on 13/15 folds. |
| 12 | Scale-sensitive models need transformed capital columns | yes. Set `full_bands_only` (`capital_keep_raw=False`) | stateful (via H3) | bands only: −0.0001 / +0.0001 (w 5 / 7) \| −0.0008 / −0.0024 (w 2 / 1) | **`full` keeps the raw columns** because HGB needs them; logreg is indifferent. **Use `full_bands_only` for SVM/kNN**: raw capital-gain is still \|z\| = 13.09 in `full` after scaling. |
| – | Skill idea: `capital_net = gain − loss` | no | – | not run | Redundant by construction: no training row has both non-zero (EDA §3), so it is a lossless re-encoding of two columns that are already represented (raw plus bands). |
| – | Run-local preprocessor vs `dsagents.build_preprocessor` | yes (`make_preprocessor`) | stateful | base vs base_shared_prep: +0.0000 \| +0.0001 | Neutral. The local version adds `min_frequency` and a `scale` switch, and is used so that every set shares one preprocessor. |

**Reference points** (same 15 folds; ROC / PR):
- The EDA's raw 14 features with the shared preprocessor score logreg 0.9074 / 0.7688 and HGB 0.9284 / 0.8298.
- `full` scores logreg 0.9281 / 0.8268 and HGB 0.9299 / 0.8323.
- Over the raw 14, that is +0.0207 / +0.0580 for logreg and +0.0015 / +0.0025 for HGB. Every one of the 15 folds favours `full`.

## Notes for later stages
- **Modeler:** compare `base` vs `full` (and `full_bands_only` for SVM/kNN) by CV. For SVC/kNN on 39k rows, subsample or use a kernel approximation.
  - Fit cost: `full` takes about 0.45 s per logreg fit and about 3.5 s per HGB fit (1 thread).
  - The capital-band settings were selected on CV, so the modeler's nested CV or repeated CV with a different seed is the unbiased check.
- **Auditor:** report `no_capital` as the conservative figure (logreg 0.893 / 0.714, HGB 0.894 / 0.719). Report `no_sex_race` as an ablation alongside the per-group hold-out metrics.
  - The single supervised feature step (`CapitalBinner`) passes the permuted-label test (0.5015).
