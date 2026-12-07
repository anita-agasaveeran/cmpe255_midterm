# Adult: data profile (stage 1, descriptive only)

**Source and shape.** OpenML `adult` v2, loaded with `load_dataset("adult")`. The raw data has 48,842 rows. 52 exact duplicates (same features and label) were removed, leaving **48,790 rows × 14 features**. No columns are flagged as leaky in `SPECS`, so none were dropped. The target `class` (1 = >50K) has no missing values and is binary. **Positive rate is 23.94%** (11,681 rows), which counts as imbalanced under the <35% rule. Use ROC-AUC as the primary metric, report PR-AUC alongside it, and do not rely on accuracy.

**Missing values ('?' converted to NaN).** Only three columns have missing values: `workclass` 2,795 (5.73%), `occupation` 2,805 (5.75%) and `native-country` 856 (1.75%). In total, 3,615 rows (7.41%) have at least one gap. The gaps cluster:
- 2,749 rows miss both workclass and occupation.
- 810 rows miss only native-country.
- 46 rows miss all three.
- 10 rows miss only occupation. All 10 have `workclass = Never-worked`, so occupation is structurally not applicable for them.

Treat missing as its own category inside the pipeline instead of dropping rows. The co-missingness may carry information. No column is >50% missing.

**Duplicates and label conflicts.** After exact deduplication, **5 groups (10 rows)** have identical features, `fnlwgt` included, but opposite labels. That is irreducible label noise, 0.02% of rows, and negligible. If `fnlwgt` is removed, 11,097 rows (22.7%) gain an exact feature twin (7,351 extra duplicate rows). Deduplication was done with `fnlwgt` included, so such twins can fall on both sides of the split. They are separate census records, so this is not leakage. The auditor should still know about it.

**fnlwgt.** This is a census sampling weight (how many people the record represents), not an attribute of the person. It ranges from 12,285 to 1,490,400 and has 28,523 distinct values (unique ratio 0.58, the only high-cardinality column). Its right skew is 1.44. It is not ID-like, but it has no causal meaning for income. Recommendation: exclude it by default and test including it as an ablation. Optionally it could be used as a `sample_weight`, but the plan does not ask for that.

**education vs education-num.** These two columns map **exactly one-to-one** (16 levels: Preschool=1 … Doctorate=16). Keep one of them: `education-num` as an ordinal, or `education` one-hot, not both.

**Zero inflation and top-coding.**
- `capital-gain` is 0 in 91.73% of rows (median 7,298 when non-zero).
- `capital-loss` is 0 in 95.32% of rows (median 1,887 when non-zero).
- No row has both non-zero.
- `capital-gain` is top-coded at 99,999 (244 rows). `hours-per-week` has 137 rows at 99 and `age` has 54 at 90, both likely caps.

Suggested handling: a log1p transform or a non-zero flag, or tree models.

**Rare levels.**
- `native-country` has 41 levels. United-States accounts for 91.4% of non-missing values. 15 levels are each below 0.1% of rows and 17 have fewer than 50 rows; `Holand-Netherlands` has a single row.
- Other rare levels: `workclass` Without-pay (21) and Never-worked (10), `marital-status` Married-AF-spouse (37), and `occupation` Armed-Forces (15).

Use `handle_unknown="ignore"` and/or group rare levels into an "Other" level, fitted on training folds only.

**Constant or ID-like columns.** None. The largest top-value share is native-country at 91.4%.

**Leakage and target proxies.**
- No column is recorded after the outcome.
- Two columns hit the name-pattern check, and both are false positives. `workclass` matches "class", but it is the employer type. `marital-status` matches "status", but it is a demographic at survey time. Both are justified.
- **Soft caution:** `capital-gain` and `capital-loss` are *components of the same year's income* the target measures. They are standard Adult features and allowed under the plan's survey-time rule, but they are the closest thing to a target proxy. Capital-gain = 99,999 especially is suspicious. The auditor should run an ablation with and without them.
- `relationship` almost duplicates `sex` and `marital-status`. Husband is 19,702 male and 1 female; Wife is 2,308 female and 3 male. Husband and Wife appear almost only under married statuses. Dropping `sex` therefore does not remove sex information from the model, which matters for the fairness reporting.

No relationships between features and the target were computed here. That happens in EDA, on the training split only.
