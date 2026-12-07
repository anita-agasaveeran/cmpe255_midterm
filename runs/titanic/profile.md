# Titanic: data profile (stage 1)

**Source.** OpenML `titanic` v1, loaded with `dsagents.load_dataset("titanic")`. 1,309 rows, and 0 exact
duplicates removed. The known post-outcome columns `boat` (lifeboat) and `body` (body ID number) were
dropped by the loader. That leaves 11 feature columns: `pclass, name, sex, age, sibsp, parch, ticket,
fare, cabin, embarked, home.dest`. The full per-column table is in `profile.csv`.

**Target.** `survived` is binary with no missing values. The positive rate is 38.2% (500 / 1,309). This
is not imbalanced by the < 35% minority rule, but it is skewed enough that accuracy alone misleads, so
ROC-AUC stays the primary metric.

**Missing data.**
- `cabin` is 77.5% missing (> 50%). Keep it only as a derived signal (has-cabin flag or deck letter), not raw.
- `home.dest` is 43.1% missing and `age` is 20.1% missing. Both need imputation inside the pipeline.
- `fare` (1 row) and `embarked` (2 rows) are nearly complete.

**Constant / near-constant.** None. The highest top-value share is 76.6% (`parch` = 0).

**ID-like / high cardinality.**
- `name` has 1,307 unique values out of 1,309 rows. It is ID-like, so do not use it raw because the model
  could memorise it. The honorific (Mr/Mrs/Miss/Master…) can be extracted as a feature.
- `ticket` has 929 unique values (71% of rows). It is high-cardinality and close to ID-like. Shared
  tickets show travel groups, so use derived features (group size, prefix) at most.
- `cabin` (186) and `home.dest` (369) also have many levels. A one-hot encoder needs a category cap.

**Leakage review.**
- `boat` and `body` are confirmed post-outcome columns and are already removed (`meta["notes"]`).
- No remaining column name contains the target or a post-outcome term (survive, rescue, fate, status…).
- Soft caution: `home.dest` comes from passenger lists that were compiled partly after the disaster. Its
  meaning is pre-boarding, so it is allowed, but the stage-4 audit should check it with the single-feature
  probe. Group features from `ticket`/`name`/`cabin` can leak family outcomes across the split if they are
  computed on all rows, so they must be fitted on training folds only.

**Profiling is descriptive.** No target-vs-feature relationships were computed here. That analysis is
EDA, and EDA runs on the training split only.
