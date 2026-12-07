---
name: holdout-split
description: Freeze a stratified train/test hold-out split once, before EDA or modeling, and hand every later stage only the training rows. Use right after data profiling, or whenever someone is about to look at data relationships without a split in place.
---

# Hold-out Split

The split comes **before** EDA, so nothing we "learn" from the data has seen the test rows.

## Procedure
Write and run `runs/<dataset>/01_split.py`:
```python
from dsagents import load_dataset, make_holdout_split
X, y, _ = load_dataset(DATASET)
rec = make_holdout_split(X, y, RUN_DIR, test_size=0.2, seed=SEED)  # stratified on y
print(rec["n_train"], rec["n_test"], rec["positive_rate_train"], rec["positive_rate_test"], rec["test_hash"])
```
`make_holdout_split` writes `split.json` (indices, test-index SHA-256, data fingerprint).
Calling it again with different settings raises `SplitIntegrityError`. **That error is the point**:
it stops anyone from re-rolling the split to get a better test score.

## How later stages get data
- Training rows: `X_train, y_train = load_train(X, y, RUN_DIR)`.
- Test *features* only (adversarial validation in the audit): `load_test_features(...)`.
- Test *labels*: only `dsagents.holdout.evaluate_on_holdout`, used once by the evaluator.

## Hard rules
- Never use `train_test_split` yourself, slice `split.json` by hand, or read `test_idx` to get labels.
- Never delete `split.json` to start over. If the data genuinely changed, stop and tell the
  orchestrator. That needs a new run directory and a note in the report.

## Verdict
Add the split summary (sizes, positive rates, test hash) to `verdicts/01_data.json`. If the
train and test positive rates differ by more than 2 percentage points, give `stop`.
