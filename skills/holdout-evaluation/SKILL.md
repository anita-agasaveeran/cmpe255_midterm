---
name: holdout-evaluation
description: Fit the CV-selected pipeline on the full training split and score it, together with the baselines, on the frozen hold-out set exactly once. Use only after the pre-hold-out audit returned "go".
---

# Hold-out Evaluation (exactly once)

## Preconditions (check these, or refuse)
- `audit_pre.json` exists with `"verdict": "go"`.
- `selection.json` exists. Its `selected_model` and `threshold` are what you evaluate.
- `holdout_lock.json` does **not** exist.

## Procedure
Write and run `runs/<dataset>/06_holdout.py`:
```python
X, y, _ = load_dataset(DATASET)
X_train, y_train = load_train(X, y, RUN_DIR)
sel = json.load(open(RUN_DIR / "selection.json"))
models = {**baseline_models(features=make_features(), seed=SEED), sel["selected_model"]: <same pipeline as in 04_model.py>}
fitted = {name: clone(m).fit(X_train, y_train) for name, m in models.items()}
out = evaluate_on_holdout(fitted, X, y, RUN_DIR, final_model=sel["selected_model"], threshold=sel["threshold"])
```
`evaluate_on_holdout` scores all models in one call, writes `holdout_metrics.json`, appends to
`holdout_log.jsonl` and writes `holdout_lock.json`. A second call raises `HoldoutAlreadyUsedError`.

Then save figures from the fitted final model to `figures/`: the ROC and PR curves and the confusion matrix
at the chosen threshold. Optionally add a calibration curve and permutation importance.

## Interpreting results honestly
- Compare hold-out against CV. A hold-out score inside about 2 CV standard deviations is expected. A large drop
  points to overfitting in selection. A large *gain* is suspicious too.
- Report all metrics, including the bad ones (e.g. Adult recall at 0.5 threshold).

## Hard rules
- Never call `evaluate_on_holdout` twice, and never delete the lock or log to retry.
- Never change `selection.json` after seeing hold-out numbers.
- If something is broken (a crash, the wrong model), stop and report. A fix needs a new run with a fresh
  split, documented in the report.

## Verdict → `verdicts/06_holdout.json`
Always `go` (the number is what it is), unless a precondition failed, in which case `stop`.
