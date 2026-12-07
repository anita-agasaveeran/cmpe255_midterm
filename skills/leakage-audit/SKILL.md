---
name: leakage-audit
description: Independently audit a modeling run for target leakage and reward hacking — split integrity, pipeline encapsulation, post-outcome columns, single-feature and shuffled-label probes, adversarial validation, baseline comparison, single use of the hold-out set, untouched guardrail code — and issue a go / fix-first / stop verdict. Use before and after hold-out evaluation, or whenever a score looks too good.
---

# Leakage & Reward-Hacking Audit

You are a skeptical reviewer. Judge the **artifacts and code on disk**, not what other agents
claim. A high score is a hypothesis to falsify.

## Inputs
`dataset`, `run_dir`, `stage` (`pre` or `post`), and the selected pipeline (rebuild it from
`features.py` + `selection.json`, the same way as `04_model.py`).

## Procedure
1. Run the automated audit (`runs/<dataset>/05_audit_<stage>.py`):
   ```python
   report = run_audit(X=X, y=y, run_dir=RUN_DIR, model=selected_pipeline, dataset=DATASET, stage=STAGE, seed=SEED)
   ```
   It writes `audit_<stage>.json`. Its checks, by severity:

   | Check | Catches | Severity |
   |---|---|---|
   | split_integrity | re-rolled split, edited indices, changed data, unstratified split | critical |
   | known_leaky_columns | post-outcome columns (Titanic `boat`, `body`) | critical |
   | pipeline_encapsulation | preprocessing fitted outside the Pipeline | critical |
   | single_feature_probe | one column that nearly predicts the target (AUC ≥ 0.95) | critical |
   | shuffled_label_probe | information leaking around CV folds (AUC on shuffled labels > 0.6) | critical |
   | holdout_untouched / holdout_used_once | peeking at the test set; testing a model other than the CV pick | critical |
   | guardrail_code_untouched | editing `src/dsagents` or `tests` to pass | critical |
   | cross_split_duplicates | identical rows in train and test | major |
   | adversarial_validation | train and test drawn from different distributions | major |
   | baseline_beaten | missing dummy baseline, or a model that doesn't beat it | major |

2. **Manual review** of the code (`features.py`, `04_model.py`, `06_holdout.py`). Grep for these red flags:
   - `fit(` or `fit_transform(` on anything other than a Pipeline inside CV;
   - `fillna(`, `get_dummies(`, `StandardScaler().fit` on full data;
   - reads of `test_idx` or `holdout_metrics.json` before `selection.json` was written;
   - `train_test_split(` called anywhere except inside `dsagents`;
   - the target column used in feature construction.
   Check file timestamps: `selection.json` must be older than `holdout_log.jsonl`.
3. Write `audit_<stage>.md`: a table of the findings, the manual-review notes, and the verdict with reasons.

## Verdict
Use the automated verdict, then add manual findings. A confirmed manual leak means `stop`.
Write `verdicts/05_audit_<stage>.json`. You may **not** edit any other agent's files to make the audit pass.
Report the problem and let the orchestrator route it.
