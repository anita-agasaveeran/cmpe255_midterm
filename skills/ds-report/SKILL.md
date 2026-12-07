---
name: ds-report
description: Assemble the final, honest project report and model card from run artifacts — plan, data profile, EDA, features, full CV table, hold-out results vs baselines, audit verdicts and limitations. Use at the end of a run or when asked to summarize results.
---

# DS Report

## Inputs
Everything in `runs/<dataset>/`. Only report numbers that appear in an artifact file. Never
re-compute or round in your favor.

## Write `runs/<dataset>/report.md` with these sections
1. **Problem & metric**, from `00_plan.md`.
2. **Data**: source and version, rows, duplicates removed, leaky columns dropped, class balance (`data_meta.json`).
3. **Split**: stratified 80/20, seed, test hash (`split.json`).
4. **EDA highlights**: 3–5 findings with figures.
5. **Features**: the table from `features.md`.
6. **Model selection**: the full `cv_results.csv` table (mean ± std for the main metrics) and the selection reason.
7. **Hold-out results**: final model vs `baseline_dummy_prior` vs `baseline_logreg`, all metrics,
   the confusion matrix, and the ROC/PR figures. Show the CV vs hold-out comparison.
8. **Integrity**: the audit verdicts (pre and post) with a findings table. Explicitly list the anti-reward-hacking
   measures: no leakage (Pipeline), stratified split, baselines, multiple metrics, one-shot hold-out.
9. **Limitations & ethics**: for example, Adult has sensitive attributes (sex, race). Report per-group
   recall and precision if available, and note that historical census data encodes bias.
10. **Agent trace**: a link to `agent_log.md`.

Also write `model_card.md` (half a page): intended use, data, metrics, limitations.

## Verdict
`go` when every section cites an artifact. `fix-first` if a number in the report isn't traceable to a file.
