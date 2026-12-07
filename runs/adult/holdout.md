# Adult: hold-out evaluation (stage 6)

**One call.** `evaluate_on_holdout` was called once with four fitted models on the frozen test split (n = 9758, positives = 2336, base rate 0.2394). Final model = `baseline_logreg` from `selection.json`, threshold = 0.39 (OOF-F1 threshold from stage 4). The other models were scored at the default 0.5 cut by `evaluate_on_holdout`. All models were fit on the 39,032 training rows only. `selection.json` was not changed, and nothing was re-selected after the call. No test labels or predictions were written to disk; every number below was computed in memory from the same fitted models and the same test rows.

Roles: `baseline_logreg` = SELECTED (final); `baseline_dummy_prior` = baseline; `ref_no_capital` = reference only (conservative, no capital-gain/loss); `ref_hist_gb_default__full` = reference only (CV runner-up, not selected).

## Headline

- **Hold-out ROC-AUC 0.9241** (bootstrap 95% CI 0.9184–0.9298) vs CV 0.9282 ± 0.0032: gap -0.0041 = -1.29 CV SDs. Within 2 CV SDs: **yes**. Within ±0.01 of the pre-audit's 0.928: **yes**. Inside the pre-audit's investigate-if-outside band 0.915–0.94: **yes**.
- **Hold-out PR-AUC 0.8139** (95% CI 0.7997–0.8279) vs CV 0.8267 ± 0.0057: gap -0.0128 (outside 2 CV SDs).
- **Conservative figure (no capital-gain/loss): ROC-AUC 0.8901, PR-AUC 0.7027** (CV 0.8934 / 0.7141). Removing the capital columns costs 0.0339 ROC-AUC on hold-out (95% CI 0.0302–0.0381).
- At threshold 0.39: recall 0.7303, precision 0.6995, F1 0.7146 (OOF F1 at this threshold in stage 4: 0.7287). At the default 0.5 cut the same model would have recall 0.6370, precision 0.7698, F1 0.6971.

## Interpretation (written after the single call; nothing was changed because of it)

1. **ROC-AUC is in the expected range.** 0.9241 is 0.0041 below CV (-1.29 CV SDs). That is inside 2 SDs and inside the pre-audit's ±0.01 around 0.928. It is not suspiciously high, and the bootstrap CI (0.918–0.930) contains the CV mean. There is no sign of selection overfitting or leakage.
2. **PR-AUC fell a bit more than CV predicted.** 0.8139 is 0.0128 below CV, just outside 2 CV SDs (0.0114). The CV mean 0.8267 is still inside the hold-out bootstrap CI (0.800–0.828). Every non-dummy model fell by about the same amount: PR-AUC -0.011 to -0.013, ROC-AUC -0.003 to -0.004, and Brier up by about 0.002–0.003. That includes the two reference models, which the rule did not pick. So the drop reads as this test sample being slightly harder, not as optimism specific to the selected model. Report the hold-out value, not CV, as the headline.
3. **The threshold behaved as intended, slightly weaker than OOF.** At 0.39, F1 is 0.7146 vs 0.7287 OOF. Compared with the default 0.5 cut, recall rises from 0.637 to 0.730 and precision falls from 0.770 to 0.700. At 0.5, recall would be only 0.637, so about 36% of high earners would be missed. Even at 0.39, the model misses 630 of 2,336 (27%).
4. **Calibration is good.** The reliability curve lies close to the diagonal (fig18). Brier is 0.0913 vs CV 0.0883.
5. **The LR-vs-HGB debate.** On hold-out, the CV runner-up HGB beats the selected LR by +0.0026 ROC-AUC (paired 95% CI +0.0010 to +0.0042, excluding 0) and +0.0068 PR-AUC. This matches the direction and rough size seen in CV (+0.0019, and 15/15 fresh folds). The simplicity rule cost a small but real amount of ranking quality. That is reported, not acted on: switching now would be selection on test. Stage 7 should state it plainly.
6. **Conservative figure.** Without capital-gain/loss, ROC-AUC is 0.8901 and PR-AUC is 0.7027 (CV 0.8934 / 0.7141). The capital columns are worth about +0.034 ROC-AUC and +0.11 PR-AUC on hold-out, as in CV.
7. **Per-group (descriptive only).** With one global threshold, groups with lower base rates get lower recall. Recall is 0.634 for women vs 0.747 for men, and 0.630 for Black vs 0.737 for White respondents. For sex, positive-prediction rates roughly track base rates: women 0.097 vs base rate 0.104, men 0.326 vs 0.307. Within-group ranking (ROC-AUC) is not worse for women or Black respondents, at 0.937 and 0.954. The recall gaps therefore come from where the single cut falls relative to each group's score distribution, and those distributions reflect the 1994 pay gaps in the data. Amer-Indian-Eskimo and Other have only 9–10 positives each, so their recall and precision are too noisy to interpret. Nothing was tuned on these numbers.

## All models on every metric (hold-out)

| model | role | threshold | roc_auc | pr_auc | accuracy | balanced_accuracy | precision | recall | f1 | brier | log_loss | positive_rate_pred | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_logreg` | SELECTED (final) | 0.39 | 0.9241 | 0.8139 | 0.8603 | 0.8158 | 0.6995 | 0.7303 | 0.7146 | 0.0913 | 0.2867 | 0.2499 | 6689 | 733 | 630 | 1706 |
| `baseline_dummy_prior` | baseline | 0.5 | 0.5000 | 0.2394 | 0.7606 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.1821 | 0.5504 | 0.0000 | 7422 | 0 | 2336 | 0 |
| `ref_no_capital` | reference only (conservative, no capital-gain/loss) | 0.5 | 0.8901 | 0.7027 | 0.8354 | 0.7441 | 0.6893 | 0.5689 | 0.6234 | 0.1113 | 0.3444 | 0.1976 | 6823 | 599 | 1007 | 1329 |
| `ref_hist_gb_default__full` | reference only (CV runner-up, not selected) | 0.5 | 0.9267 | 0.8207 | 0.8681 | 0.7939 | 0.7629 | 0.6515 | 0.7028 | 0.0900 | 0.2808 | 0.2044 | 6949 | 473 | 814 | 1522 |
| `baseline_logreg` @ 0.5 (descriptive, same predictions) | selected, default cut | 0.5 | 0.9241 | 0.8139 | 0.8675 | 0.7885 | 0.7698 | 0.6370 | 0.6971 | 0.0913 | 0.2867 | 0.1981 | 6977 | 445 | 848 | 1488 |

Threshold-dependent columns of the reference and dummy rows use 0.5, so compare them with the `@ 0.5` row of the selected model, not with its 0.39 row. ROC-AUC, PR-AUC, Brier and log-loss do not depend on the threshold.

## CV vs hold-out

CV = `StratifiedKFold(5, shuffle=True, random_state=42)` on the training split (`cv_results.csv`; the selected row's values also appear in `selection.json`). The CV threshold metrics use the 0.5 cut.

| model | CV ROC-AUC | hold-out ROC-AUC | Δ | Δ / CV SD | CV PR-AUC | hold-out PR-AUC | Δ | CV Brier | hold-out Brier |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_logreg` (CV row `baseline_logreg`) | 0.9282 ± 0.0032 | 0.9241 | -0.0041 | -1.29 | 0.8267 ± 0.0057 | 0.8139 | -0.0128 | 0.0883 | 0.0913 |
| `baseline_dummy_prior` (CV row `baseline_dummy_prior`) | 0.5000 ± 0.0000 | 0.5000 | +0.0000 | n/a | 0.2394 ± 0.0000 | 0.2394 | -0.0000 | 0.1821 | 0.1821 |
| `ref_no_capital` (CV row `baseline_logreg__ABL_no_capital`) | 0.8934 ± 0.0027 | 0.8901 | -0.0033 | -1.19 | 0.7141 ± 0.0097 | 0.7027 | -0.0113 | 0.1094 | 0.1113 |
| `ref_hist_gb_default__full` (CV row `hist_gb_default__full`) | 0.9301 ± 0.0033 | 0.9267 | -0.0034 | -1.04 | 0.8323 ± 0.0075 | 0.8207 | -0.0115 | 0.0872 | 0.0900 |

Other CV references for the selected model: nested CV of the whole selection rule 0.9285 ± 0.0030; fresh 5×3 folds (seed 2026) 0.9280 ± 0.0031.

Threshold metrics of the selected model, CV at 0.5 vs hold-out at 0.5: accuracy 0.8720 vs 0.8675, precision 0.7826 vs 0.7698, recall 0.6444 vs 0.6370, F1 0.7068 vs 0.6971.

## The LR-vs-HGB pick on hold-out (reference only)

`ref_hist_gb_default__full` was the best CV row (0.9301 ± 0.0033) but the fixed rule picked the simpler LR. On hold-out: HGB − LR = +0.0026 ROC-AUC (paired bootstrap 95% CI +0.0010 to +0.0042) and +0.0068 PR-AUC (95% CI +0.0027 to +0.0109). In CV the gap was +0.0019 ROC-AUC / +0.0055 PR-AUC (fresh folds +0.0017 / +0.0052). This is reported for transparency only. The selection stands, and the hold-out is not used to switch models.

## Per-group metrics of the selected model (threshold 0.39, descriptive only)

Required by the plan. Nothing was tuned on these numbers. Groups with fewer than 50 positives are marked *; their recall/precision are noisy. Positive-prediction rate = share of the group predicted >50K.

**sex**

| group | n | positives | base rate | positive-prediction rate | recall | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Male | 6526 | 2000 | 0.3065 | 0.3256 | 0.7465 | 0.7026 | 0.9064 |
| Female | 3232 | 336 | 0.1040 | 0.0972 | 0.6339 | 0.6783 | 0.9371 |

**race**

| group | n | positives | base rate | positive-prediction rate | recall | precision | ROC-AUC |
|---|---|---|---|---|---|---|---|
| White | 8376 | 2120 | 0.2531 | 0.2665 | 0.7373 | 0.7003 | 0.9211 |
| Black | 923 | 108 | 0.1170 | 0.1073 | 0.6296 | 0.6869 | 0.9544 |
| Asian-Pac-Islander | 291 | 89 | 0.3058 | 0.3299 | 0.7303 | 0.6771 | 0.8810 |
| Amer-Indian-Eskimo * | 93 | 9 | 0.0968 | 0.0538 | 0.4444 | 0.8000 | 0.8664 |
| Other * | 75 | 10 | 0.1333 | 0.0933 | 0.6000 | 0.8571 | 0.9600 |

Overall: n 9758, base rate 0.2394, positive-prediction rate 0.2499, recall 0.7303, precision 0.6995.

## Figures

- `runs/adult/figures/fig15_holdout_roc.png`
- `runs/adult/figures/fig16_holdout_pr.png`
- `runs/adult/figures/fig17_holdout_confusion.png`
- `runs/adult/figures/fig18_holdout_calibration.png`
- `runs/adult/figures/fig19_holdout_groups.png`

## Artifacts

- `runs/adult/06_holdout.py`, `runs/adult/holdout_metrics.json` (written by `evaluate_on_holdout`), `runs/adult/holdout_log.jsonl`, `runs/adult/holdout_lock.json`, `runs/adult/holdout_groups.json`, `runs/adult/holdout_summary.json` (gap checks, bootstrap CIs, calibration bins), `runs/adult/holdout.md`, figures above.
