# Stage 6: hold-out evaluation (titanic)

- Final model (from `selection.json`, fixed before this run): **logreg_default__full** (LogisticRegression, feature set `full`, preprocessor `run_scaled`), decision threshold **0.38** (select_threshold_oof (max OOF F1 on stratified_cv(42), training split only)).
- Baselines: `baseline_dummy_prior`, `baseline_logreg` (dsagents.baseline_models with features.make_features(), seed 42), scored at threshold 0.5.
- All three were fitted on the frozen 1,047-row training split and scored by a single `evaluate_on_holdout` call. Test rows: n = 262, test_hash `4094a03d6ecd9708...`, timestamp 2026-12-07T02:33:14.523154+00:00.
- Nothing was re-selected or re-tuned after the call. `selection.json` is unchanged.

## Headline

- Hold-out ROC-AUC of logreg_default__full: **0.8978** (bootstrap 95% CI 0.851 to 0.936, 2000 resamples).
- CV ROC-AUC (5-fold, training split): 0.8517 +/- 0.0289. The plan's ~2-SD band is [0.7939, 0.9095]. Hold-out - CV = +0.0461 (+1.60 CV SD): **inside the band**.
- Other CV-style references: nested CV (selection across families) 0.8485 +/- 0.0263; fresh 5x5 folds 0.8508 +/- 0.0232.
- vs baseline_dummy_prior: ROC-AUC 0.5000 (final +0.3978).
- vs baseline_logreg: ROC-AUC 0.8976 (final +0.0002).
- Paired bootstrap, final - baseline_logreg ROC-AUC: mean +0.0002, 95% CI [-0.0005, +0.0012].

## Hold-out metrics, all models

Final model at its chosen threshold (the official result); baselines at 0.5. Threshold-free metrics (ROC-AUC, PR-AUC, Brier, log loss) do not depend on the threshold. The last column is the final model at 0.5, computed afterwards from the same test predictions, for like-for-like comparison with CV and the baselines only.

| metric | logreg_default__full @ 0.38 | baseline_logreg @ 0.5 | baseline_dummy_prior @ 0.5 | logreg_default__full @ 0.5 (reference) |
|---|---|---|---|---|
| roc_auc | 0.8978 | 0.8976 | 0.5000 | 0.8978 |
| pr_auc | 0.8681 | 0.8673 | 0.3817 | 0.8681 |
| brier (lower better) | 0.1157 | 0.1157 | 0.2360 | 0.1157 |
| log_loss (lower better) | 0.3844 | 0.3847 | 0.6649 | 0.3844 |
| accuracy | 0.8397 | 0.8473 | 0.6183 | 0.8473 |
| balanced_accuracy | 0.8359 | 0.8344 | 0.5000 | 0.8344 |
| precision | 0.7736 | 0.8125 | 0.0000 | 0.8125 |
| recall | 0.8200 | 0.7800 | 0.0000 | 0.7800 |
| f1 | 0.7961 | 0.7959 | 0.0000 | 0.7959 |
| positive_rate_pred | 0.4046 | 0.3664 | 0.0000 | 0.3664 |
| positive_rate_true | 0.3817 | | | |
| confusion | TN 138 / FP 24 / FN 18 / TP 82 | TN 144 / FP 18 / FN 22 / TP 78 | TN 162 / FP 0 / FN 100 / TP 0 | TN 144 / FP 18 / FN 22 / TP 78 |

Bootstrap 95% CI for hold-out ROC-AUC (percentile, resampled test rows): baseline_dummy_prior [0.500, 0.500]; baseline_logreg [0.851, 0.936]; logreg_default__full [0.851, 0.936].

## CV vs hold-out

CV values are 5-fold stratified CV on the training split (`cv_results.csv`; threshold-dependent CV metrics there are at 0.5). Delta = hold-out - CV; z = delta / CV SD.

**logreg_default__full**

| metric | CV mean +/- SD | hold-out @0.5 | delta | z | hold-out @ chosen t |
|---|---|---|---|---|---|
| roc_auc | 0.8517 +/- 0.0289 | 0.8978 | +0.0461 | 1.60 | 0.8978 |
| pr_auc | 0.8274 +/- 0.0389 | 0.8681 | +0.0407 | 1.05 | 0.8681 |
| brier | 0.1403 +/- 0.0172 | 0.1157 | -0.0246 | -1.43 | 0.1157 |
| log_loss | 0.4449 +/- 0.0486 | 0.3844 | -0.0605 | -1.25 | 0.3844 |
| accuracy | 0.7956 +/- 0.0276 | 0.8473 | +0.0517 | 1.88 | 0.8397 |
| balanced_accuracy | 0.7688 +/- 0.0242 | 0.8344 | +0.0657 | 2.71 | 0.8359 |
| precision | 0.7803 +/- 0.0639 | 0.8125 | +0.0322 | 0.50 | 0.7736 |
| recall | 0.6550 +/- 0.0245 | 0.7800 | +0.1250 | 5.10 | 0.8200 |
| f1 | 0.7108 +/- 0.0307 | 0.7959 | +0.0851 | 2.78 | 0.7961 |

**baseline_dummy_prior**

| metric | CV mean +/- SD | hold-out @0.5 | delta | z | hold-out @ chosen t |
|---|---|---|---|---|---|
| roc_auc | 0.5000 +/- 0.0000 | 0.5000 | +0.0000 | n/a |  |
| pr_auc | 0.3820 +/- 0.0009 | 0.3817 | -0.0004 | -0.41 |  |
| brier | 0.2361 +/- 0.0002 | 0.2360 | -0.0001 | -0.41 |  |
| log_loss | 0.6651 +/- 0.0004 | 0.6649 | -0.0002 | -0.41 |  |
| accuracy | 0.6180 +/- 0.0009 | 0.6183 | +0.0004 | 0.41 |  |
| balanced_accuracy | 0.5000 +/- 0.0000 | 0.5000 | +0.0000 | n/a |  |
| precision | 0.0000 +/- 0.0000 | 0.0000 | +0.0000 | n/a |  |
| recall | 0.0000 +/- 0.0000 | 0.0000 | +0.0000 | n/a |  |
| f1 | 0.0000 +/- 0.0000 | 0.0000 | +0.0000 | n/a |  |

**baseline_logreg**

| metric | CV mean +/- SD | hold-out @0.5 | delta | z | hold-out @ chosen t |
|---|---|---|---|---|---|
| roc_auc | 0.8519 +/- 0.0286 | 0.8976 | +0.0457 | 1.60 |  |
| pr_auc | 0.8277 +/- 0.0384 | 0.8673 | +0.0396 | 1.03 |  |
| brier | 0.1402 +/- 0.0172 | 0.1157 | -0.0244 | -1.42 |  |
| log_loss | 0.4446 +/- 0.0484 | 0.3847 | -0.0600 | -1.24 |  |
| accuracy | 0.7947 +/- 0.0283 | 0.8473 | +0.0527 | 1.86 |  |
| balanced_accuracy | 0.7675 +/- 0.0250 | 0.8344 | +0.0669 | 2.68 |  |
| precision | 0.7795 +/- 0.0647 | 0.8125 | +0.0330 | 0.51 |  |
| recall | 0.6525 +/- 0.0229 | 0.7800 | +0.1275 | 5.56 |  |
| f1 | 0.7091 +/- 0.0316 | 0.7959 | +0.0868 | 2.75 |  |

At the chosen threshold 0.38: hold-out F1 0.7961 vs out-of-fold F1 at that threshold 0.7533 on the training split.

## Permutation importance on the test rows (raw input columns, drop in ROC-AUC, 30 repeats)

Descriptive only; nothing below feeds back into the model.

| column | mean drop | SD |
|---|---|---|
| sex | +0.0885 | 0.0178 |
| pclass | +0.0610 | 0.0096 |
| name | +0.0608 | 0.0144 |
| sibsp | +0.0233 | 0.0090 |
| cabin | +0.0157 | 0.0075 |
| age | +0.0109 | 0.0071 |
| parch | +0.0088 | 0.0054 |
| ticket | +0.0028 | 0.0047 |
| embarked | +0.0012 | 0.0042 |
| fare | +0.0001 | 0.0009 |
| home.dest | +0.0000 | 0.0000 |

## Figures

- `runs/titanic/figures/fig14_holdout_roc.png`
- `runs/titanic/figures/fig15_holdout_pr.png`
- `runs/titanic/figures/fig16_holdout_confusion.png`
- `runs/titanic/figures/fig17_holdout_calibration.png`
- `runs/titanic/figures/fig18_holdout_permutation_importance.png`

## Interpretation (written after the single call; no numbers above were changed)

1. **Within the plan's band, but on the high side.** Hold-out ROC-AUC 0.8978 is +0.046 (+1.60 CV SD) above the
   CV estimate 0.8517, so it lies inside the ~2-SD band [0.794, 0.910]. The skill treats a large gain as suspicious too.
   This one is inside the band, but it is notable: it is above the model's own **in-sample** training ROC-AUC
   (0.8705, `train_roc_auc_mean` in `cv_results.csv`). The most likely reading is a favourable draw of 262 test rows,
   not better generalisation. The bootstrap SD of the hold-out AUC is 0.022 and its 95% CI [0.851, 0.936]
   contains the CV mean. The pre-audit found nothing that would explain a gain through leakage: adversarial AUC 0.542,
   0 cross-split duplicates, shuffled-label AUC 0.518, no post-outcome columns, and the test_hash in the lock
   matches the audited split. **The realistic expectation for new data stays at about 0.85** (CV 0.8517, nested
   CV 0.8485, fresh 5x5 folds 0.8508), not 0.90.
2. **The selected model does not beat the logistic-regression baseline.** On hold-out it is
   +0.0002 ROC-AUC over `baseline_logreg` (paired bootstrap 95% CI [-0.0005, +0.0012]), the same as in CV (-0.0002).
   The two differ only in preprocessing details, and their probabilities are almost identical (identical Brier
   0.1157). Both are far ahead of the dummy prior (+0.398 ROC-AUC, Brier 0.116 vs 0.236).
3. **The chosen threshold (0.38) trades precision for recall, as designed.** Against the same model at 0.5:
   recall 0.820 vs 0.780, precision 0.774 vs 0.813, F1 0.7961 vs 0.7959 (a tie), balanced accuracy 0.836 vs 0.834,
   but **accuracy is lower, 0.840 vs 0.847**. It predicts 40.5% survivors against a true rate of 38.2%
   (24 false positives, 18 false negatives). On accuracy, the stricter 0.5 threshold of `baseline_logreg` does better.
4. **The threshold-dependent metrics exceed CV by more than the AUC does.** At 0.5, hold-out recall is 0.780 vs CV
   0.655 (+5.1 CV SD), balanced accuracy +2.7 SD and F1 +2.8 SD. The CV SD of recall is small (0.0245), so
   these z-scores overstate how surprising the result is. A 100-positive test set gives recall a binomial SD of about 0.04. Still, the
   direction matches point 1: this test sample is easier than the average CV fold.
5. **Calibration is reasonable** (fig17): Brier 0.116 and log loss 0.384 are both better than CV. Points lie near the diagonal,
   with a slight under-prediction at the top bin. 10 quantile bins of about 26 rows each are noisy.
6. **Permutation importance** (fig18, descriptive only): sex, then pclass and name (through title), then sibsp. This
   matches the EDA. fare/home.dest contribute about nothing once the engineered features are present.

Bookkeeping: `selection.json` still reads `"holdout_used": false`. It was written before the hold-out call, and this
stage must not edit it. `holdout_lock.json` and `holdout_log.jsonl` (one entry, 2026-12-07T02:33:14Z) are
the authoritative record that the hold-out has been used. Test-row probabilities for all three models are in
`runs/titanic/holdout_predictions.csv`.
