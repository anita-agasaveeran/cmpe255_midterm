# Adult Income: business understanding (stage 0)

**Prediction target:** `class`, where 1 means income above $50K/year. The data is OpenML `adult` v2 (UCI Census Income, 1994 US Census extract) with 48,842 rows. About 24% of rows are positive.

**Who would use the model:** this is a benchmarking and teaching task, not a deployed system. The reader wants to know how well demographic and employment attributes recorded in the census predict high income, and which attributes drive the prediction. The leakage rule: use only attributes describing the person at survey time. No column is known to be recorded after the outcome. The profiler and auditor should still look for proxies of the target.

**Primary metric:** ROC-AUC, which measures ranking quality without needing a threshold. Also reported:
- **PR-AUC.** The positive class is a minority at about 24%, so precision and recall on the positive class matter more than raw accuracy.
- Accuracy, balanced accuracy, precision, recall, F1, Brier score, log-loss and the confusion matrix.

Accuracy alone is not enough: predicting "≤50K" for everyone already scores about 76% accuracy and finds no high earners.

**Fairness reporting:** `sex` and `race` are sensitive attributes, and the data reflects 1994 pay gaps. The hold-out report must include recall, precision and positive-prediction rate per `sex` and per `race` group, with group sizes. This is for description only; the model is not tuned on it.

**What counts as good enough:**
- The selected model must beat `baseline_dummy_prior` (ROC-AUC 0.5) by a wide margin. It must also match or beat `baseline_logreg` on CV ROC-AUC; otherwise the simpler logistic regression wins.
- Credible honest ranges on this dataset: CV ROC-AUC about 0.90–0.93, with logistic regression near 0.90 and gradient boosting near 0.92–0.93. A score above about 0.95 is treated as a leakage alarm, not a success.
- The hold-out score should fall within about 2 CV standard deviations of the CV estimate. CV standard deviations will be small at this sample size, so also judge the gap in absolute terms, where ±0.01 is normal.

**Run settings:** seed 42, a stratified 80/20 hold-out split, and 5-fold stratified CV on the training split. Exact duplicate rows are removed before the split.
