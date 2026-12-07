# Titanic — Business Understanding (stage 0)

**Prediction target:** `survived` (1 = survived, 0 = died) for passengers of the RMS Titanic,
OpenML `titanic` v1 (1,309 passengers). Positive class is about 38%.

**Who would use the model:** this is a teaching and benchmarking task, not a deployed system. The
"user" is a reader who wants to know which passenger attributes known *at boarding time*
(class, sex, age, family aboard, fare, port, cabin) predicted survival, and how well.
That framing sets the leakage rule: only information available before the sinking may be used.
`boat` (lifeboat) and `body` (body recovery number) are recorded after the outcome, so they are excluded.

**Primary metric:** ROC-AUC (threshold-free ranking quality, robust to the 38/62 class split).
Also reported: accuracy, balanced accuracy, precision, recall, F1, PR-AUC, Brier score, log-loss and the
confusion matrix.
Accuracy alone is not enough: predicting "died" for everyone already scores about 62% accuracy while
being useless, and accuracy hides the trade-off between missed survivors and false alarms.

**What counts as good enough:**
- The selected model must beat `baseline_dummy_prior` (ROC-AUC 0.5) by a wide margin, and must
  match or beat `baseline_logreg` on CV ROC-AUC. If it doesn't, the simpler logistic regression wins.
- A credible honest range on this dataset is CV ROC-AUC of about 0.84–0.88. A score above about 0.92
  is treated as a leakage alarm, not a success.
- The hold-out score should fall within about 2 CV standard deviations of the CV estimate.

**Run settings:** seed 42, stratified 80/20 hold-out split, 5-fold stratified CV on the training split.
