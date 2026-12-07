# Agent log — adult

| time (UTC) | stage | agent | verdict | summary |
|---|---|---|---|---|
| 2026-12-07T03:24:15Z | 00_plan | orchestrator | go | Target class >50K (~24% positive); primary ROC-AUC + PR-AUC; per-sex/race reporting; leakage alarm >0.95 |
| 2026-12-07T03:26:32Z | 01_data | data-profiler | go | 48,842 rows -> 48,790 after 52 dupes; ? in workclass/occupation/native-country; fnlwgt = sampling weight (exclude by default); split 39,032/9,758, pos .2394/.2394, test_hash 89339050… |
| 2026-12-07T03:45:14Z | 02_eda | eda-analyst | go | Train-only EDA, 14 figs, 12 hypotheses; top single feature relationship .781; HGB probe .928 (.8945 w/o capital cols); fnlwgt no signal; sex recoverable from other features (AUC .936) |
| 2026-12-07T04:01:51Z | 03_features | feature-engineer | go | features.py (base/full/no_capital/no_sex_race/...); in-fold supervised capital bands + age/hours splines; LR CV .9282, HGB .9301; no_capital .893; shuffled-label .5015 |
| 2026-12-07T04:27:25Z | 04_model | modeler | go | Rule fixed before scoring; 69 CV rows; selected baseline_logreg (full feats) CV AUC .9282±.0032 (1-SD simplicity over HGB .9301); threshold .39; nested CV .9285; no_capital ablation .8934 |
| 2026-12-07T04:30:24Z | 05_audit_pre | auditor | go | Automated audit go (2 cross-split duplicate rows = warn); rule re-applied -> same pick; y-using CapitalBinner confined to folds; caveat: rule-before-results not provable from disk |
| 2026-12-07T04:34:49Z | 06_holdout | evaluator | go | One-shot hold-out (9,758 rows): selected LR ROC-AUC .9241 (CV .9282, -1.3 SD), PR-AUC .8139; refs: no_capital .8901, HGB runner-up .9267; per-group metrics in holdout_groups.json; no labels saved |
| 2026-12-07T04:38:24Z | 07_audit_post | auditor | go | Automated go; hold-out used once for selected model+threshold; refs reference-only; -1.3 SD ROC gap explained by sampling (test-size SE .0028); group metrics reconcile; no labels on disk |
| 2026-12-07T04:43:32Z | 08_report | reporter | go | report.md + model_card.md (returned as text, saved by orchestrator after spot-check); every number cited to an artifact |
