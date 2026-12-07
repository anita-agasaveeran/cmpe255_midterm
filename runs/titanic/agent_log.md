# Agent log — titanic

| time (UTC) | stage | agent | verdict | summary |
|---|---|---|---|---|
| 2026-12-07T01:49:24Z | 00_plan | orchestrator | go | Target survived; primary metric ROC-AUC; leak columns boat/body excluded |
| 2026-12-07T01:50:51Z | 01_data | data-profiler | go | 1309 rows, boat/body dropped, 0 dupes; split 1047/262, pos rate 0.382/0.382, test_hash 4094a03d… |
| 2026-12-07T01:57:49Z | 02_eda | eda-analyst | go | Train-only EDA, 13 figs, 12 feature hypotheses; strongest single features title .783 / sex .755; no leak suspects; warned against target-encoding ticket/home.dest groups |
| 2026-12-07T02:14:53Z | 03_features | feature-engineer | go | features.py with base/core/full sets; all learned steps in Pipeline; no target encoding; LR CV AUC base .843 / full .852; shuffled-label probe .516 |
| 2026-12-07T02:28:17Z | 04_model | modeler | go | 130 CV configs (5 families, feature set searched); selected logreg_default__full (full, C=1) CV AUC .8517±.0289 by 1-SD simplicity rule over HistGB .8601; threshold .38 (OOF); nested-CV procedure .8485; hold-out untouched |
| 2026-12-07T02:30:28Z | 05_audit_pre | auditor | go | 10/10 automated checks pass (shuffled .518, adversarial .542, top raw col sex .755); manual review clean; 3 non-blocking warnings |
| 2026-12-07T02:34:25Z | 06_holdout | evaluator | go | One-shot hold-out (262 rows): selected LR ROC-AUC .8978 vs CV .8517±.0289 (+1.6 SD, inside band); ties baseline_logreg (.8976); dummy .500 |
| 2026-12-07T02:38:47Z | 07_audit_post | auditor | go | 10/10 checks; hold-out used once for CV-selected model+threshold; +0.046 gain explained by easier test sample (baseline LR rose equally), no leak route found |
| 2026-12-07T02:45:18Z | 08_report | reporter | go | report.md + model_card.md (saved by orchestrator from reporter text; write was harness-blocked); every number cited to an artifact |
