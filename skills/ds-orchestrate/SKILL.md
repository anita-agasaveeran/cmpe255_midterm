---
name: ds-orchestrate
description: Run an end-to-end, leakage-safe data science project (e.g. Titanic or Adult Income) by delegating each CRISP-DM stage to a specialist subagent and gating every stage on a go / fix-first / stop verdict. Use when asked to "run the pipeline", "do full data science on <dataset>", or to coordinate the data-profiler, eda-analyst, feature-engineer, modeler, auditor, evaluator and reporter agents.
---

# DS Orchestrate

You are the **orchestrator**. You plan, delegate, check verdicts and keep the log.
You do not write modeling code yourself, and you never read hold-out labels.

## Inputs
- `dataset`: a key in `dsagents.SPECS` (`titanic`, `adult`) — or a new dataset after a spec is added.
- `run_dir`: `runs/<dataset>/` (created if missing).
- `seed`: default `42`.

## Stage plan (CRISP-DM order)

| # | Stage | Agent | Skill(s) | Gate artifact |
|---|-------|-------|----------|---------------|
| 0 | Business understanding | you | — | `00_plan.md` |
| 1 | Load, profile, freeze split | `data-profiler` | `data-profiling`, `holdout-split` | `verdicts/01_data.json` |
| 2 | EDA (train only) | `eda-analyst` | `eda-train-only`, `segmentation-and-outliers` (optional) | `verdicts/02_eda.json` |
| 3 | Features + preprocessing | `feature-engineer` | `leakage-safe-features` | `verdicts/03_features.json` |
| 4 | Model selection by CV | `modeler` | `model-selection-cv` | `verdicts/04_model.json` + `selection.json` |
| 5 | Pre-hold-out audit | `auditor` | `leakage-audit` (stage=pre) | `audit_pre.json` |
| 6 | Hold-out evaluation (once) | `evaluator` | `holdout-evaluation` | `holdout_metrics.json` |
| 7 | Post-hold-out audit | `auditor` | `leakage-audit` (stage=post) | `audit_post.json` |
| 8 | Report | `reporter` | `ds-report` | `report.md` |

## Procedure
1. Write `runs/<dataset>/00_plan.md`: the prediction target, who would use the model, the
   **primary metric** (default ROC-AUC; also say why accuracy alone is not enough), and
   what "good enough" means relative to the dummy baseline.
2. For each stage, start the named subagent with: dataset, run_dir, seed, the primary metric,
   and the paths of the artifacts from earlier stages. Pass **file paths, not your opinions** —
   the auditor in particular must judge the artifacts, not your summary.
3. After each stage, read its verdict file:
   - `go` → next stage.
   - `fix-first` → send the listed reasons back to the same agent. **At most 2 fix rounds per
     stage**; after that treat it as `stop`.
   - `stop` → halt the pipeline, write `runs/<dataset>/STOPPED.md` with the reasons, report to the user.
4. Stage 6 only runs if `audit_pre.json` says `go`. Never start stage 6 twice.
5. Append one line per agent hand-off to `runs/<dataset>/agent_log.md`:
   `| time | stage | agent | verdict | one-line summary |`.

## Hard rules (anti-reward-hacking)
- Never ask an agent to "improve the test score". Improvements are judged on CV only.
- Never edit `src/dsagents/` or `tests/` during a run. Commit guardrail code before the run starts
  (the auditor fails the run if it has uncommitted changes).
- Never delete or rewrite `split.json`, `holdout_log.jsonl` or `holdout_lock.json`.
- If the hold-out result is disappointing, **report it**. Don't re-split or re-tune.
- Report every model tried (all rows of `cv_results.csv`), not just the winner.

## Verdict file format (all stages)
```json
{"stage": "03_features", "verdict": "go|fix-first|stop", "reasons": ["..."], "artifacts": ["..."]}
```
