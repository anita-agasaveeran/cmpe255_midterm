# CMPE 255 Midterm — Multi-Agent Data Science with Skills

A team of specialist AI agents runs a full, **leakage-safe** data science project end to end
(CRISP-DM), using `SKILL.md` skills. Anti-reward-hacking rules are enforced **in code**, not just in prompts.

- **Datasets:** Titanic (OpenML v1) and Adult Income (OpenML v2)
- **Agent runtime:** Claude Code. The orchestrator is the main session and the specialists are subagents.
- **Video walkthrough:** _TODO: YouTube link_

---

## Architecture

```mermaid
flowchart LR
    O[Orchestrator<br/>ds-orchestrate] --> P[data-profiler<br/>data-profiling + holdout-split]
    P -->|verdict| O
    O --> E[eda-analyst<br/>eda-train-only + segmentation]
    O --> F[feature-engineer<br/>leakage-safe-features]
    O --> M[modeler<br/>model-selection-cv]
    O --> A1[auditor<br/>leakage-audit: pre]
    A1 -->|go only| V[evaluator<br/>holdout-evaluation x1]
    V --> A2[auditor<br/>leakage-audit: post]
    A2 --> R[reporter<br/>ds-report]
    subgraph G[Guardrail code: src/dsagents]
      S[frozen stratified split] --- PL[Pipeline builders] --- CV[stratified CV + metrics] --- H[one-shot hold-out] --- AU[audit probes]
    end
```

Each stage ends with a **go / fix-first / stop** verdict file. The orchestrator allows at most
two fix rounds per stage. A `stop` halts the run and its reasons are written to `STOPPED.md`.

## Repository layout

| Path | What it holds |
|---|---|
| `skills/<name>/SKILL.md` | 10 skills: orchestration, profiling, split, EDA, features, CV model selection, hold-out evaluation, leakage audit, segmentation/outliers, report |
| `agents/*.md` | 7 subagents. Each loads only its own skills, and the auditor has no edit tools |
| `src/dsagents/` | Guardrail toolkit the skills call (split, pipelines, CV, metrics, hold-out, audit) |
| `tests/` | Tests showing that the guardrails catch planted cheats |
| `runs/titanic/`, `runs/adult/` | All run artifacts: scripts, figures, CV tables, audits, reports, agent log |
| `.claude/skills`, `.claude/agents` | Symlinks so Claude Code discovers the skills and agents |

## Anti-reward-hacking guardrails

| Requirement | How it is enforced |
|---|---|
| No leakage | All imputation, encoding, scaling and feature learning live inside an sklearn `Pipeline` and are refit on every CV fold. Known post-outcome columns (Titanic `boat`, `body`) are dropped at load time and flagged if they reappear. Single-feature and shuffled-label probes look for hidden leaks. |
| Stratified split | `make_holdout_split` makes one stratified 80/20 split. It is SHA-256-fingerprinted and verified on every load, and a second, different split is refused. |
| Baseline | `DummyClassifier(prior)` and a logistic regression are always in the CV table and on the hold-out set. The audit fails if the selected model doesn't beat the dummy. |
| Multiple metrics | Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, log-loss and the confusion matrix. The same metrics are used in CV and on the hold-out set. |
| Honest hold-out | Test labels are read only by `evaluate_on_holdout`, which runs once (enforced by a lock file and an append-only log). The model and threshold are fixed in `selection.json` beforehand, and the audit checks that the model tested is the one CV picked. |
| No gaming the checks | The audit fails if `src/dsagents/` or `tests/` have uncommitted changes. |

### Evidence: the audit catches a real leak
Smoke test with logistic regression (5-fold stratified CV on the training split):

| Run | CV ROC-AUC | Audit verdict |
|---|---|---|
| Titanic **with** `boat`/`body` (planted leak) | 0.994 | **stop**: `known_leaky_columns` failed, and `single_feature_probe` gave `boat` an AUC of 0.974 |
| Titanic, leak removed | 0.843 | go |
| Adult Income | 0.907 | go (52 exact duplicate rows removed before the split) |

## Setup

```bash
uv venv --python 3.12 .venv
```
```bash
uv pip install --python .venv -r requirements.txt -e .
```
```bash
.venv/bin/python -m pytest -q
```

**On macOS with an iCloud-synced Desktop or Documents folder**, use the commands below instead. iCloud marks the files
inside `.venv` as hidden, and Python 3.12+ skips hidden `.pth` files, so `import dsagents` fails. Folders ending
in `.nosync` are not synced, so build the venv there and point `.venv` at it:

```bash
uv venv --python 3.12 .venv.nosync && ln -s .venv.nosync .venv
```
```bash
uv pip install --python .venv -r requirements.txt -e .
```

The tests import from `src/` directly (`pythonpath` in `pyproject.toml`), so they pass either way.

## Running the multi-agent pipeline

Open the repo in Claude Code and ask:

> Run the pipeline on titanic

The main session loads `ds-orchestrate` and delegates each stage to the subagents. Artifacts appear in
`runs/titanic/`. Repeat with `adult`.

To re-run a single stage script by hand, put the run folder on the path so `features` and `selected_model` import:

```bash
PYTHONPATH=runs/titanic .venv/bin/python runs/titanic/04_model.py
```

Re-running `01_split.py` or `06_holdout.py` in an existing run folder is refused by design: the split is frozen
and the hold-out is locked.

## Results

Both runs completed all 8 stages with a **go** verdict, and both leakage audits passed every critical check before
and after the hold-out. Every number below comes from the run's own files.

| | Titanic | Adult Income |
|---|---|---|
| Rows (train / test) | 1,047 / 262 | 39,032 / 9,758 |
| Selected model | logistic regression, "full" features, threshold 0.38 | logistic regression, "full" features, threshold 0.39 |
| CV ROC-AUC (5-fold, train) | 0.852 ± 0.029 | 0.928 ± 0.003 |
| **Hold-out ROC-AUC** | **0.898** | **0.924** |
| Hold-out PR-AUC | 0.868 | 0.814 |
| Hold-out F1 | 0.796 | 0.715 |
| `baseline_logreg` hold-out ROC-AUC | 0.898 (ties the selected model) | the selected model *is* `baseline_logreg` |
| Dummy baseline hold-out ROC-AUC | 0.500 | 0.500 |
| Configurations scored in CV | 130 | 69 |
| Expected score on new data | about 0.85 (the hold-out sample was easy) | about 0.92–0.93 |

Full write-ups: [Titanic report](runs/titanic/report.md) · [Titanic model card](runs/titanic/model_card.md) ·
[Adult report](runs/adult/report.md) · [Adult model card](runs/adult/model_card.md).
Stage-by-stage traces: [Titanic agent log](runs/titanic/agent_log.md) · [Adult agent log](runs/adult/agent_log.md).

**What the runs show**
- **Simple models held up.** On both datasets a logistic regression was within one CV standard deviation of the best
  model, and a pre-stated simplicity rule picked it.
  - On Adult that rule had a measurable cost: gradient boosting is better by +0.0026 hold-out ROC-AUC (95% CI
    +0.0010 to +0.0042). The report states this instead of switching models after seeing the test set.
  - On Titanic the engineered features gave no hold-out gain over the plain logistic regression baseline.
- **Hold-out vs CV.**
  - Titanic's hold-out came in 1.6 CV SDs *above* CV. The auditor ruled out every leak route and traced it to an
    easier-than-average test sample: the baseline rose by the same amount.
  - Adult's hold-out came in 1.3 SDs *below* CV, which is normal sampling variation.
- **Conservative figures are reported next to the headline numbers.** Adult's capital-gain/loss columns are part of the income
  being predicted. Without them the hold-out ROC-AUC is **0.890**.
- **Fairness is reported, not tuned.** Adult's hold-out report gives recall, precision and positive-prediction rate
  for each sex and race group. Sex is recoverable from the other features (AUC 0.936), so dropping the `sex` column
  would not remove that information.

**Process issues the audits caught and the reports disclose**
- **Titanic tie-break:** the modeler changed a tie-break rule after seeing the first CV results. It changed only
  which of two equivalent models was named.
  - For Adult the rule was written into the code before scoring, and re-applying it reproduces the pick.
  - The Adult files still cannot *prove* the rule's timing, because `04_model.py` was saved after the CV run for a
    wording fix.
- **Titanic test labels on disk:** the Titanic evaluator saved test labels to `holdout_predictions.csv`. No later
  stage read it, and the Adult evaluator was told to keep labels in memory only.

## Course connections

- **CRISP-DM process** (data mining process assignment): the stage order and the gates.
- **Data preparation lecture**: imputation, discretization and binning, one-hot encoding, feature selection.
- **Clustering and dimensionality-reduction lectures**: the `segmentation-and-outliers` skill
  (k-means, Ward, DBSCAN, GMM, PCA, Isolation Forest/LOF).
- **LLM-as-critic** (earlier assignments): the independent `auditor` agent.

## References and inspiration

The skills in this repo are written from scratch. Their design borrows ideas from:
- Emily2040/data-science-agent-skills: decision contracts and go / fix-first / stop verdicts
- K-Dense-AI/agentic-data-scientist: the plan → execute → validate → reflect loop
- business-science/ai-data-science-team: specialist agent roles
