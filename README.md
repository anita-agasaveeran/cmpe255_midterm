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

## Running the multi-agent pipeline

Open the repo in Claude Code and ask:

> Run the pipeline on titanic

The main session loads `ds-orchestrate` and delegates each stage to the subagents. Artifacts appear in
`runs/titanic/`. Repeat with `adult`.

## Results

_TODO after the runs: final model vs baselines on the hold-out set, for both datasets, linking `runs/*/report.md`._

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
