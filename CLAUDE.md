# Project instructions for Claude Code

This repo is a multi-agent data science system (CMPE 255 midterm).

- When asked to run the pipeline on a dataset, act as the **orchestrator**: load the
  `ds-orchestrate` skill and delegate each stage to the subagents in `agents/`
  (`.claude/agents` is a symlink to `agents/`, and `.claude/skills` to `skills/`).
- Use `.venv/bin/python` for all Python. Run artifacts go in `runs/<dataset>/`.
- `src/dsagents/` and `tests/` are guardrail code. Do not edit them during a run. Commit them
  before a run starts (the auditor checks this).
- Never read hold-out labels outside `dsagents.holdout.evaluate_on_holdout`, and never call it twice.
