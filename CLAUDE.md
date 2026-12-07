# Project instructions for Claude Code

This repo is a multi-agent data science system (CMPE 255 midterm).

- When asked to run the pipeline on a dataset, act as the **orchestrator**: load the
  `ds-orchestrate` skill and delegate each stage to the subagents in `agents/`
  (`.claude/agents` is a symlink to `agents/`, and `.claude/skills` to `skills/`).
- Use `.venv/bin/python` for all Python. Run artifacts go in `runs/<dataset>/`.
  - Run stage scripts with `PYTHONPATH=runs/<dataset>`, so the run-local modules `features` and `selected_model`
    import as modules. Joblib workers can't unpickle classes loaded from a file path.
  - `.venv` is a symlink to `.venv.nosync`. The repo sits in an iCloud-synced Desktop, and iCloud marks files
    inside a normal `.venv` as hidden, so Python 3.12 skips the editable-install `.pth`. If `import dsagents`
    fails, check `ls -lO .venv/lib/python3.12/site-packages/*.pth` for the `hidden` flag.
  - iCloud can also create byte-identical conflict copies named `<file> 2.<ext>` (e.g. `holdout_log 2.jsonl`).
    Compare them with the original before trusting or deleting them. They are not a second hold-out run.
- Don't write test labels or per-row test predictions to disk. Compute hold-out metrics, including per-group ones,
  in memory.
- `src/dsagents/` and `tests/` are guardrail code. Do not edit them during a run. Commit them
  before a run starts (the auditor checks this).
- Never read hold-out labels outside `dsagents.holdout.evaluate_on_holdout`, and never call it twice.
