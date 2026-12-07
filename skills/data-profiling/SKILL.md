---
name: data-profiling
description: Load a tabular dataset with a pinned version and profile its schema, types, missing values, duplicates, cardinality, target balance and leakage suspects. Use at the start of any modeling project, before any split, EDA or feature work.
---

# Data Profiling

## Inputs
`dataset`, `run_dir`. Load data **only** through `dsagents.load_dataset(dataset)`, which pins the
OpenML version, converts `?` to missing, drops exact duplicate rows and drops known
post-outcome columns.

## Procedure
Write and run `runs/<dataset>/01_profile.py` (use `.venv/bin/python`). It must:
1. `X, y, meta = load_dataset(dataset)`; save `meta` to `data_meta.json`.
2. Build a per-column table → `profile.csv`: dtype, % missing, n unique, top value and its share,
   min/max/mean for numerics.
3. Record:
   - target positive rate (class balance) and whether the data is imbalanced (minority < 35%);
   - columns with >50% missing; constant or near-constant columns (top share > 99%);
   - ID-like columns (n unique ≈ n rows) — usually useless as features and a memorisation risk;
   - **leakage suspects**: columns whose meaning implies they are recorded after the outcome
     (lifeboat, body id, "final status", payout date…), or whose names include the target.
     Check the dataset notes in `meta["notes"]`.
4. Write `profile.md`: a short narrative (≤ 1 page) of the findings above.

Profiling is descriptive only. Do **not** compute target-vs-feature relationships here —
that is EDA, and EDA runs on the training split only.

## Verdict → `verdicts/01_data.json`
- `stop`: target missing/constant, or a suspected leak column is present and cannot be justified.
- `fix-first`: dataset spec needs updating (e.g. a new leaky column to add to `SPECS`).
- `go`: otherwise. Then continue with the `holdout-split` skill.
