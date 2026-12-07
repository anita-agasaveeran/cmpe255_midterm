"""Stage 7 (adult): post-hold-out leakage / reward-hacking audit.

Run from repo root:  PYTHONPATH=src:runs/adult .venv/bin/python runs/adult/07_audit_post.py
Writes runs/adult/audit_post.json (via dsagents.run_audit, stage="post"). The extra checks below only print.
Hold-out LABELS are never read here: y is passed to run_audit/load_train only (which verify the split
fingerprint and return training rows). Test rows are accessed through load_test_features (features only).
Hold-out numbers come from the json files written in stage 6.
"""
from __future__ import annotations

import json
import os
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict

from dsagents import load_dataset, load_test_features, load_train, run_audit, select_threshold_oof, stratified_cv

warnings.filterwarnings("ignore", category=FutureWarning)

DATASET, STAGE, SEED = "adult", "post", 42
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR))
import selected_model as S  # noqa: E402

J = lambda name: json.loads((RUN_DIR / name).read_text())  # noqa: E731
sel = S.load_selection()
pipe = S.build_selected_pipeline()

X, y, _ = load_dataset(DATASET)
y = y.astype(int)
report = run_audit(X=X, y=y, run_dir=RUN_DIR, model=pipe, dataset=DATASET, stage=STAGE, seed=SEED)
print("AUTOMATED VERDICT:", report["verdict"])
for f in report["findings"]:
    print(f"  [{f['severity']:8s}] {f['check']:26s} {f['status']:5s} {f['detail']}")

X_train, y_train = load_train(X, y, RUN_DIR)
X_test = load_test_features(X, y, RUN_DIR)  # features only
del y  # nothing below can touch hold-out labels
y_train = y_train.astype(int)

# ---- E1: single use, log/lock/metrics consistency, chronology
log_lines = [json.loads(l) for l in (RUN_DIR / "holdout_log.jsonl").read_text().splitlines() if l.strip()]
lock, met, split = J("holdout_lock.json"), J("holdout_metrics.json"), J("split.json")
e = log_lines[0]
t_call = datetime.fromisoformat(e["timestamp"]).timestamp()
mt = {p: os.path.getmtime(RUN_DIR / p) for p in
      ["selection.json", "selected_model.py", "features.py", "06_holdout.py", "split.json", "cv_results.csv",
       "audit_pre.json", "holdout_metrics.json", "holdout_groups.json", "holdout_summary.json", "holdout.md"]}
print("E1 log entries:", len(log_lines), "| lock==log:", lock == e,
      "| metrics header==log:", all(met[k] == e[k] for k in e),
      "| final_model==selection:", e["final_model"] == sel["selected_model"],
      "| threshold==selection:", e["threshold"] == sel["threshold"],
      "| test_hash==split==audit_pre:", e["test_hash"] == split["test_hash"]
      == J("audit_pre.json")["findings"][0]["test_hash"],
      "| models_scored:", e["models_scored"])
for p, t in mt.items():
    print(f"E1 mtime {p:22s} {t - t_call:+9.1f}s vs hold-out call")
print("E1 selection.json older than call:", mt["selection.json"] < t_call,
      "| split.json older:", mt["split.json"] < t_call, "| 06_holdout.py older:", mt["06_holdout.py"] < t_call)

# ---- E2: 06_holdout.py static checks
src = (RUN_DIR / "06_holdout.py").read_text()
code = re.sub(r'"""[\s\S]*?"""', "", src, count=1)
code_nocomment = "\n".join(l.split("#")[0] for l in code.splitlines())
calls = re.findall(r"evaluate_on_holdout\(", code_nocomment)
print("E2 evaluate_on_holdout( call sites (code, excl. docstring/strings in md):",
      len([l for l in code_nocomment.splitlines() if re.search(r"=\s*evaluate_on_holdout\(", l)]),
      "| THRESH assignments:", len(re.findall(r"^\s*THRESH\s*=", code_nocomment, re.M)),
      "| FINAL assignments:", len(re.findall(r"^\s*FINAL\s*=", code_nocomment, re.M)),
      "| writes selection.json:", bool(re.search(r"selection\.json.*write|SELECTION.*write", code_nocomment)),
      "| to_csv/np.save:", bool(re.search(r"to_csv|np\.save|savetxt", code_nocomment)))

# ---- E3: rebuilt selected pipeline reproduces CV score and OOF threshold (training only)
est = pipe.steps[-1][1]
hp_ok = all(est.get_params()[k] == v for k, v in sel["hyperparameters"].items())
oof = cross_val_predict(S.build_selected_pipeline(), X_train, y_train, cv=stratified_cv(SEED),
                        method="predict_proba")[:, 1]
thr, f1 = select_threshold_oof(S.build_selected_pipeline(), X_train, y_train, seed=SEED)
print(f"E3 estimator={type(est).__name__} hp match={hp_ok} | OOF thr={thr:.2f} F1={f1:.4f} "
      f"(selection {sel['threshold']} / {sel['oof_f1_at_threshold']}) | pooled OOF ROC-AUC={roc_auc_score(y_train, oof):.4f} "
      f"PR-AUC={average_precision_score(y_train, oof):.4f}")

# ---- E4: hold-out metrics internally consistent (from stored confusion counts only)
res = met["results"]
n_pos_expected = round(split["positive_rate_test"] * split["n_test"])
for n, r in res.items():
    c = r["confusion"]
    tot, pos = sum(c.values()), c["tp"] + c["fn"]
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    ok = (tot == met["n_test"] and pos == n_pos_expected and abs(prec - r["precision"]) < 1e-12
          and abs(c["tp"] / pos - r["recall"]) < 1e-12 and abs((c["tp"] + c["tn"]) / tot - r["accuracy"]) < 1e-12)
    print(f"E4 {n:28s} thr={r['threshold']} confusion-consistent={ok} roc={r['roc_auc']:.4f} pr={r['pr_auc']:.4f}")

# ---- E5: per-group metrics consistency (group sizes from test FEATURES; label aggregates from stage 6)
G = J("holdout_groups.json")
cf = res[sel["selected_model"]]["confusion"]
for col in ("sex", "race"):
    rows = G[col]
    counts = X_test[col].astype(str).value_counts().to_dict()
    n_ok = all(counts.get(r["group"]) == r["n"] for r in rows) and sum(r["n"] for r in rows) == len(X_test)
    tp = sum(round(r["recall"] * r["n_positive"]) for r in rows)
    pp = sum(r["n_predicted_positive"] for r in rows)
    prec_ok = all(abs(round(r["recall"] * r["n_positive"]) / r["n_predicted_positive"] - r["precision"]) < 1e-9
                  for r in rows if r["n_predicted_positive"])
    rate_ok = all(abs(r["n_predicted_positive"] / r["n"] - r["positive_prediction_rate"]) < 1e-12 for r in rows)
    print(f"E5 {col}: group n match test features={n_ok} | sum positives={sum(r['n_positive'] for r in rows)} "
          f"(overall {cf['tp'] + cf['fn']}) | sum TP={tp} (overall {cf['tp']}) | sum pred+={pp} "
          f"(overall {cf['tp'] + cf['fp']}) | precision/rate consistent={prec_ok and rate_ok} "
          f"| small-group flags={[r['group'] for r in rows if r['small_group_warning']]}")

# ---- E6: plausibility of hold-out vs CV. Training-only estimate of the sampling SD of a 9,758-row test set:
# bootstrap (with replacement) samples of n_test rows from the training OOF predictions.
rng = np.random.default_rng(SEED)
yt = y_train.to_numpy()
ra, pa = [], []
for _ in range(1000):
    i = rng.integers(0, len(yt), met["n_test"])
    ra.append(roc_auc_score(yt[i], oof[i]))
    pa.append(average_precision_score(yt[i], oof[i]))
sd_r, sd_p = float(np.std(ra)), float(np.std(pa))
h = res[sel["selected_model"]]
z_r = (h["roc_auc"] - sel["cv_primary_mean"]) / np.hypot(sd_r, sel["cv_primary_std"] / np.sqrt(5))
z_p = (h["pr_auc"] - sel["cv_pr_auc_mean"]) / np.hypot(sd_p, sel["cv_pr_auc_std"] / np.sqrt(5))
print(f"E6 sampling SD at n={met['n_test']} (train OOF bootstrap): ROC-AUC {sd_r:.4f}, PR-AUC {sd_p:.4f}")
print(f"E6 selected: ROC gap {h['roc_auc'] - sel['cv_primary_mean']:+.4f} z={z_r:+.2f}; "
      f"PR gap {h['pr_auc'] - sel['cv_pr_auc_mean']:+.4f} z={z_p:+.2f}")
cv = pd.read_csv(RUN_DIR / "cv_results.csv").set_index("model")
for n, row in {"baseline_logreg": "baseline_logreg", "ref_no_capital": "baseline_logreg__ABL_no_capital",
               "ref_hist_gb_default__full": "hist_gb_default__full"}.items():
    print(f"E6 {n:28s} dROC={res[n]['roc_auc'] - cv.loc[row, 'cv_roc_auc_mean']:+.4f} "
          f"dPR={res[n]['pr_auc'] - cv.loc[row, 'cv_pr_auc_mean']:+.4f} "
          f"dBrier={res[n]['brier'] - cv.loc[row, 'cv_brier_mean']:+.4f}")
print(f"E6 test vs train positive rate: {split['positive_rate_test']:.5f} vs {split['positive_rate_train']:.5f}")

# ---- E7: no test labels / per-row predictions on disk in runs/adult
sus = []
for p in RUN_DIR.rglob("*"):
    if not p.is_file() or p.suffix in (".png", ".py", ".pyc") or p.name == "split.json":
        continue
    if p.suffix in (".npy", ".npz", ".pkl", ".pickle", ".joblib", ".parquet", ".feather"):
        sus.append(f"{p.name}: binary array/model file")
        continue
    txt = p.read_text(errors="ignore")
    if p.suffix == ".csv" and len(pd.read_csv(p)) >= 1000:
        sus.append(f"{p.name}: {len(pd.read_csv(p))} rows")
    if p.suffix in (".json", ".jsonl"):
        def walk(o, path=""):
            if isinstance(o, list) and len(o) >= 500:
                sus.append(f"{p.name}{path}: list len {len(o)}")
            for k, v in (o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, list) else []):
                walk(v, f"{path}/{k}")
        for line in (txt.splitlines() if p.suffix == ".jsonl" else [txt]):
            if line.strip():
                walk(json.loads(line))
print("E7 split.json keys:", sorted(split), "| per-row / label-like artifacts found:", sus or "none")
