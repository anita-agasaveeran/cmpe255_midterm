"""Stage 7 (titanic): post-hold-out leakage audit.

Run from repo root:  PYTHONPATH=src:runs/titanic .venv/bin/python runs/titanic/07_audit_post.py
Writes runs/titanic/audit_post.json (via dsagents.run_audit, stage="post"). Extra checks only print.

Hold-out LABELS are never indexed here. Extras use: the hold-out bookkeeping files, file mtimes,
training labels, and test FEATURES only (as run_audit's adversarial check does). Hold-out numbers are
taken from holdout_metrics.json, not recomputed.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, cross_val_score

from dsagents import load_dataset, load_train, run_audit, stratified_cv
from dsagents.split import load_test_features

DATASET, STAGE, SEED = "titanic", "post", 42
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR))
import selected_model as S  # noqa: E402

X, y, _ = load_dataset(DATASET)
y = y.astype(int)
pipe = S.build_selected_pipeline()
sel = S.load_selection()

report = run_audit(X=X, y=y, run_dir=RUN_DIR, model=pipe, dataset=DATASET, stage=STAGE, seed=SEED)
print("AUTOMATED VERDICT:", report["verdict"])
for f in report["findings"]:
    print(f"  [{f['severity']:8s}] {f['check']:26s} {f['status']:5s} {f['detail']}")

# ---- extra A: hold-out bookkeeping consistency
log = [json.loads(l) for l in (RUN_DIR / "holdout_log.jsonl").read_text().splitlines() if l.strip()]
lock = json.loads((RUN_DIR / "holdout_lock.json").read_text())
met = json.loads((RUN_DIR / "holdout_metrics.json").read_text())
split = json.loads((RUN_DIR / "split.json").read_text())
e = log[0]
A = {
    "log_entries": len(log),
    "final_model_matches_selection": e["final_model"] == sel["selected_model"],
    "threshold_matches_selection": float(e["threshold"]) == float(sel["threshold"]),
    "metrics_final_threshold": met["results"][sel["selected_model"]]["threshold"],
    "test_hash_matches_split_json": e["test_hash"] == split.get("test_hash"),
    "lock_equals_log_entry": lock == e,
    "metrics_timestamp_equals_log": met["timestamp"] == e["timestamp"],
    "n_test": e["n_test"], "models_scored": e["models_scored"],
}
print("EXTRA A bookkeeping:", json.dumps(A))

# ---- extra B: file timing (selection.json must predate the hold-out call)
t_call = datetime.fromisoformat(e["timestamp"]).timestamp()
mt = lambda p: (RUN_DIR / p).stat().st_mtime  # noqa: E731
print(f"EXTRA B selection.json mtime - hold-out call = {mt('selection.json') - t_call:+.1f} s (must be < 0)")
for p in ("features.py", "selected_model.py", "04_model.py", "06_holdout.py", "split.json"):
    print(f"        {p:18s} {mt(p) - t_call:+.1f} s")
after = sorted(str(p.relative_to(RUN_DIR)) for p in RUN_DIR.rglob("*")
               if p.is_file() and p.stat().st_mtime > t_call and "__pycache__" not in p.parts)
print("        files modified after the call:", after)

# ---- extra C: rebuild reproduces CV
X_train, y_train = load_train(X, y, RUN_DIR)
X_test = load_test_features(X, y, RUN_DIR)          # features only
del X, y                                            # drop the object holding test labels
auc = cross_val_score(S.build_selected_pipeline(), X_train, y_train, cv=stratified_cv(SEED), scoring="roc_auc")
print(f"EXTRA C rebuild CV ROC-AUC = {auc.mean():.4f} +/- {auc.std():.4f} "
      f"(selection.json {sel['cv_primary_mean']} +/- {sel['cv_primary_std']})")

# ---- extra D: is hold-out AUC plausible as sampling variation? (training labels only)
ho_auc = met["results"][sel["selected_model"]]["roc_auc"]
cm = met["results"][sel["selected_model"]]["confusion"]
n_pos, n_neg = cm["tp"] + cm["fn"], cm["tn"] + cm["fp"]
yt = y_train.to_numpy()
oof = cross_val_predict(S.build_selected_pipeline(), X_train, y_train, cv=stratified_cv(SEED),
                        method="predict_proba")[:, 1]
pooled = roc_auc_score(yt, oof)
rng = np.random.default_rng(SEED)
pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
sub = np.array([roc_auc_score(np.r_[np.ones(n_pos), np.zeros(n_neg)],
                              np.r_[oof[rng.choice(pos, n_pos, replace=False)],
                                    oof[rng.choice(neg, n_neg, replace=False)]]) for _ in range(5000)])
# Hanley-McNeil SE of an AUC of ~CV level on a test set of this size
a = sel["cv_primary_mean"]; q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
se_hm = np.sqrt((a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg))
print(f"EXTRA D hold-out AUC {ho_auc:.4f}; pooled OOF AUC (train) {pooled:.4f}")
print(f"        {n_pos}+/{n_neg}- subsamples of OOF preds: mean {sub.mean():.4f} sd {sub.std():.4f}, "
      f"P(AUC >= hold-out) = {(sub >= ho_auc).mean():.4f}; 97.5th pct {np.percentile(sub, 97.5):.4f}")
print(f"        Hanley-McNeil SE at AUC {a:.3f}, n={n_pos}/{n_neg}: {se_hm:.4f}; z = {(ho_auc - a) / se_hm:+.2f}")

# ---- extra E: label-free 'model-implied' AUC: is the test FEATURE mix easier than training?
# If p is calibrated, E[AUC | features] is obtained by drawing labels ~ Bernoulli(p).
final = clone(S.build_selected_pipeline()).fit(X_train, y_train)
p_test = final.predict_proba(X_test)[:, 1]
def implied_auc(p, n=2000):
    vals = []
    for _ in range(n):
        lab = (rng.random(len(p)) < p).astype(int)
        if 0 < lab.sum() < len(lab):
            vals.append(roc_auc_score(lab, p))
    return float(np.mean(vals)), float(np.std(vals))
it, isd = implied_auc(oof)
ie, esd = implied_auc(p_test)
print(f"EXTRA E model-implied AUC: train OOF {it:.4f} (sd {isd:.4f}); test features {ie:.4f} (sd {esd:.4f})")
print(f"        mean |p-0.5|: train OOF {np.abs(oof - .5).mean():.4f}, test {np.abs(p_test - .5).mean():.4f}; "
      f"mean p_test {p_test.mean():.4f} (train prevalence {yt.mean():.4f})")
