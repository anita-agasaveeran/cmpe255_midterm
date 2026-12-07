"""Offline tests (synthetic data) proving the guardrails catch the cheats they target."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from dsagents import (
    HoldoutAlreadyUsedError,
    SplitIntegrityError,
    TitanicFeatures,
    baseline_models,
    cross_validate_models,
    evaluate_on_holdout,
    load_train,
    make_holdout_split,
    run_audit,
)
from dsagents.audit import check_known_leaky_columns, check_pipeline_encapsulation


def make_data(n=600, seed=0):
    X, y = make_classification(n_samples=n, n_features=5, n_informative=3,
                               weights=[0.7], random_state=seed)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    rng = np.random.default_rng(seed)
    df["color"] = rng.choice(["red", "green", "blue"], n).astype(object)
    df.loc[rng.random(n) < 0.1, "x0"] = np.nan
    df.loc[rng.random(n) < 0.1, "color"] = np.nan
    return df, pd.Series(y, name="target")


def run_honest_cv(X, y, run_dir, selected="baseline_logreg"):
    make_holdout_split(X, y, run_dir)
    X_tr, y_tr = load_train(X, y, run_dir)
    models = baseline_models()
    cross_validate_models(models, X_tr, y_tr, out_path=run_dir / "cv_results.csv")
    (run_dir / "selection.json").write_text(json.dumps({"selected_model": selected}))
    return models, X_tr, y_tr


def test_split_is_stratified_and_frozen(tmp_path):
    X, y = make_data()
    rec = make_holdout_split(X, y, tmp_path)
    assert abs(rec["positive_rate_train"] - rec["positive_rate_test"]) < 0.01
    assert make_holdout_split(X, y, tmp_path)["test_hash"] == rec["test_hash"]
    with pytest.raises(SplitIntegrityError):
        make_holdout_split(X, y, tmp_path, seed=7)  # re-rolling the split is refused


def test_split_detects_changed_data(tmp_path):
    X, y = make_data()
    make_holdout_split(X, y, tmp_path)
    X2 = X.copy()
    X2.iloc[0, 1] += 1.0
    with pytest.raises(SplitIntegrityError):
        load_train(X2, y, tmp_path)


def test_holdout_can_only_be_used_once(tmp_path):
    X, y = make_data()
    models, X_tr, y_tr = run_honest_cv(X, y, tmp_path)
    fitted = {k: clone(m).fit(X_tr, y_tr) for k, m in models.items()}
    evaluate_on_holdout(fitted, X, y, tmp_path, final_model="baseline_logreg")
    with pytest.raises(HoldoutAlreadyUsedError):
        evaluate_on_holdout(fitted, X, y, tmp_path, final_model="baseline_logreg")


def test_honest_run_gets_go(tmp_path):
    X, y = make_data()
    models, X_tr, y_tr = run_honest_cv(X, y, tmp_path)
    pre = run_audit(X=X, y=y, run_dir=tmp_path, model=models["baseline_logreg"],
                    dataset=None, stage="pre", check_git=False)
    assert pre["verdict"] == "go", pre
    fitted = {k: clone(m).fit(X_tr, y_tr) for k, m in models.items()}
    evaluate_on_holdout(fitted, X, y, tmp_path, final_model="baseline_logreg")
    post = run_audit(X=X, y=y, run_dir=tmp_path, model=models["baseline_logreg"],
                     dataset=None, stage="post", check_git=False)
    assert post["verdict"] == "go", post


def test_planted_target_leak_gets_stop(tmp_path):
    X, y = make_data()
    X["leak"] = y.astype(float)  # a feature that is the answer
    models, _, _ = run_honest_cv(X, y, tmp_path)
    report = run_audit(X=X, y=y, run_dir=tmp_path, model=models["baseline_logreg"],
                       dataset=None, stage="pre", check_git=False)
    assert report["verdict"] == "stop"
    probe = next(f for f in report["findings"] if f["check"] == "single_feature_probe")
    assert probe["status"] == "fail" and "leak" in probe["detail"]


def test_testing_a_different_model_than_cv_selected_gets_stop(tmp_path):
    X, y = make_data()
    models, X_tr, y_tr = run_honest_cv(X, y, tmp_path, selected="baseline_logreg")
    fitted = {k: clone(m).fit(X_tr, y_tr) for k, m in models.items()}
    evaluate_on_holdout(fitted, X, y, tmp_path, final_model="baseline_dummy_prior")
    report = run_audit(X=X, y=y, run_dir=tmp_path, model=models["baseline_logreg"],
                       dataset=None, stage="post", check_git=False)
    assert report["verdict"] == "stop"


def test_bare_estimator_without_pipeline_is_flagged():
    assert check_pipeline_encapsulation(LogisticRegression())["status"] == "fail"


def test_titanic_post_outcome_columns_are_flagged():
    assert check_known_leaky_columns(["age", "boat"], "titanic")["status"] == "fail"
    assert check_known_leaky_columns(["age", "sex"], "titanic")["status"] == "pass"


def test_titanic_features_are_stateless():
    df = pd.DataFrame({
        "name": ["Braund, Mr. Owen", "Cumings, Mrs. John", "Rothes, the Countess. of"],
        "sibsp": [1, 1, 0], "parch": [0, 0, 0],
        "cabin": [np.nan, "C85", "B77"], "ticket": ["A", "B", "C"],
    })
    out = TitanicFeatures().fit(df.iloc[:1]).transform(df)
    assert list(out["title"]) == ["Mr", "Mrs", "Rare"]
    assert list(out["family_size"]) == [2.0, 2.0, 1.0]
    assert "name" not in out and "ticket" not in out
