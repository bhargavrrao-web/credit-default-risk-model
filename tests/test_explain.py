"""Tests for SHAP helpers on a tiny fake dataset."""

import numpy as np
import pandas as pd
import pytest

from src.data import SEED
from src.explain import (
    pick_applicants,
    plot_applicant,
    shap_matrix,
    top_contributions,
    top_features,
    transformed_frame,
    univariate_auc,
)
from src.pipeline import build_lgbm

SMALL = {"n_estimators": 30, "num_leaves": 7, "min_child_samples": 5}


@pytest.fixture()
def fitted():
    rng = np.random.default_rng(SEED)
    n = 500
    X = pd.DataFrame(
        {
            "strong": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "cat_a": rng.choice(["x", "y"], size=n),
        }
    )
    y = pd.Series((X["strong"] + 0.3 * rng.normal(size=n) > 0.8).astype(int))
    return build_lgbm(X, SMALL).fit(X, y), X, y


def test_transformed_frame_restores_original_names(fitted) -> None:
    model, X, _ = fitted
    assert sorted(transformed_frame(model, X).columns) == sorted(X.columns)


def test_shap_additivity(fitted) -> None:
    """The defining SHAP property: base + sum(contributions) = the model's raw score."""
    model, X, _ = fitted
    data = transformed_frame(model, X)
    lgbm = model.named_steps["model"]
    values, base = shap_matrix(lgbm, data)
    raw_score = lgbm.predict(data, raw_score=True)
    assert np.allclose(values.sum(axis=1) + base, raw_score, atol=1e-4)


def test_top_features_ranks_the_real_signal_first(fitted) -> None:
    model, X, _ = fitted
    data = transformed_frame(model, X)
    values, _ = shap_matrix(model.named_steps["model"], data)
    assert top_features(values, list(data.columns), k=2).index[0] == "strong"


def test_univariate_auc_flags_a_leaky_feature(fitted) -> None:
    _, X, y = fitted
    leaky = X.assign(leak=y * 10.0)  # a column that IS the target
    auc = univariate_auc(leaky, y, ["strong", "leak", "cat_a"])
    assert auc["leak"] == 1.0 and "cat_a" not in auc  # categories skipped


def test_pick_applicants_orders_by_risk() -> None:
    prob = np.linspace(0.01, 0.5, 1000)
    p = pick_applicants(prob)
    assert prob[p["approved"]] < prob[p["borderline"]] < prob[p["declined"]]


def test_top_contributions_pair_values_with_the_right_feature() -> None:
    """Regression test: SHAP columns and raw columns come in DIFFERENT orders.
    Labels must follow the feature NAME, not the position."""
    contrib = pd.Series({"cat_a": 0.9, "num_b": -0.5, "num_a": 0.1})  # SHAP order
    raw = pd.Series({"num_a": 1.5, "num_b": np.nan, "cat_a": "x"})  # raw order differs
    top = top_contributions(contrib, raw, k=2)
    assert top["label"].tolist() == ["cat_a = x", "num_b = missing"]
    assert top["shap"].tolist() == [0.9, -0.5]


def test_plot_applicant_writes_file(tmp_path) -> None:
    contrib = pd.Series({"a": 0.5, "b": -0.2, "c": 0.1})
    raw = pd.Series({"c": "text", "a": 1.5, "b": np.nan})
    out = tmp_path / "p.png"
    plot_applicant(contrib, raw, 0.1, "Test", out)
    assert out.exists() and out.stat().st_size > 0
