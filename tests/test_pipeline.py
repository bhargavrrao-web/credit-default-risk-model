"""Tests for metrics and Pipelines on tiny fake data."""

import numpy as np
import pandas as pd
import pytest

from src.data import SEED
from src.evaluate import ks_statistic, mean_std, score_all
from src.pipeline import build_lgbm, build_logreg, split_columns


@pytest.fixture()
def fake() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(SEED)
    n = 400
    X = pd.DataFrame(
        {
            "num_a": rng.normal(size=n),
            "num_b": np.where(rng.random(n) < 0.2, np.nan, rng.normal(size=n)),  # has NaN
            "cat_a": rng.choice(["x", "y", None], size=n),  # has missing text
        }
    )
    y = pd.Series((X["num_a"] + rng.normal(size=n) > 1).astype(int))  # num_a carries signal
    return X, y


def test_ks_perfect_and_useless_scores() -> None:
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0  # perfect separation
    assert ks_statistic(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.0  # no information


def test_score_all_and_mean_std() -> None:
    s = score_all(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert s == {"roc_auc": 1.0, "pr_auc": 1.0, "ks": 1.0}
    assert mean_std([1.0, 3.0]) == (2.0, pytest.approx(1.4142135))


def test_split_columns(fake) -> None:
    X, _ = fake
    assert split_columns(X) == (["num_a", "num_b"], ["cat_a"])


@pytest.mark.parametrize("build", [build_logreg, build_lgbm])
def test_pipelines_fit_predict_with_nan_and_unseen_category(build, fake) -> None:
    X, y = fake
    model = build(X).fit(X, y)
    new = X.head(5).copy()
    new["cat_a"] = "never_seen_in_training"  # must not crash
    prob = model.predict_proba(new)[:, 1]
    assert prob.shape == (5,) and ((prob >= 0) & (prob <= 1)).all()


def test_imputer_learns_only_from_training_rows(fake) -> None:
    """Leakage check: after fit, the stored median must be the TRAIN median,
    not the median of train + validation."""
    X, y = fake
    train_X, train_y = X.iloc[:300], y.iloc[:300]
    model = build_logreg(X).fit(train_X, train_y)
    imputer = model.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    expected = train_X[["num_a", "num_b"]].median().to_numpy()
    assert np.allclose(imputer.statistics_, expected)
    assert not np.allclose(imputer.statistics_, X[["num_a", "num_b"]].median().to_numpy())
