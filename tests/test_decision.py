"""Tests for the cost logic, subgroup table and the one-touch holdout guard."""

import numpy as np
import pandas as pd
import pytest

from src import decision
from src.data import TARGET
from src.decision import (
    best_threshold,
    cost_curve,
    subgroup_table,
    theory_threshold,
)


def test_cost_curve_known_values() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    c = cost_curve(y, p, c_missed=5, c_lost=1, thresholds=[0.5, 0.0, 1.0]).set_index("threshold")
    # t=0.5: approve first two (both good) -> no cost; reject both defaulters (correct) -> cost 0
    assert c.loc[0.5, "cost"] == 0.0 and c.loc[0.5, "approval_rate"] == 0.5
    # t=0.0: reject everyone -> lose 2 good customers -> 2*1/4
    assert c.loc[0.0, "cost"] == 0.5
    # t=1.0: approve everyone -> 2 missed defaults -> 2*5/4
    assert c.loc[1.0, "cost"] == 2.5
    assert c.loc[1.0, "default_rate_approved"] == 0.5


def test_theory_threshold_for_5_to_1() -> None:
    assert theory_threshold(5, 1) == pytest.approx(1 / 6)


def test_best_threshold_matches_theory_when_probabilities_are_calibrated() -> None:
    """If predicted p really is the default chance, the cost-minimising cutoff is 1/6."""
    rng = np.random.default_rng(0)
    p = rng.beta(1.2, 8, size=200_000)
    y = (rng.random(len(p)) < p).astype(int)
    t = best_threshold(cost_curve(y, p, 5, 1))
    assert t == pytest.approx(1 / 6, abs=0.03)


def test_subgroup_table_columns_and_small_group_auc() -> None:
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame(
        {
            "g": ["a"] * 300 + ["b"] * 100,
            "prob": rng.random(n),
        }
    )
    df[TARGET] = (rng.random(n) < df["prob"]).astype(int)
    small = pd.concat([df, pd.DataFrame({"g": ["c", "c"], "prob": [0.1, 0.9], TARGET: [0, 1]})])
    out = subgroup_table(small, "g", t=0.5).set_index("group")
    assert set(out.columns) == {
        "n",
        "default_rate",
        "auc",
        "approval_rate",
        "default_rate_approved",
    }
    assert out.loc["a", "n"] == 300 and not np.isnan(out.loc["a", "auc"])
    assert np.isnan(out.loc["c", "auc"])  # 2 people: AUC suppressed, not reported as noise


def test_holdout_is_not_rescored_when_predictions_exist(tmp_path, monkeypatch) -> None:
    """The one-touch guard: if saved predictions exist, load_holdout must never be called."""
    saved = pd.DataFrame({"prob": [0.1, 0.2], TARGET: [0, 1]})
    path = tmp_path / "preds.csv"
    saved.to_csv(path, index=False)
    monkeypatch.setattr(decision, "HOLDOUT_PREDS", path)

    def boom():
        raise AssertionError("holdout was touched a second time")

    monkeypatch.setattr(decision, "load_holdout", boom)
    out = decision.holdout_predictions(X_train=None, y_train=None, params={})
    assert out["prob"].tolist() == [0.1, 0.2]
