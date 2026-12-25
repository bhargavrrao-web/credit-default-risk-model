"""Tests for calibration helpers and metrics (tiny, fast, no real data)."""

import numpy as np
import pytest

from src.calibration import PlattScaler, fit_calibrators
from src.evaluate import brier, expected_calibration_error, update_results_section


def test_brier_known_values() -> None:
    assert brier(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    assert brier(np.array([0, 1]), np.array([0.5, 0.5])) == 0.25


def test_ece_zero_when_perfectly_calibrated_and_large_when_not() -> None:
    y = np.array(([0] * 9 + [1]) * 10)  # 10% defaults, spread evenly
    assert expected_calibration_error(y, np.full(100, 0.1)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.4)


def test_calibrators_fix_an_overconfident_model() -> None:
    """Scores say 30% but only 10% really default: calibrators should pull them down."""
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.10).astype(int)
    raw = np.full(5000, 0.30)
    for cal in fit_calibrators(raw, y).values():
        assert cal.predict(raw).mean() == pytest.approx(y.mean(), abs=0.01)


def test_platt_keeps_order_of_scores() -> None:
    rng = np.random.default_rng(1)
    raw = rng.random(2000)
    y = (rng.random(2000) < raw).astype(int)
    out = PlattScaler().fit(raw, y).predict(raw)
    assert (np.argsort(raw) == np.argsort(out)).all()  # monotone: ranking (AUC) unchanged


def test_update_results_section_replaces_only_its_own(tmp_path) -> None:
    p = tmp_path / "results.md"
    p.write_text("# Results\n\n## One\n\nold one\n\n## Two\n\ntwo body\n")
    update_results_section("One", "new one", p)
    update_results_section("Three", "three body", p)
    text = p.read_text()
    assert "new one" in text and "old one" not in text
    assert "two body" in text and "three body" in text
    assert text.count("## One") == 1
