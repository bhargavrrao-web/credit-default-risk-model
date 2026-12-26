"""Run the Streamlit app headlessly and check it renders without errors and shows exactly what
the model and the (unchanged) threshold logic compute. Skipped when pipeline outputs are missing."""

import json
import re

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from demo.inputs import build_row, start_values
from demo.ui import pct
from src.data import PROCESSED_DIR, ROOT, TARGET
from src.decision import best_threshold, cost_curve
from src.train import REPORTS

NEEDED = [
    PROCESSED_DIR / "final_model.joblib",
    PROCESSED_DIR / "train_oof_predictions.csv",
    PROCESSED_DIR / "train.csv",
    REPORTS / "demo_defaults.json",
]
pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in NEEDED), reason="run the pipeline first"
)


def _run() -> AppTest:
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()


def _sentence(at: AppTest) -> tuple[float, float]:
    """(predicted risk, approval limit) in percent, read from the sentence on the page."""
    text = next(m.value for m in at.markdown if "Predicted default risk is" in m.value)
    risk, limit = re.findall(r"(\d+\.\d)%", text)[:2]
    return float(risk), float(limit)


def _set(at: AppTest, prefix: str, value: float) -> None:
    for s in at.slider:
        if s.label.startswith(prefix):
            s.set_value(value)


def test_app_renders_and_matches_the_model_and_threshold_logic() -> None:
    at = _run()
    assert not at.exception
    # Expected values computed independently of the page, from the model and decision code
    defaults = json.loads((REPORTS / "demo_defaults.json").read_text(encoding="utf-8"))
    model = joblib.load(PROCESSED_DIR / "final_model.joblib")
    prob = float(model.predict_proba(build_row(defaults, start_values(defaults)))[0, 1])
    y = pd.read_csv(PROCESSED_DIR / "train.csv", usecols=[TARGET])[TARGET].to_numpy()
    oof = pd.read_csv(PROCESSED_DIR / "train_oof_predictions.csv")["prob"].to_numpy()
    limit = best_threshold(cost_curve(y, oof, 5.0, 1.0))
    assert _sentence(at) == (float(pct(prob)[:-1]), float(pct(limit)[:-1]))


def test_better_external_scores_lower_the_risk() -> None:
    at = _run()
    base, _ = _sentence(at)
    _set(at, "External credit score", 0.9)
    at.run()
    assert not at.exception
    assert _sentence(at)[0] < base


def test_cost_ratio_moves_the_limit_and_nothing_else() -> None:
    at = _run()
    risk, limit = _sentence(at)
    _set(at, "Cost of a missed default", 10.0)
    at.run()
    assert not at.exception
    new_risk, new_limit = _sentence(at)
    assert new_risk == risk  # the applicant's risk does not depend on the cost assumption
    assert new_limit < limit  # a costlier missed default makes the rule stricter


def test_every_input_group_is_present() -> None:
    at = _run()
    labels = [e.label for e in at.expander]
    for group in ["Credit scores", "Work and income", "Loan", "Credit history", "Sensitive inputs"]:
        assert group in labels
