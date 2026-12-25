"""Run the Streamlit app headlessly and check it renders without errors.
Skipped when the pipeline outputs (trained model etc.) are not present."""

import pytest
from streamlit.testing.v1 import AppTest

from src.data import PROCESSED_DIR, ROOT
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


def test_app_renders_without_error() -> None:
    at = _run()
    assert not at.exception
    assert len(at.metric) == 2  # predicted probability and threshold
    assert at.metric[0].value.endswith("%")


def test_better_external_scores_lower_the_risk() -> None:
    at = _run()
    base = float(at.metric[0].value.rstrip("%"))
    for s in at.slider:
        if s.label.startswith("External score"):
            s.set_value(0.9)
    at.run()
    assert not at.exception
    assert float(at.metric[0].value.rstrip("%")) < base
