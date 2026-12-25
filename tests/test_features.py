"""Tests for src/features.py using tiny hand-made tables (answers checkable by hand)."""

import numpy as np
import pandas as pd
import pytest

from src.data import ID_COL, TARGET
from src.features import (
    aggregate_bureau,
    aggregate_previous,
    build_features,
    clean_application,
    feature_columns,
)


@pytest.fixture()
def app() -> pd.DataFrame:
    return pd.DataFrame(
        {
            ID_COL: [1, 2, 3],
            TARGET: [0, 1, 0],
            "AMT_INCOME_TOTAL": [100.0, 200.0, 0.0],  # applicant 3: zero income
            "AMT_CREDIT": [500.0, 400.0, 300.0],
            "AMT_ANNUITY": [50.0, 20.0, 10.0],
            "AMT_GOODS_PRICE": [250.0, 400.0, 300.0],
            "DAYS_EMPLOYED": [-1000, 365243, -500],  # applicant 2: placeholder
            "DAYS_BIRTH": [-10000, -20000, -5000],
        }
    )


@pytest.fixture()
def bureau() -> pd.DataFrame:
    # applicant 1 has 3 credits (2 active); applicant 2 and 3 have none;
    # applicant 99 is not in our table at all
    return pd.DataFrame(
        {
            ID_COL: [1, 1, 1, 99],
            "SK_ID_BUREAU": [10, 11, 12, 13],
            "CREDIT_ACTIVE": ["Active", "Active", "Closed", "Active"],
            "AMT_CREDIT_SUM_OVERDUE": [5.0, 0.0, 1.0, 0.0],
            "CREDIT_DAY_OVERDUE": [0, 30, 10, 0],
            "AMT_CREDIT_SUM_DEBT": [100.0, 50.0, 0.0, 0.0],
            "AMT_CREDIT_SUM": [200.0, 100.0, 300.0, 1.0],
        }
    )


@pytest.fixture()
def prev() -> pd.DataFrame:
    # applicant 1: 1 approved + 1 refused, applicant 2: 1 approved
    return pd.DataFrame(
        {
            ID_COL: [1, 1, 2],
            "SK_ID_PREV": [20, 21, 22],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Approved"],
            "AMT_APPLICATION": [100.0, 300.0, 50.0],
            "AMT_CREDIT": [100.0, 0.0, 50.0],
        }
    )


def test_row_count_unchanged_and_no_duplicated_applicants(app, bureau, prev) -> None:
    out = build_features(app, bureau, prev)
    assert len(out) == len(app)  # merging must not add or drop rows
    assert out[ID_COL].is_unique  # and no applicant appears twice


def test_aggregates_are_one_row_per_applicant(bureau, prev) -> None:
    assert aggregate_bureau(bureau)[ID_COL].is_unique
    assert aggregate_previous(prev)[ID_COL].is_unique


def test_ratios_and_zero_division(app, bureau, prev) -> None:
    out = build_features(app, bureau, prev).set_index(ID_COL)
    assert out.loc[1, "CREDIT_INCOME_RATIO"] == 5.0
    assert out.loc[1, "ANNUITY_INCOME_RATIO"] == 0.5
    assert out.loc[1, "CREDIT_GOODS_RATIO"] == 2.0
    assert out.loc[1, "EMPLOYED_AGE_RATIO"] == pytest.approx(0.1)
    assert np.isnan(out.loc[3, "CREDIT_INCOME_RATIO"])  # zero income -> NaN, not inf


def test_placeholder_becomes_nan_with_flag(app) -> None:
    out = clean_application(app)
    assert out["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1, 0]
    assert np.isnan(out.loc[1, "DAYS_EMPLOYED"])


def test_bureau_and_previous_aggregates(app, bureau, prev) -> None:
    out = build_features(app, bureau, prev).set_index(ID_COL)
    assert out.loc[1, "BUREAU_COUNT"] == 3
    assert out.loc[1, "BUREAU_ACTIVE_COUNT"] == 2
    assert out.loc[1, "BUREAU_OVERDUE_SUM"] == 6.0
    assert out.loc[1, "BUREAU_MAX_DAYS_OVERDUE"] == 30
    assert out.loc[1, "PREV_APPROVED_COUNT"] == 1
    assert out.loc[1, "PREV_REFUSED_COUNT"] == 1
    assert out.loc[1, "PREV_REFUSED_RATE"] == 0.5
    assert out.loc[1, "PREV_AMT_APPLICATION_MEAN"] == 200.0


def test_no_history_gives_zero_counts_and_nan_amounts(app, bureau, prev) -> None:
    out = build_features(app, bureau, prev).set_index(ID_COL)
    assert out.loc[3, "BUREAU_COUNT"] == 0 and out.loc[3, "PREV_COUNT"] == 0
    assert np.isnan(out.loc[3, "BUREAU_DEBT_SUM"])  # unknown, not zero


def test_features_do_not_use_the_target(app, bureau, prev) -> None:
    """Flip every TARGET value: if any feature used it, some feature would change."""
    flipped = app.assign(**{TARGET: 1 - app[TARGET]})
    a = build_features(app, bureau, prev).drop(columns=TARGET)
    b = build_features(flipped, bureau, prev).drop(columns=TARGET)
    pd.testing.assert_frame_equal(a, b)
    assert TARGET not in feature_columns(build_features(app, bureau, prev))
