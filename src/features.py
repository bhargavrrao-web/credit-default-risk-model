"""Feature building.

Leakage note: everything here is a plain calculation per applicant (a ratio, or a
count/sum over THAT applicant's own past records). Nothing is learned from other rows
and TARGET is never used. So it is safe to run before the train/CV split.
Anything that LEARNS from data (imputing medians, scaling, encoding) lives in the
sklearn Pipeline (Phase 3), where it is fitted on training folds only.
"""

import numpy as np
import pandas as pd

from src.data import ID_COL, TARGET

DAYS_EMPLOYED_PLACEHOLDER = 365243  # EDA: means "no employment date" (pensioners etc.)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """numerator / denominator, but 0 in the denominator gives NaN instead of inf."""
    return numerator / denominator.replace(0, np.nan)


def clean_application(app: pd.DataFrame) -> pd.DataFrame:
    """Fix the DAYS_EMPLOYED placeholder: NaN plus a flag so the signal is kept."""
    app = app.copy()
    is_placeholder = app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER
    app["DAYS_EMPLOYED_ANOM"] = is_placeholder.astype(int)
    app.loc[is_placeholder, "DAYS_EMPLOYED"] = np.nan
    return app


def add_ratios(app: pd.DataFrame) -> pd.DataFrame:
    """Ratios often say more than raw amounts: a 500k loan means different things
    for a 50k income and a 500k income."""
    app = app.copy()
    app["CREDIT_INCOME_RATIO"] = _safe_ratio(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
    app["ANNUITY_INCOME_RATIO"] = _safe_ratio(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])
    app["CREDIT_GOODS_RATIO"] = _safe_ratio(app["AMT_CREDIT"], app["AMT_GOODS_PRICE"])
    # Both DAYS_ columns are negative, so the ratio is positive: share of life employed
    app["EMPLOYED_AGE_RATIO"] = _safe_ratio(app["DAYS_EMPLOYED"], app["DAYS_BIRTH"])
    return app


def aggregate_bureau(bureau: pd.DataFrame) -> pd.DataFrame:
    """One row per applicant summarising their credits at other lenders."""
    b = bureau.assign(IS_ACTIVE=(bureau["CREDIT_ACTIVE"] == "Active").astype(int))
    agg = b.groupby(ID_COL).agg(
        BUREAU_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
        BUREAU_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUREAU_MAX_DAYS_OVERDUE=("CREDIT_DAY_OVERDUE", "max"),
        BUREAU_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_CREDIT_MEAN=("AMT_CREDIT_SUM", "mean"),
    )
    return agg.reset_index()


def aggregate_previous(prev: pd.DataFrame) -> pd.DataFrame:
    """One row per applicant summarising earlier applications at Home Credit."""
    p = prev.assign(
        IS_APPROVED=(prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int),
        IS_REFUSED=(prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int),
    )
    agg = p.groupby(ID_COL).agg(
        PREV_COUNT=("SK_ID_PREV", "count"),
        PREV_APPROVED_COUNT=("IS_APPROVED", "sum"),
        PREV_REFUSED_COUNT=("IS_REFUSED", "sum"),
        PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
    )
    agg["PREV_REFUSED_RATE"] = agg["PREV_REFUSED_COUNT"] / agg["PREV_COUNT"]
    return agg.reset_index()


COUNT_COLUMNS = [
    "BUREAU_COUNT",
    "BUREAU_ACTIVE_COUNT",
    "PREV_COUNT",
    "PREV_APPROVED_COUNT",
    "PREV_REFUSED_COUNT",
]


def build_features(app: pd.DataFrame, bureau: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """Application table + ratios + bureau and previous-application aggregates.

    LEFT join: keeps every applicant exactly once, even with no history.
    """
    out = add_ratios(clean_application(app))
    out = out.merge(aggregate_bureau(bureau), on=ID_COL, how="left")
    out = out.merge(aggregate_previous(prev), on=ID_COL, how="left")
    # No history really means "0 credits", so counts become 0. Amounts stay NaN
    # (unknown) and are imputed later inside the Pipeline.
    out[COUNT_COLUMNS] = out[COUNT_COLUMNS].fillna(0)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columns the model may use: everything except the target and the ID."""
    return [c for c in df.columns if c not in (TARGET, ID_COL)]
