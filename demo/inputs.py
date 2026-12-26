"""The 15 applicant inputs on the page and how they become a full 137-feature model row.

Every other feature is filled with the typical training value (see reports/demo_defaults.json).
This logic is shared by the Streamlit page and by src/app_defaults.py (which picks example
applicants), so both always build rows the same way.
"""

import numpy as np
import pandas as pd

from src.features import add_ratios

EDUCATION = [
    "Secondary / secondary special",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Academic degree",
]
GENDERS = ["F", "M"]

# (min, max) of each numeric input: used by the widgets and when choosing examples
RANGES: dict[str, tuple[float, float]] = {
    "ext1": (0.0, 1.0),
    "ext2": (0.0, 1.0),
    "ext3": (0.0, 1.0),
    "years_employed": (0.0, 40.0),
    "age": (20, 69),
    "income": (20_000.0, 5_000_000.0),
    "credit": (10_000.0, 4_000_000.0),
    "annuity": (1_000.0, 250_000.0),
    "goods": (10_000.0, 4_000_000.0),
    "debt": (0.0, 5_000_000.0),
    "bureau_count": (0, 50),
    "prev_count": (0, 50),
}
MONEY_KEYS = ["income", "credit", "annuity", "goods", "debt"]
INPUT_KEYS = [*RANGES, "prev_refused", "education", "gender"]


def start_values(defaults: dict) -> dict:
    """Starting inputs: typical training values where we have them, plain defaults otherwise
    (the same starting point the page has always used)."""
    d = defaults["defaults"]
    return {
        "ext1": float(d["EXT_SOURCE_1"] or 0.5),
        "ext2": float(d["EXT_SOURCE_2"] or 0.5),
        "ext3": float(d["EXT_SOURCE_3"] or 0.5),
        "years_employed": 6.0,
        "age": 40,
        "income": float(d["AMT_INCOME_TOTAL"]),
        "credit": float(d["AMT_CREDIT"]),
        "annuity": float(d["AMT_ANNUITY"]),
        "goods": float(d["AMT_GOODS_PRICE"]),
        "debt": 0.0,
        "bureau_count": 3,
        "prev_count": 2,
        "prev_refused": 0,
        "education": EDUCATION[0],
        "gender": "F",
    }


def build_frame(defaults: dict, v: pd.DataFrame) -> pd.DataFrame:
    """One model row per row of `v`: typical values everywhere, overridden by the inputs."""
    df = pd.DataFrame([defaults["defaults"]] * len(v))
    df["EXT_SOURCE_1"] = v["ext1"].to_numpy()
    df["EXT_SOURCE_2"] = v["ext2"].to_numpy()
    df["EXT_SOURCE_3"] = v["ext3"].to_numpy()
    df["DAYS_BIRTH"] = -v["age"].to_numpy() * 365  # DAYS_ columns are negative
    df["DAYS_EMPLOYED"] = -v["years_employed"].to_numpy() * 365
    df["DAYS_EMPLOYED_ANOM"] = 0
    df["AMT_INCOME_TOTAL"] = v["income"].to_numpy()
    df["AMT_CREDIT"] = v["credit"].to_numpy()
    df["AMT_ANNUITY"] = v["annuity"].to_numpy()
    df["AMT_GOODS_PRICE"] = v["goods"].to_numpy()
    df["CODE_GENDER"] = v["gender"].to_numpy()
    df["NAME_EDUCATION_TYPE"] = v["education"].to_numpy()
    df["BUREAU_DEBT_SUM"] = v["debt"].to_numpy()
    df["BUREAU_COUNT"] = v["bureau_count"].to_numpy()
    df["PREV_COUNT"] = v["prev_count"].to_numpy()
    df["PREV_REFUSED_COUNT"] = v["prev_refused"].to_numpy()
    count = v["prev_count"].to_numpy(dtype=float)
    df["PREV_REFUSED_RATE"] = v["prev_refused"].to_numpy(dtype=float) / np.where(
        count > 0, count, np.nan
    )
    df = df[defaults["columns"]]
    return add_ratios(df)[defaults["columns"]]  # recompute the 4 ratios from the new inputs


def build_row(defaults: dict, values: dict) -> pd.DataFrame:
    return build_frame(defaults, pd.DataFrame([values]))
