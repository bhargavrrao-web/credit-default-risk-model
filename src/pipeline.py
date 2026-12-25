"""One sklearn Pipeline per model.

Why Pipelines: the imputer, scaler and encoder are LEARNED from data (medians, means,
category lists). Inside a Pipeline, cross-validation re-fits them on each training fold
only, so nothing from the validation fold leaks in.
"""

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data import SEED


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split column NAMES into numeric and categorical (uses dtypes only, learns nothing)."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_logreg(X: pd.DataFrame) -> Pipeline:
    """Model A (baseline): median impute -> scale -> one-hot -> logistic regression."""
    numeric, categorical = split_columns(X)
    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),  # median: robust to outliers
                        ("scale", StandardScaler()),  # logistic regression needs similar scales
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        # ignore: a category unseen in training becomes all zeros, not a crash
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    # No class_weight: we want honest probabilities (needed for calibration, Phase 4)
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    return Pipeline([("prep", prep), ("model", model)])


# Model B: sensible LightGBM defaults. Not tuned on purpose, so C shows what tuning adds.
DEFAULT_LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,  # LightGBM only applies `subsample` when subsample_freq > 0
}


def build_lgbm(X: pd.DataFrame, params: dict | None = None) -> Pipeline:
    """Models B and C: ordinal-encode categories -> LightGBM.

    Trees do not need scaling, and LightGBM handles NaN itself, so no imputer here.
    """
    _, categorical = split_columns(X)
    prep = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,  # unseen -> -1
                ),
                categorical,
            )
        ],
        remainder="passthrough",  # numeric columns go straight through, NaN included
    )
    # Keep a DataFrame so LightGBM sees column names (needed later for SHAP labels)
    prep.set_output(transform="pandas")
    model = LGBMClassifier(
        **(params or DEFAULT_LGBM_PARAMS),
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("prep", prep), ("model", model)])
