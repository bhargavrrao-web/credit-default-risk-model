"""Loading the raw Home Credit files and creating the train / holdout split."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42  # one fixed seed everywhere, so every run gives the same split
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
HOLDOUT_PATH = PROCESSED_DIR / "holdout.csv"


def load_application() -> pd.DataFrame:
    """Main table: one row per loan application (one row per applicant)."""
    return pd.read_csv(RAW_DIR / "application_train.csv")


def load_bureau() -> pd.DataFrame:
    """Credits the applicant had at OTHER lenders (many rows per applicant)."""
    return pd.read_csv(RAW_DIR / "bureau.csv")


def load_previous_application() -> pd.DataFrame:
    """Earlier applications at Home Credit itself (many rows per applicant)."""
    return pd.read_csv(RAW_DIR / "previous_application.csv")


def make_split(test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split and save both parts to data/processed.

    Stratify on TARGET: defaults are only ~8%, so a plain random split could give
    the two parts slightly different default rates. Stratifying keeps them equal.
    The 20% part is the FINAL HOLDOUT: nobody looks at it until Phase 6.
    """
    df = load_application()
    train, holdout = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=SEED
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    holdout.to_csv(HOLDOUT_PATH, index=False)
    return train, holdout


def load_train() -> pd.DataFrame:
    """The 80% training part. Safe to use for EDA, features, CV and tuning."""
    return pd.read_csv(TRAIN_PATH)


def load_holdout() -> pd.DataFrame:
    """The 20% holdout. ONLY call this in Phase 6 (final evaluation, once)."""
    return pd.read_csv(HOLDOUT_PATH)


if __name__ == "__main__":
    tr, ho = make_split()
    print(f"train {tr.shape}, default rate {tr[TARGET].mean():.4f}")
    print(f"holdout {ho.shape}, default rate {ho[TARGET].mean():.4f}")
