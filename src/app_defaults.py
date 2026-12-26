"""Prepare the Streamlit what-if page.

1. reports/demo_defaults.json: a typical applicant. The page only lets people change 15 fields,
   but the model needs all 137 features, so the rest are filled with the training median
   (numbers) or most common value (text). Summary statistics only, safe to commit.
2. data/processed/demo_presets.json (git-ignored): three example applicants, taken from REAL
   training rows. Only the 15 fields the page shows are kept; the other features are typical
   values, exactly as on the page. Each row is scored with the final model the same way the page
   scores it, then picked by where its risk falls. Not committed: it holds row-level data.

Run:  python -m src.app_defaults
"""

import json

import joblib
import pandas as pd

from demo.inputs import EDUCATION, GENDERS, RANGES, build_frame
from src.data import PROCESSED_DIR, SEED
from src.decision import MODEL_PATH, TRAIN_OOF, best_threshold, cost_curve
from src.train import REPORTS, prepare_xy

PRESETS_PATH = PROCESSED_DIR / "demo_presets.json"
COST_RATIO = 5.0  # the page's starting cost ratio
N_CANDIDATES = 20_000
# Where each example sits among candidate applicants (low and high) or relative to the limit
LOW_QUANTILE, HIGH_QUANTILE = 0.10, 0.95


def typical_applicant(X: pd.DataFrame) -> dict:
    defaults: dict[str, float | str | None] = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            med = X[col].median()
            defaults[col] = None if pd.isna(med) else float(med)
        else:
            mode = X[col].mode(dropna=True)
            defaults[col] = None if mode.empty else str(mode.iloc[0])
    return {"columns": list(X.columns), "defaults": defaults}


def candidate_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Real applicants expressed as the page's 15 inputs, rounded to what the widgets can hold.
    Rows with any missing field, or a value outside the widget range, are dropped."""
    df = pd.DataFrame(
        {
            "ext1": X["EXT_SOURCE_1"].round(2),
            "ext2": X["EXT_SOURCE_2"].round(2),
            "ext3": X["EXT_SOURCE_3"].round(2),
            "years_employed": ((-X["DAYS_EMPLOYED"] / 365) * 2).round() / 2,  # slider step 0.5
            "age": (-X["DAYS_BIRTH"] / 365).round(),
            "income": X["AMT_INCOME_TOTAL"].round(),
            "credit": X["AMT_CREDIT"].round(),
            "annuity": X["AMT_ANNUITY"].round(),
            "goods": X["AMT_GOODS_PRICE"].round(),
            "debt": X["BUREAU_DEBT_SUM"].round(),
            "bureau_count": X["BUREAU_COUNT"],
            "prev_count": X["PREV_COUNT"],
            "prev_refused": X["PREV_REFUSED_COUNT"],
            "education": X["NAME_EDUCATION_TYPE"],
            "gender": X["CODE_GENDER"],
        }
    ).dropna()
    for key, (low, high) in RANGES.items():
        df = df[df[key].between(low, high)]
    df = df[df["education"].isin(EDUCATION) & df["gender"].isin(GENDERS)]
    df = df[df["prev_refused"] <= df["prev_count"]]
    for key in ["age", "bureau_count", "prev_count", "prev_refused"]:
        df[key] = df[key].astype(int)
    return df


def clean(values: dict) -> dict:
    """numpy numbers -> plain Python so the dict can be written as JSON."""
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items()}


def choose_presets(X: pd.DataFrame, y: pd.Series, defaults: dict) -> dict:
    model = joblib.load(MODEL_PATH)
    cand = candidate_inputs(X)
    cand = cand.sample(min(N_CANDIDATES, len(cand)), random_state=SEED)
    probs = pd.Series(model.predict_proba(build_frame(defaults, cand))[:, 1], index=cand.index)

    oof = pd.read_csv(TRAIN_OOF)["prob"].to_numpy()
    limit = best_threshold(cost_curve(y.to_numpy(), oof, COST_RATIO, 1.0))
    targets = {
        "low": (probs.quantile(LOW_QUANTILE), f"{LOW_QUANTILE:.0%} quantile of candidate risk"),
        "borderline": (limit, f"closest to the approval limit at {COST_RATIO:g}:1"),
        "high": (probs.quantile(HIGH_QUANTILE), f"{HIGH_QUANTILE:.0%} quantile of candidate risk"),
    }
    presets = {}
    for name, (target, how) in targets.items():
        idx = (probs - target).abs().idxmin()
        presets[name] = {
            "values": clean(cand.loc[idx].to_dict()),
            "probability": float(probs.loc[idx]),
            "picked_as": how,
        }
    return presets


def main() -> None:
    X, y = prepare_xy()
    defaults = typical_applicant(X)
    (REPORTS / "demo_defaults.json").write_text(json.dumps(defaults, indent=1), encoding="utf-8")
    print(f"saved defaults for {len(X.columns)} features")
    if MODEL_PATH.exists() and TRAIN_OOF.exists():
        presets = choose_presets(X, y, defaults)
        PRESETS_PATH.write_text(json.dumps(presets, indent=1), encoding="utf-8")
        for name, p in presets.items():
            print(f"preset {name}: risk {p['probability']:.1%} ({p['picked_as']})")
    else:
        print("final model or out-of-fold file missing: run src.decision first to make examples")


if __name__ == "__main__":
    main()
