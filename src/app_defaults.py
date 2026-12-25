"""Build reports/demo_defaults.json: a typical applicant for the Streamlit what-if page.

The demo only lets people change ~15 fields, but the model needs all 137 features. The rest are
filled with the training median (numeric) or most common value (text). The file holds summary
statistics only, no applicant-level data, so it is safe to commit.

Run:  python -m src.app_defaults
"""

import json

import pandas as pd

from src.train import REPORTS, prepare_xy


def main() -> None:
    X, _ = prepare_xy()
    defaults: dict[str, float | str | None] = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            med = X[col].median()
            defaults[col] = None if pd.isna(med) else float(med)
        else:
            mode = X[col].mode(dropna=True)
            defaults[col] = None if mode.empty else str(mode.iloc[0])
    out = {"columns": list(X.columns), "defaults": defaults}
    (REPORTS / "demo_defaults.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved defaults for {len(X.columns)} features")


if __name__ == "__main__":
    main()
