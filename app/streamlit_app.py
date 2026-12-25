"""Streamlit what-if page for the credit default model.

Run:  streamlit run app/streamlit_app.py
Needs the files made by the pipeline (data/processed/final_model.joblib, train_oof_predictions.csv)
and reports/demo_defaults.json (python -m src.app_defaults).
DEMO ONLY: not for real credit decisions (see reports/model_card.md).
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import PROCESSED_DIR, TARGET
from src.decision import best_threshold, cost_curve
from src.explain import shap_matrix, top_contributions, transformed_frame
from src.features import add_ratios
from src.train import REPORTS

MODEL_PATH = PROCESSED_DIR / "final_model.joblib"
OOF_PATH = PROCESSED_DIR / "train_oof_predictions.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
DEFAULTS_PATH = REPORTS / "demo_defaults.json"
EDUCATION = [
    "Secondary / secondary special",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Academic degree",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_defaults() -> dict:
    return json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def threshold_for(cost_ratio: float) -> float:
    """Cost-minimising approval threshold from TRAINING out-of-fold predictions."""
    y = pd.read_csv(TRAIN_PATH, usecols=[TARGET])[TARGET].to_numpy()
    oof = pd.read_csv(OOF_PATH)["prob"].to_numpy()
    return best_threshold(cost_curve(y, oof, cost_ratio, 1.0))


def build_row(defaults: dict, v: dict) -> pd.DataFrame:
    """One applicant: typical values everywhere, overridden by what the user entered."""
    row = dict(defaults["defaults"])
    row.update(
        {
            "EXT_SOURCE_1": v["ext1"],
            "EXT_SOURCE_2": v["ext2"],
            "EXT_SOURCE_3": v["ext3"],
            "DAYS_BIRTH": -v["age"] * 365,  # DAYS_ columns are negative (days before application)
            "DAYS_EMPLOYED": -v["years_employed"] * 365,
            "DAYS_EMPLOYED_ANOM": 0,
            "AMT_INCOME_TOTAL": v["income"],
            "AMT_CREDIT": v["credit"],
            "AMT_ANNUITY": v["annuity"],
            "AMT_GOODS_PRICE": v["goods"],
            "CODE_GENDER": v["gender"],
            "NAME_EDUCATION_TYPE": v["education"],
            "BUREAU_DEBT_SUM": v["debt"],
            "BUREAU_COUNT": v["bureau_count"],
            "PREV_COUNT": v["prev_count"],
            "PREV_REFUSED_COUNT": v["prev_refused"],
            "PREV_REFUSED_RATE": v["prev_refused"] / v["prev_count"] if v["prev_count"] else np.nan,
        }
    )
    df = pd.DataFrame([row])[defaults["columns"]]
    return add_ratios(df)[defaults["columns"]]  # recompute the 4 ratios from the new inputs


st.set_page_config(page_title="Credit risk what-if", page_icon="📊")
st.title("Credit default risk: what-if demo")
st.warning(
    "Demo only. Trained on one public dataset, not validated for real lending. "
    "Do not use for real decisions about people (see the model card)."
)

missing = [p.name for p in (MODEL_PATH, OOF_PATH, TRAIN_PATH, DEFAULTS_PATH) if not p.exists()]
if missing:
    st.error(
        f"Missing files: {', '.join(missing)}. Run the pipeline first "
        "(python -m src.data, src.train, src.decision) and python -m src.app_defaults."
    )
    st.stop()

model, defaults = load_model(), load_defaults()
d = defaults["defaults"]

with st.sidebar:
    st.header("Applicant")
    ext1 = st.slider("External score 1", 0.0, 1.0, float(d["EXT_SOURCE_1"] or 0.5), 0.01)
    ext2 = st.slider("External score 2", 0.0, 1.0, float(d["EXT_SOURCE_2"] or 0.5), 0.01)
    ext3 = st.slider("External score 3", 0.0, 1.0, float(d["EXT_SOURCE_3"] or 0.5), 0.01)
    years_employed = st.slider("Years employed", 0.0, 40.0, 6.0, 0.5)
    income = st.number_input(
        "Annual income", 20_000.0, 5_000_000.0, float(d["AMT_INCOME_TOTAL"]), 5_000.0
    )
    credit = st.number_input("Loan amount", 10_000.0, 4_000_000.0, float(d["AMT_CREDIT"]), 10_000.0)
    annuity = st.number_input(
        "Yearly repayment (annuity)", 1_000.0, 250_000.0, float(d["AMT_ANNUITY"]), 500.0
    )
    goods = st.number_input(
        "Price of goods financed", 10_000.0, 4_000_000.0, float(d["AMT_GOODS_PRICE"]), 10_000.0
    )
    debt = st.number_input("Debt at other lenders", 0.0, 5_000_000.0, 0.0, 10_000.0)
    bureau_count = st.number_input("Credits at other lenders", 0, 50, 3)
    prev_count = st.number_input("Earlier applications here", 0, 50, 2)
    prev_refused = st.number_input("...of which refused", 0, int(prev_count), 0)
    education = st.selectbox("Education", EDUCATION)
    st.caption("Sensitive attributes below are model inputs. Shown only to expose model behaviour.")
    gender = st.selectbox("Gender", ["F", "M"])
    age = st.slider("Age", 20, 69, 40)
    st.header("Cost assumption")
    ratio = st.slider("A missed default costs X times a lost good customer", 1.0, 20.0, 5.0, 0.5)

values = {
    "ext1": ext1, "ext2": ext2, "ext3": ext3, "age": age, "years_employed": years_employed,
    "income": income, "credit": credit, "annuity": annuity, "goods": goods, "gender": gender,
    "education": education, "debt": debt, "bureau_count": bureau_count, "prev_count": prev_count,
    "prev_refused": prev_refused,
}  # fmt: skip
row = build_row(defaults, values)
prob = float(model.predict_proba(row)[0, 1])
threshold = threshold_for(ratio)

c1, c2, c3 = st.columns(3)
c1.metric("Predicted default probability", f"{prob:.1%}")
c2.metric("Approval threshold", f"{threshold:.1%}")
if prob < threshold:
    c3.success("APPROVE")
else:
    c3.error("REJECT")
st.caption(
    f"Rule: approve if predicted risk is below the threshold. With a {ratio:g}:1 cost ratio the "
    "threshold minimises expected cost on the training data. The ratio is an assumption."
)

st.subheader("What pushed this score?")
row_t = transformed_frame(model, row)
shap_values, _ = shap_matrix(model.named_steps["model"], row_t)
top = top_contributions(pd.Series(shap_values[0], index=row_t.columns), row.iloc[0], k=8)
st.bar_chart(top.set_index("label")["shap"], horizontal=True)
st.caption(
    "Positive = raises default risk, negative = lowers it (SHAP, log-odds). "
    "Fields not shown here are set to the typical training value."
)
