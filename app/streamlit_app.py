"""Streamlit what-if page for the credit default model (a loan-decision desk).

Run:  streamlit run app/streamlit_app.py
Needs the files made by the pipeline (data/processed/final_model.joblib, train_oof_predictions.csv,
train.csv) and reports/demo_defaults.json (python -m src.app_defaults).
DEMO ONLY: not for real credit decisions (see reports/model_card.md).

This file only presents. The model, features and threshold logic are unchanged.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import ui
from demo.inputs import EDUCATION, GENDERS, MONEY_KEYS, RANGES, build_row, start_values
from src.data import PROCESSED_DIR, ROOT, TARGET
from src.decision import best_threshold, cost_curve
from src.explain import shap_matrix, transformed_frame
from src.train import REPORTS

MODEL_PATH = PROCESSED_DIR / "final_model.joblib"
OOF_PATH = PROCESSED_DIR / "train_oof_predictions.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
DEFAULTS_PATH = REPORTS / "demo_defaults.json"
PRESETS_PATH = PROCESSED_DIR / "demo_presets.json"
MODEL_CARD = REPORTS / "model_card.md"
DEFAULT_COST_RATIO = 5.0


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_defaults() -> dict:
    return json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_presets() -> dict | None:
    """Example applicants picked from real training rows by `python -m src.app_defaults`."""
    if not PRESETS_PATH.exists():
        return None
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_target() -> pd.Series:
    return pd.read_csv(TRAIN_PATH, usecols=[TARGET])[TARGET]


@st.cache_data
def threshold_for(cost_ratio: float) -> float:
    """Cost-minimising approval threshold from TRAINING out-of-fold predictions."""
    y = load_target().to_numpy()
    oof = pd.read_csv(OOF_PATH)["prob"].to_numpy()
    return best_threshold(cost_curve(y, oof, cost_ratio, 1.0))


@st.cache_resource
def stylesheet(modified: float) -> str:
    """The CSS text, read once. `modified` is the file's timestamp so edits are picked up."""
    return ui.build_css()


@st.cache_data
def repo_url() -> str | None:
    """GitHub link for the footer, from CREDIT_RISK_REPO_URL or the git remote. None if neither."""
    url = os.environ.get("CREDIT_RISK_REPO_URL")
    if not url:
        try:
            url = subprocess.run(
                ["git", "config", "--get", "remote.origin.url"],
                cwd=ROOT, capture_output=True, text=True, timeout=5,
            ).stdout.strip()  # fmt: skip
        except (OSError, subprocess.SubprocessError):
            url = ""
    if not url:
        return None
    url = url.removesuffix(".git")
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.split(":", 1)[1]
    return url if url.startswith("https://") else None


# ------------------------------------------------------------------ input state
def set_inputs(values: dict) -> None:
    """Write input values into session state (also the text boxes that show money)."""
    for key, value in values.items():
        st.session_state[key] = value
        if key in MONEY_KEYS:
            st.session_state[f"{key}_txt"] = ui.format_money(value)
    st.session_state["errors"] = {}


def commit_money(key: str) -> None:
    """Called when a money box changes: accept '147,600' or '147600', reject nonsense."""
    low, high = RANGES[key]
    parsed = ui.parse_money(st.session_state[f"{key}_txt"], low, high)
    if parsed is None:
        st.session_state["errors"][key] = (
            f"Enter a number between {ui.format_money(low)} and {ui.format_money(high)}."
        )
        return
    st.session_state["errors"].pop(key, None)
    st.session_state[key] = parsed
    st.session_state[f"{key}_txt"] = ui.format_money(parsed)


def money_input(key: str, label: str, help_text: str) -> None:
    st.text_input(label, key=f"{key}_txt", help=help_text, on_change=commit_money, args=(key,))
    if key in st.session_state["errors"]:
        st.markdown(f'<p class="field-error">{st.session_state["errors"][key]}</p>',
                    unsafe_allow_html=True)  # fmt: skip


# ------------------------------------------------------------------ page
st.set_page_config(
    page_title="Credit default risk: what-if demo",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{stylesheet(ui.CSS_PATH.stat().st_mtime)}</style>", unsafe_allow_html=True)

missing = [p.name for p in (MODEL_PATH, OOF_PATH, TRAIN_PATH, DEFAULTS_PATH) if not p.exists()]
if missing:
    st.error(
        f"Missing files: {', '.join(missing)}. Run the pipeline first "
        "(python -m src.data, src.train, src.decision), then python -m src.app_defaults."
    )
    st.stop()

model, defaults = load_model(), load_defaults()
START = start_values(defaults)
if "errors" not in st.session_state:
    set_inputs(START)

st.markdown('<h1 class="page-title">Credit default risk: what-if demo</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="demo-banner">Demo only. Trained on one public dataset and not validated for '
    "real lending. Do not use it for decisions about real people.</p>",
    unsafe_allow_html=True,
)

form, decision_col = st.columns([2, 3], gap="large")

# ---- left: the applicant form
with form:
    presets = load_presets()
    st.markdown('<h2 class="section-title">Load example</h2>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (key, label) in zip(
        cols,
        [("low", "Low-risk example"), ("borderline", "Borderline example"),
         ("high", "High-risk example")],
        strict=True,
    ):  # fmt: skip
        col.button(
            label, key=f"btn_{key}", disabled=presets is None, use_container_width=True,
            on_click=lambda k=key: set_inputs(presets[k]["values"]),
        )  # fmt: skip
    st.button("Reset", key="btn_reset", on_click=set_inputs, args=(START,))
    if presets is None:
        st.markdown(
            '<p class="left-note">Examples need the local training data. Run '
            "<code>python -m src.app_defaults</code> to create them.</p>",
            unsafe_allow_html=True,
        )

    with st.expander("Credit scores", expanded=True):
        for n in (1, 2, 3):
            st.slider(
                f"External credit score {n} (0 to 1)", 0.0, 1.0, key=f"ext{n}", step=0.01,
                help="Third-party credit score. Higher is stronger and lowers predicted risk.",
            )  # fmt: skip
    with st.expander("Work and income", expanded=True):
        st.slider(
            "Years employed", *RANGES["years_employed"], key="years_employed", step=0.5,
            format="%.1f years", help="Time in the current job, in years.",
        )  # fmt: skip
        money_input("income", "Annual income (dataset currency units)",
                    "Yearly income. Thousands separators are fine.")  # fmt: skip
        st.selectbox("Education", EDUCATION, key="education", help="Highest education reached.")
    with st.expander("Loan"):
        money_input("credit", "Loan amount (dataset currency units)", "Total amount borrowed.")
        money_input("annuity", "Yearly repayment (dataset currency units)",
                    "What the applicant pays back each year.")  # fmt: skip
        money_input("goods", "Price of goods financed (dataset currency units)",
                    "Price of the item the loan pays for.")  # fmt: skip
    with st.expander("Credit history"):
        money_input("debt", "Debt at other lenders (dataset currency units)",
                    "Outstanding debt reported to credit bureaus.")  # fmt: skip
        st.number_input("Credits at other lenders (count)", 0, 50, key="bureau_count",
                        help="Number of credits reported by other lenders.")  # fmt: skip
        st.number_input("Earlier applications here (count)", 0, 50, key="prev_count",
                        help="Previous applications to this lender.")  # fmt: skip
        st.session_state["prev_refused"] = min(
            st.session_state["prev_refused"], st.session_state["prev_count"]
        )  # cannot refuse more applications than were made
        st.number_input("Of which refused (count)", 0, int(st.session_state["prev_count"]),
                        key="prev_refused", help="How many of those were refused.")  # fmt: skip
    with st.expander("Sensitive inputs"):
        st.markdown(
            '<span class="sens-anchor"></span><p class="sens-note">Sensitive attributes are model '
            "inputs. Shown only to expose model behaviour.</p>",
            unsafe_allow_html=True,
        )
        st.selectbox("Gender", GENDERS, key="gender", help="Recorded gender of the applicant.")
        st.slider("Age", *RANGES["age"], key="age", format="%d years",
                  help="Applicant age in years.")  # fmt: skip
    st.markdown(
        '<p class="left-note">Other model inputs use typical values from the training data.</p>',
        unsafe_allow_html=True,
    )

# ---- right: the decision
values = {k: st.session_state[k] for k in [*RANGES, "prev_refused", "education", "gender"]}
row = build_row(defaults, values)
prob = float(model.predict_proba(row)[0, 1])
average_rate = float(load_target().mean())  # computed from the training data, not typed in

with decision_col:
    st.markdown('<span class="decision-anchor"></span>', unsafe_allow_html=True)
    with st.container(key="decision_top"):  # sticky block: verdict, ruler, cost slider
        hero = st.container()  # filled below, once the cost slider has been read
        ratio = st.slider(
            "Cost of a missed default compared with a lost good customer", 1.0, 20.0,
            DEFAULT_COST_RATIO, 0.5, key="ratio", format="%gx",
            help="How many times worse it is to approve someone who defaults than to decline "
                 "someone who would have repaid.",
        )  # fmt: skip
        st.markdown(
            '<p class="hint">This ratio is an assumption, not a measured cost. The approval '
            "limit moves with it.</p>",
            unsafe_allow_html=True,
        )
        threshold = threshold_for(ratio)
        previous = st.session_state.get("prev_prob", prob)
        with hero:
            st.markdown(
                ui.hero_html(prob, threshold, average_rate, previous), unsafe_allow_html=True
            )
        st.session_state["prev_prob"] = prob

    row_t = transformed_frame(model, row)
    shap_values, base = shap_matrix(model.named_steps["model"], row_t)
    contrib = pd.Series(shap_values[0], index=row_t.columns)
    waterfall = ui.waterfall_steps(contrib, base, row.iloc[0])
    st.markdown('<h2 class="section-title">What moved this score</h2>', unsafe_allow_html=True)
    st.markdown(ui.waterfall_svg(waterfall), unsafe_allow_html=True)
    st.markdown(
        '<p class="chart-note">Approximate. Effects depend on the order shown. The start is the '
        "model's baseline for a typical applicant, which differs from the average default "
        "rate above.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="hint">Rule: approve when predicted risk is below the approval limit.</p>',
        unsafe_allow_html=True,
    )

# ---- footer
links = []
if repo_url():
    links.append(f'<a href="{repo_url()}">Project on GitHub</a>')
st.markdown(
    f'<p class="site-footer">{" and ".join(links) if links else ""}</p>', unsafe_allow_html=True
)
with st.expander("Model card"):
    st.markdown(MODEL_CARD.read_text(encoding="utf-8"))
