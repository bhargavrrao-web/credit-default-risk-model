"""Tests for the pure HTML/SVG builders in demo/ui.py and the input builder in demo/inputs.py."""

import math
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from demo import ui
from demo.inputs import RANGES, build_frame, build_row


# ---------------------------------------------------------------- labels and values
def test_known_labels_are_plain_english() -> None:
    assert ui.driver_label("EXT_SOURCE_2") == "External credit score 2"
    assert ui.driver_label("AMT_GOODS_PRICE") == "Price of goods financed"
    assert ui.driver_label("DAYS_BIRTH") == "Age"
    assert ui.driver_label("CODE_GENDER") == "Gender"
    assert ui.driver_label("BUREAU_DEBT_SUM") == "Debt reported to credit bureaus"
    assert ui.driver_label("OWN_CAR_AGE") == "Age of car"


def test_every_label_hides_the_raw_column_name() -> None:
    labels = [label for label, _ in ui.FEATURES.values()]
    labels.append(ui.driver_label("SOME_UNMAPPED_COLUMN_NAME"))  # fallback path
    for label in labels:
        assert "_" not in label
        assert label != label.upper()  # no ALL-CAPS column names leaking through
    assert ui.driver_label("SOME_UNMAPPED_COLUMN_NAME") == "Some unmapped column name"


def test_only_person_describing_inputs_are_tagged_sensitive() -> None:
    assert ui.is_sensitive("CODE_GENDER") and ui.is_sensitive("DAYS_BIRTH")
    assert not ui.is_sensitive("EXT_SOURCE_2")


def test_values_are_shown_the_way_a_person_says_them() -> None:
    assert ui.format_value("DAYS_BIRTH", -14600) == "40 years"  # negative days -> age
    assert ui.format_value("DAYS_EMPLOYED", -1825) == "5.0 years"
    assert ui.format_value("AMT_GOODS_PRICE", 450000.0) == "450,000"
    assert ui.format_value("EXT_SOURCE_2", 0.5712) == "0.57"
    assert ui.format_value("PREV_REFUSED_RATE", 0.333) == "33%"
    assert ui.format_value("CODE_GENDER", "F") == "F"
    assert ui.format_value("OWN_CAR_AGE", float("nan")) == "not provided"


def test_money_parsing_and_formatting() -> None:
    assert ui.format_money(147600) == "147,600"
    assert ui.parse_money("147,600", 20_000, 5_000_000) == 147600.0
    assert ui.parse_money(" 2 500 000 ", 20_000, 5_000_000) == 2_500_000.0
    assert ui.parse_money("abc", 20_000, 5_000_000) is None
    assert ui.parse_money("10", 20_000, 5_000_000) is None  # below the allowed range
    assert ui.parse_money("nan", 0, 10) is None


# ---------------------------------------------------------------- decision wording
def test_decision_bands() -> None:
    assert ui.decision(0.039, 0.17) == ("Approve", "Approve")
    assert ui.decision(0.205, 0.17) == ("Decline", "Decline")
    assert ui.decision(0.16, 0.17) == ("Borderline", "Approve")  # within 2 points, still approves
    assert ui.decision(0.18, 0.17) == ("Borderline", "Decline")
    assert ui.decision(0.19, 0.17)[0] == "Borderline"  # exactly 2 points counts as borderline
    assert ui.decision(0.1901, 0.17)[0] == "Decline"


def test_sentences() -> None:
    assert (
        ui.verdict_sentence(0.039, 0.17)
        == "Predicted default risk is 3.9%, below the 17.0% approval limit."
    )
    assert "just below the 17.0% approval limit, so the rule approves" in ui.verdict_sentence(
        0.16, 0.17
    )
    assert "just above" in ui.verdict_sentence(0.18, 0.17)
    # both round to 17.0%: must not say "just above 17.0%" for 17.0%
    assert "right at the 17.0% approval limit" in ui.verdict_sentence(0.1703, 0.17)


# ---------------------------------------------------------------- ruler
def test_ruler_scale_and_position() -> None:
    assert ui.ruler_max(0.10) == 0.40
    assert ui.ruler_max(0.50) == pytest.approx(0.60)  # 1.2x the predicted risk
    assert ui.ruler_position(0.17, 0.40) == pytest.approx(42.5)
    assert ui.ruler_position(0.9, 0.40) == 100.0  # clamped
    assert ui.ruler_position(-0.1, 0.40) == 0.0


def test_ruler_html_positions_and_animation_vars() -> None:
    html_text = ui.ruler_html(prob=0.10, threshold=0.17, average_rate=0.08, previous_prob=0.20)
    assert "--from:50.00%" in html_text and "--to:25.00%" in html_text  # slides 20% -> 10%
    assert "left:42.50%" in html_text  # limit tick
    assert "left:20.00%" in html_text  # average tick
    assert "Approval limit 17.0%" in html_text and "Average applicant 8.0%" in html_text
    assert "This applicant 10.0%" in html_text
    first = ui.ruler_html(0.10, 0.17, 0.08, None)  # no previous value: no movement
    assert "--from:25.00%" in first and "--to:25.00%" in first


def test_ruler_marker_label_stays_inside_at_the_right_edge() -> None:
    assert "edge-right" in ui.ruler_html(0.55, 0.17, 0.08, None)


# ---------------------------------------------------------------- waterfall
@pytest.fixture()
def contrib_and_row():
    names = [
        "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_GOODS_PRICE", "CODE_GENDER",
        "DAYS_BIRTH", "BUREAU_DEBT_SUM", "OWN_CAR_AGE", "AMT_ANNUITY", "SOME_OTHER_COL",
    ]  # fmt: skip
    contrib = pd.Series([-0.5, 0.4, 0.3, -0.2, 0.15, 0.1, -0.08, 0.05, 0.01], index=names)
    raw = pd.Series([0.57, 0.3, 450000.0, "F", -14600.0, 0.0, np.nan, 24000.0, 1.0], index=names)
    return contrib, raw


def test_waterfall_adds_up_exactly(contrib_and_row) -> None:
    contrib, raw = contrib_and_row
    base = -2.8
    wf = ui.waterfall_steps(contrib, base, raw)
    assert wf["start"] == pytest.approx(ui.sigmoid(base))
    assert wf["end"] == pytest.approx(ui.sigmoid(base + contrib.sum()))
    total_pts = sum(s["effect_pts"] for s in wf["steps"])
    assert total_pts == pytest.approx((wf["end"] - wf["start"]) * 100)
    for a, b in zip(wf["steps"], wf["steps"][1:], strict=False):
        assert a["end"] == pytest.approx(b["start"])  # each bar starts where the last ended


def test_waterfall_shows_top_six_plus_other(contrib_and_row) -> None:
    contrib, raw = contrib_and_row
    wf = ui.waterfall_steps(contrib, -2.8, raw)
    assert len(wf["steps"]) == 7
    assert [s["feature"] for s in wf["steps"][:6]] == [
        "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_GOODS_PRICE", "CODE_GENDER", "DAYS_BIRTH",
        "BUREAU_DEBT_SUM",
    ]  # fmt: skip
    other = wf["steps"][-1]
    assert other["label"] == "All other factors" and other["value_text"] == "3 smaller factors"
    # the grouped bar carries the summed log-odds of the 3 smallest (-0.08 + 0.05 + 0.01)
    start_logodds = -2.8 + contrib.iloc[:6].sum()
    expected = ui.sigmoid(start_logodds + (-0.08 + 0.05 + 0.01)) - ui.sigmoid(start_logodds)
    assert other["effect_pts"] == pytest.approx(expected * 100)


def test_waterfall_flags_sensitive_drivers_and_formats_values(contrib_and_row) -> None:
    contrib, raw = contrib_and_row
    steps = {s["feature"]: s for s in ui.waterfall_steps(contrib, -2.8, raw)["steps"]}
    assert steps["CODE_GENDER"]["sensitive"] and steps["DAYS_BIRTH"]["sensitive"]
    assert not steps["EXT_SOURCE_2"]["sensitive"]
    assert steps["DAYS_BIRTH"]["value_text"] == "40 years"
    assert steps["AMT_GOODS_PRICE"]["value_text"] == "450,000"


def test_signed_effects_never_rely_on_colour_alone() -> None:
    assert ui.signed_pts(2.14) == "+2.1 pts"
    assert ui.signed_pts(-2.14) == "\u22122.1 pts"
    assert ui.effect_phrase(-2.14) == "\u22122.1 pts, lowers risk"
    assert ui.effect_phrase(0.8) == "+0.8 pts, raises risk"


def test_waterfall_svg_is_valid_readable_and_untruncated(contrib_and_row) -> None:
    contrib, raw = contrib_and_row
    svg = ui.waterfall_svg(ui.waterfall_steps(contrib, -2.8, raw))
    root = ET.fromstring(svg)  # well-formed XML
    assert root.tag.endswith("svg") and root.attrib["role"] == "img"
    text = "".join(root.itertext())
    for label in ["External credit score 2", "Price of goods financed", "Age", "Gender"]:
        assert label in text
    assert "EXT_SOURCE" not in text and "DAYS_BIRTH" not in text  # no raw column names
    assert "sensitive input" in text
    assert "\u2026" not in text and "..." not in text  # never truncated
    assert "lowers risk" in text and "raises risk" in text
    assert re.search(r"[+\u2212]\d\.\d pts", text)  # a printed sign on every bar


# ---------------------------------------------------------------- colours
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_palette_meets_wcag_aa(theme: str) -> None:
    c = ui.PALETTE[theme]
    for surface in ("panel", "ink"):
        for fg in ("text", "muted", "approve", "decline", "borderline"):
            assert ui.contrast_ratio(c[fg], c[surface]) >= 4.5, (theme, fg, surface)


def test_css_is_generated_from_the_palette_and_respects_motion_preferences() -> None:
    css = ui.build_css()
    for theme in ui.PALETTE.values():
        for value in theme.values():
            assert value in css
    assert "prefers-color-scheme: light" in css
    assert "@keyframes slide" in css and "prefers-reduced-motion: reduce" in css
    assert ":focus-visible" in css  # visible focus rings


# ---------------------------------------------------------------- input rows
@pytest.fixture()
def defaults() -> dict:
    cols = [
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED",
        "DAYS_EMPLOYED_ANOM", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "CODE_GENDER", "NAME_EDUCATION_TYPE", "BUREAU_DEBT_SUM", "BUREAU_COUNT", "PREV_COUNT",
        "PREV_REFUSED_COUNT", "PREV_REFUSED_RATE", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO",
        "CREDIT_GOODS_RATIO", "EMPLOYED_AGE_RATIO", "UNTOUCHED",
    ]  # fmt: skip
    return {"columns": cols, "defaults": {c: 1.0 for c in cols} | {"UNTOUCHED": 7.0}}


def _inputs(**overrides) -> dict:
    base = {
        "ext1": 0.5, "ext2": 0.6, "ext3": 0.7, "years_employed": 5.0, "age": 40,
        "income": 100_000.0, "credit": 500_000.0, "annuity": 25_000.0, "goods": 250_000.0,
        "debt": 0.0, "bureau_count": 3, "prev_count": 2, "prev_refused": 1,
        "education": "Higher education", "gender": "F",
    }  # fmt: skip
    return base | overrides


def test_row_uses_inputs_recomputes_ratios_and_keeps_typical_values(defaults) -> None:
    row = build_row(defaults, _inputs()).iloc[0]
    assert row["DAYS_BIRTH"] == -40 * 365 and row["DAYS_EMPLOYED"] == -5 * 365
    assert row["CREDIT_INCOME_RATIO"] == pytest.approx(5.0)
    assert row["CREDIT_GOODS_RATIO"] == pytest.approx(2.0)
    assert row["PREV_REFUSED_RATE"] == pytest.approx(0.5)
    assert row["UNTOUCHED"] == 7.0  # fields the page does not expose keep the typical value


def test_no_earlier_applications_gives_no_refusal_rate(defaults) -> None:
    row = build_row(defaults, _inputs(prev_count=0, prev_refused=0)).iloc[0]
    assert math.isnan(row["PREV_REFUSED_RATE"])


def test_each_row_is_independent_of_the_others(defaults) -> None:
    a, b = _inputs(), _inputs(ext2=0.1, age=25)
    together = build_frame(defaults, pd.DataFrame([a, b, a]))
    pd.testing.assert_frame_equal(together.iloc[[0]], build_row(defaults, a))
    pd.testing.assert_frame_equal(together.iloc[[1]].reset_index(drop=True), build_row(defaults, b))


def test_input_ranges_are_ordered() -> None:
    for low, high in RANGES.values():
        assert low < high


def test_long_values_get_their_own_line_and_are_never_cut() -> None:
    contrib = pd.Series({"NAME_EDUCATION_TYPE": 0.3, "EXT_SOURCE_2": -0.2})
    raw = pd.Series({"NAME_EDUCATION_TYPE": "Secondary / secondary special", "EXT_SOURCE_2": 0.5})
    svg = ui.waterfall_svg(ui.waterfall_steps(contrib, -2.8, raw))
    text = "".join(ET.fromstring(svg).itertext())
    assert "Secondary / secondary special" in text and "Education" in text
