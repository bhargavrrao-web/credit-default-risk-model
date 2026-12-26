"""Small pure functions that turn numbers into the HTML and SVG shown on the page.

Nothing here touches the model or Streamlit: functions take numbers in and return text out,
so they are easy to unit test. The one place colours are defined is PALETTE (dark and light),
and the CSS custom properties are generated from it.
"""

import html
import math
import re
from pathlib import Path

import pandas as pd

CSS_PATH = Path(__file__).with_name("style.css")

# ---------------------------------------------------------------- colours
# Colour carries meaning only: approve/decline/borderline are results, everything else is neutral.
PALETTE = {
    "dark": {
        "ink": "#0F1720",
        "panel": "#17212C",
        "rule": "#2A3646",
        "text": "#E8EDF3",
        "muted": "#93A1B3",
        "approve": "#2FBF9B",
        "decline": "#E5604D",
        "borderline": "#E0A93B",
    },
    "light": {
        "ink": "#F4F6F8",
        "panel": "#FFFFFF",
        "rule": "#D5DCE4",
        "text": "#14202B",
        "muted": "#52606F",
        "approve": "#0B7F63",
        "decline": "#BF3B2A",
        "borderline": "#8A5F00",
    },
}


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    channels = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio between two hex colours (4.5 needed for small text, 3 for large)."""
    hi, lo = sorted([_luminance(a), _luminance(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def css_tokens() -> str:
    """CSS custom properties: dark by default, light when the system prefers light."""

    def block(theme: dict[str, str]) -> str:
        return "".join(f"--{name}:{value};" for name, value in theme.items())

    return (
        f":root{{{block(PALETTE['dark'])}}}"
        f"@media (prefers-color-scheme: light){{:root{{{block(PALETTE['light'])}}}}}"
    )


def build_css() -> str:
    """Tokens from PALETTE followed by the hand-written stylesheet."""
    return css_tokens() + CSS_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------- plain-English labels
# feature name -> (label, how to show its value)
FEATURES: dict[str, tuple[str, str]] = {
    "EXT_SOURCE_1": ("External credit score 1", "score"),
    "EXT_SOURCE_2": ("External credit score 2", "score"),
    "EXT_SOURCE_3": ("External credit score 3", "score"),
    "AMT_GOODS_PRICE": ("Price of goods financed", "money"),
    "AMT_CREDIT": ("Loan amount", "money"),
    "AMT_ANNUITY": ("Yearly repayment", "money"),
    "AMT_INCOME_TOTAL": ("Annual income", "money"),
    "DAYS_BIRTH": ("Age", "age"),
    "DAYS_EMPLOYED": ("Years employed", "years_ago"),
    "CODE_GENDER": ("Gender", "text"),
    "NAME_EDUCATION_TYPE": ("Education", "text"),
    "NAME_FAMILY_STATUS": ("Family status", "text"),
    "NAME_HOUSING_TYPE": ("Housing type", "text"),
    "NAME_INCOME_TYPE": ("Income type", "text"),
    "NAME_CONTRACT_TYPE": ("Loan type", "text"),
    "OCCUPATION_TYPE": ("Occupation", "text"),
    "ORGANIZATION_TYPE": ("Employer type", "text"),
    "OWN_CAR_AGE": ("Age of car", "years"),
    "CNT_CHILDREN": ("Number of children", "count"),
    "CNT_FAM_MEMBERS": ("Family members", "count"),
    "BUREAU_DEBT_SUM": ("Debt reported to credit bureaus", "money"),
    "BUREAU_CREDIT_MEAN": ("Average credit at other lenders", "money"),
    "BUREAU_COUNT": ("Credits at other lenders", "count"),
    "BUREAU_ACTIVE_COUNT": ("Active credits at other lenders", "count"),
    "BUREAU_OVERDUE_SUM": ("Overdue amount at other lenders", "money"),
    "BUREAU_MAX_DAYS_OVERDUE": ("Longest overdue at other lenders", "days"),
    "PREV_COUNT": ("Earlier applications here", "count"),
    "PREV_APPROVED_COUNT": ("Earlier applications approved", "count"),
    "PREV_REFUSED_COUNT": ("Earlier applications refused", "count"),
    "PREV_REFUSED_RATE": ("Share of earlier applications refused", "percent"),
    "PREV_AMT_APPLICATION_MEAN": ("Average earlier amount requested", "money"),
    "PREV_AMT_CREDIT_MEAN": ("Average earlier amount granted", "money"),
    "CREDIT_INCOME_RATIO": ("Loan compared with income", "ratio"),
    "ANNUITY_INCOME_RATIO": ("Repayment compared with income", "ratio"),
    "CREDIT_GOODS_RATIO": ("Loan compared with goods price", "ratio"),
    "EMPLOYED_AGE_RATIO": ("Share of life employed", "ratio"),
    "DAYS_EMPLOYED_ANOM": ("No employment date on file", "flag"),
    "DEF_30_CNT_SOCIAL_CIRCLE": ("Social circle defaults, 30 days", "count"),
    "DEF_60_CNT_SOCIAL_CIRCLE": ("Social circle defaults, 60 days", "count"),
    "REGION_RATING_CLIENT": ("Region rating", "count"),
    "REGION_RATING_CLIENT_W_CITY": ("Region and city rating", "count"),
    "DAYS_ID_PUBLISH": ("Years since ID was issued", "years_ago"),
    "DAYS_REGISTRATION": ("Years since registration", "years_ago"),
    "DAYS_LAST_PHONE_CHANGE": ("Years since last phone change", "years_ago"),
    "HOUR_APPR_PROCESS_START": ("Hour of application", "count"),
}

# Inputs a reader might expect to be fair game but that describe a person, not their credit.
SENSITIVE = {"CODE_GENDER", "DAYS_BIRTH", "EMPLOYED_AGE_RATIO"}


def humanize(feature: str) -> str:
    """Fallback for columns without a hand-written label: 'REGION_X_Y' -> 'Region x y'."""
    text = feature.replace("_", " ").strip().lower()
    return text[:1].upper() + text[1:]


def driver_label(feature: str) -> str:
    return FEATURES[feature][0] if feature in FEATURES else humanize(feature)


def is_sensitive(feature: str) -> bool:
    return feature in SENSITIVE


def format_money(value: float) -> str:
    return f"{value:,.0f}"


def parse_money(text: str, low: float, high: float) -> float | None:
    """'147,600' -> 147600.0. None when it is not a number or is outside [low, high]."""
    cleaned = re.sub(r"[,\s]", "", str(text))
    try:
        number = float(cleaned)
    except ValueError:
        return None
    if math.isnan(number) or not low <= number <= high:
        return None
    return number


def format_value(feature: str, value) -> str:
    """Show a feature value the way a person would say it."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not provided"
    kind = FEATURES.get(feature, ("", ""))[1]
    if kind == "text":
        return str(value)
    number = float(value)
    if kind == "score":
        return f"{number:.2f}"
    if kind == "money":
        return format_money(number)
    if kind == "age":
        return f"{-number / 365:.0f} years"  # DAYS_ columns are negative: days before application
    if kind == "years_ago":
        return f"{-number / 365:.1f} years"
    if kind == "years":
        return f"{number:.0f} years"
    if kind == "count":
        return f"{number:.0f}"
    if kind == "days":
        return f"{number:.0f} days"
    if kind == "percent":
        return f"{number * 100:.0f}%"
    if kind == "ratio":
        return f"{number:.2f}"
    if kind == "flag":
        return "yes" if number else "no"
    return f"{number:.3g}"


# ---------------------------------------------------------------- decision wording
BORDERLINE_BAND = 0.02  # within 2 percentage points of the limit


def pct(p: float, digits: int = 1) -> str:
    return f"{p * 100:.{digits}f}%"


def decision(prob: float, threshold: float) -> tuple[str, str]:
    """(label shown, what the rule does). The label is 'Borderline' near the limit, but the
    rule itself is always: approve when risk is below the limit."""
    rule = "Approve" if prob < threshold else "Decline"
    label = "Borderline" if abs(prob - threshold) <= BORDERLINE_BAND else rule
    return label, rule


def verdict_sentence(prob: float, threshold: float) -> str:
    label, rule = decision(prob, threshold)
    side = "below" if prob < threshold else "above"
    if label == "Borderline":
        verb = "approves" if rule == "Approve" else "declines"
        # When both round to the same figure, "just above 17.0%" would read as nonsense
        closeness = "right at" if pct(prob) == pct(threshold) else f"just {side}"
        return (
            f"Predicted default risk is {pct(prob)}, {closeness} the {pct(threshold)} "
            f"approval limit, so the rule {verb}."
        )
    return f"Predicted default risk is {pct(prob)}, {side} the {pct(threshold)} approval limit."


# ---------------------------------------------------------------- risk ruler
def ruler_max(prob: float) -> float:
    """Right end of the ruler: 40%, or 1.2x the predicted risk when that is larger."""
    return max(0.40, 1.2 * prob)


def ruler_position(value: float, scale_max: float) -> float:
    """Percent along the ruler, clamped to 0..100."""
    return min(100.0, max(0.0, value / scale_max * 100))


def _edge_class(pos: float) -> str:
    """Keep labels inside the ruler: right-align near the right end, left-align near the left."""
    if pos > 78:
        return " edge-right"
    if pos < 14:
        return " edge-left"
    return ""


def ruler_html(
    prob: float, threshold: float, average_rate: float, previous_prob: float | None = None
) -> str:
    """The risk ruler. The marker slides from previous_prob to prob (CSS keyframe)."""
    scale = ruler_max(prob)
    to_pos = ruler_position(prob, scale)
    from_pos = ruler_position(previous_prob if previous_prob is not None else prob, scale)
    limit_pos = ruler_position(threshold, scale)
    avg_pos = ruler_position(average_rate, scale)
    label, _ = decision(prob, threshold)
    summary = (
        f"Risk ruler from 0% to {pct(scale, 0)}. Approval limit {pct(threshold)}, "
        f"average applicant {pct(average_rate)}, this applicant {pct(prob)}."
    )
    return (
        f'<div class="ruler" role="img" aria-label="{html.escape(summary)}" '
        f'style="--from:{from_pos:.2f}%;--to:{to_pos:.2f}%">'
        f'<div class="ruler-track">'
        f'<div class="zone zone-approve" style="width:{limit_pos:.2f}%"></div>'
        f'<div class="zone zone-decline" style="left:{limit_pos:.2f}%;'
        f'width:{100 - limit_pos:.2f}%"></div>'
        f'<div class="tick" style="left:{limit_pos:.2f}%"></div>'
        f'<div class="tick tick-avg" style="left:{avg_pos:.2f}%"></div>'
        f'<div class="marker {label.lower()}{_edge_class(to_pos)}">'
        f'<span class="marker-label">This applicant {pct(prob)}</span>'
        f'<span class="marker-stem"></span></div>'
        f"</div>"
        f'<div class="ruler-labels">'
        f'<span class="tick-label{_edge_class(limit_pos)}" style="left:{limit_pos:.2f}%">'
        f"Approval limit {pct(threshold)}</span>"
        f'<span class="tick-label tick-label-avg{_edge_class(avg_pos)}" '
        f'style="left:{avg_pos:.2f}%">Average applicant {pct(average_rate)}</span>'
        f"</div>"
        f'<div class="ruler-axis"><span>0%</span><span>{pct(scale, 0)}</span></div>'
        f"</div>"
    )


def hero_html(
    prob: float, threshold: float, average_rate: float, previous_prob: float | None
) -> str:
    """Verdict word, one sentence and the ruler."""
    label, _ = decision(prob, threshold)
    return (
        f'<section class="hero" aria-live="polite">'
        f'<p class="verdict {label.lower()}">{label}</p>'
        f'<p class="sentence">{html.escape(verdict_sentence(prob, threshold))}</p>'
        f"{ruler_html(prob, threshold, average_rate, previous_prob)}"
        f"</section>"
    )


# ---------------------------------------------------------------- waterfall
def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def waterfall_steps(
    contrib: pd.Series, base_logodds: float, raw_row: pd.Series, top_n: int = 6
) -> dict:
    """Turn SHAP values (log-odds) into percentage-point steps.

    The model's score is  base + sum(contributions)  in log-odds, and probability is the
    sigmoid of that. We add the drivers one at a time, largest first, and each bar is the
    change in PROBABILITY at that step. The bars therefore add up exactly to the end risk,
    but each bar depends on the order shown (the effects are not additive in probability).
    """
    ordered = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
    shown = ordered.iloc[:top_n]
    rest = ordered.iloc[top_n:]
    steps = []
    score = base_logodds
    previous = sigmoid(score)
    start = previous
    parts = [(name, float(v)) for name, v in shown.items()]
    parts.append(("__other__", float(rest.sum())))
    for name, value in parts:
        score += value
        current = sigmoid(score)
        other = name == "__other__"
        steps.append(
            {
                "feature": name,
                "label": "All other factors" if other else driver_label(name),
                "value_text": f"{len(rest)} smaller factors"
                if other
                else format_value(name, raw_row[name]),
                "effect_pts": (current - previous) * 100,
                "start": previous,
                "end": current,
                "sensitive": (not other) and is_sensitive(name),
            }
        )
        previous = current
    return {"start": start, "end": previous, "steps": steps}


def signed_pts(effect_pts: float) -> str:
    """'+2.1 pts' or '−2.1 pts' (true minus sign), so the sign is readable without colour."""
    sign = "+" if effect_pts >= 0 else "\u2212"
    return f"{sign}{abs(effect_pts):.1f} pts"


def effect_phrase(effect_pts: float) -> str:
    return f"{signed_pts(effect_pts)}, {'raises' if effect_pts >= 0 else 'lowers'} risk"


def waterfall_svg(wf: dict) -> str:
    """Inline-SVG waterfall. Each driver is a row: label and value on two lines, then a bar.
    Text sits above the bars (never beside them), so labels can never be truncated."""
    width, pad, row_h = 380, 12, 56  # narrow viewBox: text stays readable when scaled to a phone
    x0, x1 = pad, width - pad
    points = [wf["start"], wf["end"]] + [s["start"] for s in wf["steps"]]
    points += [s["end"] for s in wf["steps"]]
    span = max(points) - min(points)
    margin = max(0.15 * span, 0.005)
    lo, hi = max(0.0, min(points) - margin), min(1.0, max(points) + margin)

    def x(p: float) -> float:
        return x0 + (p - lo) / (hi - lo) * (x1 - x0)

    rows: list[str] = []
    y = 8.0

    def total_row(title: str, prob: float) -> None:
        nonlocal y
        rows.append(f'<text class="wf-label" x="{x0}" y="{y + 14:.0f}">{html.escape(title)}</text>')
        rows.append(
            f'<text class="wf-total" x="{x1}" y="{y + 14:.0f}" text-anchor="end">{pct(prob)}</text>'
        )
        rows.append(
            f'<line class="wf-axis" x1="{x0}" x2="{x1}" y1="{y + 34:.0f}" y2="{y + 34:.0f}"/>'
        )
        rows.append(f'<circle class="wf-dot" cx="{x(prob):.1f}" cy="{y + 34:.0f}" r="5"/>')
        y += row_h - 8

    total_row("Typical applicant (model baseline)", wf["start"])
    for step in wf["steps"]:
        up = step["effect_pts"] >= 0
        tag = ' <tspan class="wf-tag">sensitive input</tspan>' if step["sensitive"] else ""
        rows.append(
            f'<text class="wf-label" x="{x0}" y="{y + 14:.0f}">'
            f"{html.escape(step['label'])}{tag}</text>"
        )
        # A long value ("Secondary / secondary special") would collide with the effect text on
        # the same line, so the effect moves to its own line below it
        extra = 16 if len(step["value_text"]) > 22 else 0
        rows.append(
            f'<text class="wf-value" x="{x0}" y="{y + 30:.0f}">'
            f"{html.escape(step['value_text'])}</text>"
        )
        rows.append(
            f'<text class="wf-effect {"up" if up else "down"}" x="{x1}" y="{y + 30 + extra:.0f}" '
            f'text-anchor="end">{effect_phrase(step["effect_pts"])}</text>'
        )
        left, right = sorted([x(step["start"]), x(step["end"])])
        bar_top = y + 38 + extra
        rows.append(
            f'<rect class="wf-bar {"up" if up else "down"}" x="{left:.1f}" '
            f'y="{bar_top:.0f}" width="{max(right - left, 3):.1f}" height="9" rx="3"/>'
        )
        y += row_h + extra
    total_row("This applicant", wf["end"])
    digits = 0 if (hi - lo) > 0.1 else 1
    rows.append(f'<text class="wf-axis-label" x="{x0}" y="{y + 14:.0f}">{pct(lo, digits)}</text>')
    rows.append(
        f'<text class="wf-axis-label" x="{x1}" y="{y + 14:.0f}" text-anchor="end">'
        f"{pct(hi, digits)}</text>"
    )
    height = y + 24
    title = f"Waterfall from {pct(wf['start'])} to {pct(wf['end'])} default risk. " + " ".join(
        f"{s['label']}: {effect_phrase(s['effect_pts'])}." for s in wf["steps"]
    )
    return (
        f'<svg class="waterfall" viewBox="0 0 {width} {height:.0f}" role="img" '
        f'aria-label="{html.escape(title)}" xmlns="http://www.w3.org/2000/svg">'
        f"{''.join(rows)}</svg>"
    )
