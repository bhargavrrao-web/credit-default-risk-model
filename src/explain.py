"""Phase 5: explain the tuned LightGBM with SHAP.

SHAP gives each feature a contribution (in log-odds) to one applicant's score:
   base value + sum of feature contributions = the model's raw score for that applicant.
Positive = pushes towards default, negative = pushes towards repaying.

We fit on fold-1 training rows and explain UNSEEN fold-1 validation rows. The holdout
is not used.

Run:  python -m src.explain
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.data import SEED, load_bureau, load_previous_application
from src.evaluate import update_results_section
from src.pipeline import build_lgbm
from src.train import REPORTS, make_folds, prepare_xy

FIG_DIR = REPORTS / "figures"
N_SHAP_ROWS = 5000  # SHAP on every row is slow and the plot does not need it
LEAKAGE_AUC = 0.80  # one feature alone this good at ranking defaults is suspicious here


def transformed_frame(model, X: pd.DataFrame) -> pd.DataFrame:
    """Run the pipeline's preprocessing step and give columns their original names
    (sklearn prefixes them with 'cat__' / 'remainder__')."""
    out = model.named_steps["prep"].transform(X)
    out.columns = [c.split("__", 1)[1] for c in out.columns]
    return out


def shap_matrix(lgbm, data: pd.DataFrame) -> tuple[np.ndarray, float]:
    """(n_rows x n_features) SHAP values in log-odds, plus the base value."""
    explainer = shap.TreeExplainer(lgbm)
    values = explainer.shap_values(data)
    if isinstance(values, list):  # older shap versions return [class0, class1]
        values = values[1]
    base = float(np.ravel(explainer.expected_value)[-1])
    return np.asarray(values), base


def top_features(values: np.ndarray, columns: list[str], k: int = 15) -> pd.DataFrame:
    """Rank features by mean |SHAP| = average size of their push on the score."""
    imp = pd.Series(np.abs(values).mean(axis=0), index=columns, name="mean_abs_shap")
    return imp.sort_values(ascending=False).head(k).to_frame()


def top_contributions(contrib: pd.Series, raw_row: pd.Series, k: int = 10) -> pd.DataFrame:
    """The k biggest contributions for ONE applicant, labelled 'feature = value'.
    `contrib` is indexed by feature NAME, and the value is looked up by name too, so the
    two can never get misaligned (SHAP columns and raw columns are in different orders)."""
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).head(k).index)
    labels = [f"{name} = {_fmt(raw_row[name])}" for name in top.index]
    return pd.DataFrame({"label": labels, "shap": top.to_numpy()})


def plot_applicant(contrib: pd.Series, raw_row, prob, title, path, k: int = 10) -> None:
    """Bar chart of the k biggest contributions for ONE applicant.
    Orange = raises default risk, blue = lowers it. Units are log-odds."""
    top = top_contributions(contrib, raw_row, k).iloc[::-1]  # reversed: biggest at the top
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        top["label"], top["shap"], color=["#d95f02" if v > 0 else "#1f78b4" for v in top["shap"]]
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP contribution to default score (log-odds)")
    ax.set_title(f"{title}\npredicted default probability {prob:.1%}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(v) -> str:
    return (
        "missing"
        if pd.isna(v)
        else f"{v:.3g}"
        if isinstance(v, int | float | np.number)
        else str(v)
    )


def univariate_auc(raw: pd.DataFrame, y: pd.Series, features: list[str]) -> dict[str, float]:
    """AUC of each feature used ALONE as a score (numeric features only).
    A single feature with AUC near 1 would mean it almost gives away the answer = leakage."""
    out = {}
    for f in features:
        if f in raw and pd.api.types.is_numeric_dtype(raw[f]):
            col = raw[f].fillna(raw[f].median())
            auc = roc_auc_score(y, col)
            out[f] = float(max(auc, 1 - auc))  # direction does not matter
    return out


def pick_applicants(prob: np.ndarray) -> dict[str, int]:
    """Row positions of an illustrative approved / borderline / declined applicant.
    The real cutoff comes from costs in Phase 6; here we only need three contrasting cases:
    approved ~ 10th percentile of risk, borderline ~ 80th (a cutoff approving 80%),
    declined ~ 97th."""
    picks = {}
    for name, q in [("approved", 0.10), ("borderline", 0.80), ("declined", 0.97)]:
        picks[name] = int(np.argmin(np.abs(prob - np.quantile(prob, q))))
    return picks


def direction_checks(sv: pd.DataFrame, raw: pd.DataFrame, X_train: pd.DataFrame, y_train) -> str:
    """Does each feature push the score in a sensible direction? Mean SHAP per bucket of
    the feature, next to the plain default rate in the training rows."""
    bands = [0, 25, 30, 40, 50, 60, 100]
    age = -raw["DAYS_BIRTH"] / 365  # DAYS_BIRTH is negative: -age in days
    band = pd.cut(age, bands)
    train_band = pd.cut(-X_train["DAYS_BIRTH"] / 365, bands)
    train_rate = y_train.groupby(train_band, observed=True).mean()
    lines = [
        "Age (from DAYS_BIRTH): mean SHAP of the age feature vs raw default rate",
        "",
        "| Age band | Rows | Mean SHAP | Raw default rate (train) |",
        "|---|---|---|---|",
    ]
    for b, shap_mean in sv["DAYS_BIRTH"].groupby(band, observed=True).mean().items():
        n = int((band == b).sum())
        lines.append(f"| {b} | {n} | {shap_mean:+.3f} | {train_rate[b]:.3f} |")

    lines += ["", "Mean SHAP by quartile of the feature value (lowest quartile first):", ""]
    for f in ["EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_EMPLOYED"]:
        q = pd.qcut(raw[f], 4, duplicates="drop")
        means = sv[f].groupby(q, observed=True).mean().round(3).tolist()
        lines.append(f"- {f}: {means}")

    g_shap = sv["CODE_GENDER"].groupby(raw["CODE_GENDER"]).mean().round(3).to_dict()
    g_rate = y_train.groupby(X_train["CODE_GENDER"]).mean().round(3).to_dict()
    lines.append(f"- CODE_GENDER mean SHAP {g_shap} vs raw default rate {g_rate}")
    lines.append(f"- EXT_SOURCE_1 is missing for {raw['EXT_SOURCE_1'].isna().mean():.1%} of rows")
    return "\n".join(lines)


def timing_check() -> str:
    """Leakage by TIME: side-table records must be from BEFORE the application.
    Both DAYS_ columns are relative to the application day, so negative = in the past."""
    last_credit = load_bureau()["DAYS_CREDIT"].max()
    last_decision = load_previous_application()["DAYS_DECISION"].max()
    return (
        f"Latest bureau DAYS_CREDIT = {last_credit}; "
        f"latest previous-application DAYS_DECISION = {last_decision} "
        "(0 or below means the record is not from after the application)."
    )


NOTES = """Analyst notes (written after reading the output above):

Makes business sense
- The three EXT_SOURCE scores dominate and are monotone: higher external score, lower risk.
- Shorter employment, more refusals in earlier applications, higher outside debt and a
  credit above the goods price all push risk up. This is what a credit officer expects.

Concerns
1. CODE_GENDER is the 5th most important feature. Its direction matches the raw default
   rates, but gender is a sensitive attribute and should not drive a real credit decision.
   Phase 6 checks subgroup behaviour. Age (DAYS_BIRTH, rank 10) is sensitive in the same way.
2. The age effect is NOT monotone: applicants under 25 get a lower risk contribution from age
   even though they default most often in the raw data. SHAP is conditional on the other
   features. A possible reason is that age is correlated with features such as external scores
   and employment length, so part of the age effect is already carried by them and age only
   adds an adjustment. This is a hypothesis: I have not tested it, so do not read it as a rule.
3. Missing values carry signal (for example EXT_SOURCE_1 is missing for over half of the rows),
   and some effects come from missingness itself. That is hard to explain to a rejected
   applicant, so a production system would need clear reason codes.
4. Categorical columns are ordinal-coded for LightGBM, so the colour on their beeswarm rows
   (gender, education) is arbitrary: read their direction from the numbers, not the colour.

Leakage verdict
- No top-15 feature is flagged: the strongest single feature alone reaches AUC 0.653, far below
  the 0.80 alarm level. In Phase 2 a test also showed the features do not use TARGET.
- The timing check above shows the bureau and previous-application records are not from after
  the application day.
- The screen cannot prove absence of leakage. It does not catch information that was only
  known after the decision, or how the EXT_SOURCE scores were built (their source is not
  documented in this dataset).
"""


def main() -> None:
    params = json.loads((REPORTS / "best_params.json").read_text())
    X, y = prepare_xy()
    train_idx, val_idx = make_folds(X, y)[0]
    model = build_lgbm(X, params).fit(X.iloc[train_idx], y.iloc[train_idx])

    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    prob = model.predict_proba(X_val)[:, 1]
    lgbm = model.named_steps["model"]

    # --- global view: random sample of unseen rows ---
    sample = X_val.sample(N_SHAP_ROWS, random_state=SEED)
    sample_t = transformed_frame(model, sample)
    values, base = shap_matrix(lgbm, sample_t)
    top = top_features(values, list(sample_t.columns))
    sv = pd.DataFrame(values, columns=sample_t.columns, index=sample_t.index)

    shap.summary_plot(values, sample_t, max_display=15, show=False)
    plt.title("SHAP summary: top 15 features (tuned LightGBM, unseen rows)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150)
    plt.close()

    # --- leakage screen on the top features ---
    uni = univariate_auc(X_val, y_val, list(top.index))
    top["univariate_auc"] = pd.Series(uni)
    top["flag"] = np.where(top["univariate_auc"] > LEAKAGE_AUC, "CHECK", "")

    # --- three single-applicant explanations ---
    picks = pick_applicants(prob)
    X_val_t = transformed_frame(model, X_val)
    case_lines = []
    for name, pos in picks.items():
        row_t = X_val_t.iloc[[pos]]
        v, _ = shap_matrix(lgbm, row_t)
        plot_applicant(
            pd.Series(v[0], index=row_t.columns),  # name-indexed: no positional mix-ups
            X_val.iloc[pos],
            prob[pos],
            f"{name.capitalize()} applicant",
            FIG_DIR / f"shap_applicant_{name}.png",
        )
        actual = "defaulted" if y_val.iloc[pos] == 1 else "repaid"
        case_lines.append(
            f"- {name}: predicted default probability {prob[pos]:.1%}, actually {actual}."
        )

    table = ["| Rank | Feature | Mean abs SHAP | Univariate AUC | Flag |", "|---|---|---|---|---|"]
    for i, (f, r) in enumerate(top.iterrows(), start=1):
        auc = "n/a (category)" if pd.isna(r["univariate_auc"]) else f"{r['univariate_auc']:.3f}"
        table.append(f"| {i} | {f} | {r['mean_abs_shap']:.4f} | {auc} | {r['flag']} |")

    body = f"""Tuned LightGBM fitted on fold-1 training rows; SHAP computed on {N_SHAP_ROWS} unseen
fold-1 validation rows. Holdout NOT used. SHAP units are log-odds.

{chr(10).join(table)}

Univariate AUC = how well that feature alone ranks defaulters (flag if above {LEAKAGE_AUC}).
Categorical columns are ordinal-coded for LightGBM, so no univariate AUC is computed for them.

Single-applicant examples (illustrative risk percentiles 10 / 80 / 97, not the final cutoff):

{chr(10).join(case_lines)}

{direction_checks(sv, sample, X.iloc[train_idx], y.iloc[train_idx])}

{timing_check()}

{NOTES}
Figures: `reports/figures/shap_summary.png`, `shap_applicant_approved.png`,
`shap_applicant_borderline.png`, `shap_applicant_declined.png`."""
    update_results_section("Phase 5: explainability", body)
    top.to_csv(REPORTS / "shap_top15.csv")
    print(body)


if __name__ == "__main__":
    main()
