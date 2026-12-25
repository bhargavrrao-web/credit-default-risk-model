"""Phase 6: final holdout evaluation and a cost-based approval threshold.

Rules enforced here:
  * The holdout is scored ONCE. Predictions are saved; every later run reads the saved file.
    (To redo it you must delete data/processed/holdout_predictions.csv on purpose.)
  * The threshold is chosen on TRAINING out-of-fold predictions, never on the holdout.

Run:  python -m src.decision
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import (
    ID_COL,
    PROCESSED_DIR,
    SEED,
    TARGET,
    load_bureau,
    load_holdout,
    load_previous_application,
)
from src.evaluate import brier, expected_calibration_error, score_all, update_results_section
from src.features import build_features, feature_columns
from src.pipeline import build_lgbm
from src.train import REPORTS, make_folds, prepare_xy

FIG_DIR = REPORTS / "figures"
HOLDOUT_PREDS = PROCESSED_DIR / "holdout_predictions.csv"
TRAIN_OOF = PROCESSED_DIR / "train_oof_predictions.csv"
MODEL_PATH = PROCESSED_DIR / "final_model.joblib"

# ASSUMPTION (not a fact): a missed default costs 5x a lost good customer.
COST_MISSED_DEFAULT = 5.0
COST_LOST_GOOD = 1.0
SENSITIVITY_RATIOS = [2.0, 5.0, 10.0]
THRESHOLDS = np.round(np.arange(0.01, 0.60, 0.002), 3)  # candidate "approve if risk < t" cutoffs
AGE_BANDS = [0, 30, 40, 50, 60, 100]
MIN_GROUP_FOR_AUC = 100  # AUC on a handful of people is noise


# ---------- cost logic ----------


def cost_curve(
    y: np.ndarray, prob: np.ndarray, c_missed: float, c_lost: float, thresholds=THRESHOLDS
) -> pd.DataFrame:
    """For each threshold t: approve applicants with predicted risk < t, reject the rest.
    cost = (c_missed * approved defaulters + c_lost * rejected good customers) / n."""
    y, prob = np.asarray(y), np.asarray(prob)
    rows = []
    for t in thresholds:
        approve = prob < t
        missed = np.sum(approve & (y == 1))  # approved but defaulted
        lost = np.sum(~approve & (y == 0))  # rejected but would have repaid
        rows.append(
            {
                "threshold": t,
                "approval_rate": approve.mean(),
                "default_rate_approved": y[approve].mean() if approve.any() else np.nan,
                "cost": (c_missed * missed + c_lost * lost) / len(y),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame) -> float:
    """The threshold with the lowest expected cost."""
    return float(curve.loc[curve["cost"].idxmin(), "threshold"])


def theory_threshold(c_missed: float, c_lost: float) -> float:
    """With truly calibrated probabilities, approve if p*c_missed < (1-p)*c_lost,
    i.e. p < c_lost / (c_lost + c_missed). For 5:1 this is 1/6 = 0.167."""
    return c_lost / (c_lost + c_missed)


def at_threshold(y: np.ndarray, prob: np.ndarray, t: float, c_missed: float, c_lost: float) -> dict:
    """Outcome numbers when the fixed threshold t is applied."""
    row = cost_curve(y, prob, c_missed, c_lost, thresholds=[t]).iloc[0]
    return row.to_dict()


# ---------- subgroups ----------


def subgroup_table(df: pd.DataFrame, group_col: str, t: float) -> pd.DataFrame:
    """Per group: size, default rate, AUC, approval rate, default rate among approved."""
    rows = []
    for name, g in df.groupby(group_col, observed=True):
        approve = g["prob"] < t
        has_both = g[TARGET].nunique() == 2
        auc = (
            roc_auc_score(g[TARGET], g["prob"])
            if has_both and len(g) >= MIN_GROUP_FOR_AUC
            else np.nan
        )
        rows.append(
            {
                "group": str(name),
                "n": len(g),
                "default_rate": g[TARGET].mean(),
                "auc": auc,
                "approval_rate": approve.mean(),
                "default_rate_approved": g.loc[approve, TARGET].mean() if approve.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    def cell(v):
        return "n/a" if pd.isna(v) else f"{v:.3f}" if isinstance(v, float) else str(v)

    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


# ---------- training-side steps (no holdout) ----------


def train_oof(X: pd.DataFrame, y: pd.Series, params: dict) -> np.ndarray:
    """Out-of-fold predictions on the training part (each row scored by a model that did not
    see it). Used to choose the threshold WITHOUT touching the holdout. Cached on disk."""
    if TRAIN_OOF.exists():
        return pd.read_csv(TRAIN_OOF)["prob"].to_numpy()
    oof = np.zeros(len(X))
    for tr_idx, va_idx in make_folds(X, y):
        m = build_lgbm(X, params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    pd.DataFrame({"prob": oof}).to_csv(TRAIN_OOF, index=False)
    return oof


# ---------- the one holdout touch ----------


def holdout_predictions(X_train: pd.DataFrame, y_train: pd.Series, params: dict) -> pd.DataFrame:
    """Fit the final model on ALL training rows and score the holdout ONCE.
    If predictions already exist the holdout is NOT touched again."""
    if HOLDOUT_PREDS.exists():
        print("Holdout already scored earlier: reading saved predictions (holdout not touched).")
        return pd.read_csv(HOLDOUT_PREDS)

    model = build_lgbm(X_train, params).fit(X_train, y_train)
    raw = load_holdout()
    feats = build_features(raw, load_bureau(), load_previous_application())
    X_hold = feats[feature_columns(feats)]
    out = pd.DataFrame(
        {
            ID_COL: feats[ID_COL],
            TARGET: feats[TARGET],
            "prob": model.predict_proba(X_hold)[:, 1],
            "CODE_GENDER": raw["CODE_GENDER"],
            "age_years": -raw["DAYS_BIRTH"] / 365,
        }
    )
    out.to_csv(HOLDOUT_PREDS, index=False)
    joblib.dump(model, MODEL_PATH)
    return out


# ---------- plots ----------


def plot_approval_vs_default(curve: pd.DataFrame, t: float, base_rate: float, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve["approval_rate"] * 100, curve["default_rate_approved"] * 100, color="#1f78b4")
    chosen = curve.iloc[(curve["threshold"] - t).abs().argmin()]
    ax.scatter(
        [chosen["approval_rate"] * 100], [chosen["default_rate_approved"] * 100],
        color="#d95f02", zorder=3, label=f"chosen threshold {t:.3f}",
    )  # fmt: skip
    ax.axhline(base_rate * 100, color="grey", ls="--", label="approve everyone")
    ax.set_xlabel("Approval rate (%)")
    ax.set_ylabel("Default rate among approved (%)")
    ax.set_title("Holdout: approve more, accept more defaults")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cost_vs_threshold(hold_curve, train_curve, t, approve_all, reject_all, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(hold_curve["threshold"], hold_curve["cost"], color="#1f78b4", label="holdout")
    ax.plot(
        train_curve["threshold"],
        train_curve["cost"],
        color="#7570b3",
        ls=":",
        label="train (out-of-fold)",
    )
    ax.axvline(t, color="#d95f02", label=f"chosen on train: {t:.3f}")
    ax.axhline(approve_all, color="grey", ls="--", label="approve everyone")
    ax.axhline(reject_all, color="black", ls="--", label="reject everyone")
    ax.set_xlabel("Approve if predicted default risk is below this threshold")
    ax.set_ylabel("Expected cost per applicant")
    ax.set_title(
        f"Expected cost vs threshold (missed default = {COST_MISSED_DEFAULT:g}x lost good)"
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- main ----------


LIMITATIONS = """Limitations (please read):
- **Cost ratio is an assumption.** 5:1 is not measured from real profit and loss. Every loan is
  treated as the same size, but real losses depend on the amount and on interest earned.
- **Selection bias.** The data only contains applicants who were accepted and whose outcome is
  known. The model never saw people who were rejected, so its performance on the full applicant
  pool is unknown (the "reject inference" problem).
- **Random split, not out-of-time.** Train and holdout come from the same period, so this does
  not show how the model behaves when the economy or the customer mix changes.
- **Sensitive attributes are in the model** (gender, age). No fairness mitigation was applied;
  the subgroup table only measures gaps and is not a legal or compliance check.
- **Unknown input provenance.** The EXT_SOURCE scores are third-party scores whose construction is
  undocumented here; a real system must confirm they are available at decision time.
- **Explanations are not causes.** SHAP describes the model, not why people default.
- **Uncertainty.** One holdout of limited size gives one estimate; see the confidence interval.
"""


def main() -> None:
    params = json.loads((REPORTS / "best_params.json").read_text())
    X, y = prepare_xy()

    # 1) Threshold from TRAINING out-of-fold predictions only
    oof = train_oof(X, y, params)
    train_curve = cost_curve(y.to_numpy(), oof, COST_MISSED_DEFAULT, COST_LOST_GOOD)
    t = best_threshold(train_curve)
    t_theory = theory_threshold(COST_MISSED_DEFAULT, COST_LOST_GOOD)

    # 2) Holdout scored once
    hold = holdout_predictions(X, y, params)
    yh, ph = hold[TARGET].to_numpy(), hold["prob"].to_numpy()

    metrics = score_all(yh, ph)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(1000):  # bootstrap: re-draw the holdout with replacement to see AUC spread
        idx = rng.integers(0, len(yh), len(yh))
        boots.append(roc_auc_score(yh[idx], ph[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    cv = json.loads((REPORTS / "cv_results.json").read_text())["C: LightGBM (tuned)"]

    hold_curve = cost_curve(yh, ph, COST_MISSED_DEFAULT, COST_LOST_GOOD)
    chosen = at_threshold(yh, ph, t, COST_MISSED_DEFAULT, COST_LOST_GOOD)
    approve_all = at_threshold(yh, ph, 1.01, COST_MISSED_DEFAULT, COST_LOST_GOOD)["cost"]
    reject_all = at_threshold(yh, ph, 0.0, COST_MISSED_DEFAULT, COST_LOST_GOOD)["cost"]
    saving = 1 - chosen["cost"] / min(approve_all, reject_all)

    plot_approval_vs_default(hold_curve, t, float(yh.mean()), FIG_DIR / "approval_vs_default.png")
    plot_cost_vs_threshold(
        hold_curve, train_curve, t, approve_all, reject_all, FIG_DIR / "cost_vs_threshold.png"
    )

    # Sensitivity: thresholds chosen on TRAIN for other cost ratios, then applied to holdout
    sens = []
    for ratio in SENSITIVITY_RATIOS:
        tr_curve = cost_curve(y.to_numpy(), oof, ratio, COST_LOST_GOOD)
        t_r = best_threshold(tr_curve)
        r = at_threshold(yh, ph, t_r, ratio, COST_LOST_GOOD)
        sens.append(
            {
                "missed:lost cost": f"{ratio:g}:1",
                "threshold (from train)": t_r,
                "approval_rate": r["approval_rate"],
                "default_rate_approved": r["default_rate_approved"],
                "holdout cost": r["cost"],
            }
        )

    hold["age_band"] = pd.cut(hold["age_years"], AGE_BANDS).astype(str)
    gender = subgroup_table(hold, "CODE_GENDER", t)
    age = subgroup_table(hold, "age_band", t)

    body = f"""**The holdout was scored exactly once** (predictions saved; later runs only re-read them).
Final model: tuned LightGBM fitted on all {len(X)} training rows, raw probabilities
(calibration did not help, see Phase 4). Holdout size: {len(yh)} applicants,
default rate {yh.mean():.4f}.

### Holdout metrics

| Metric | Holdout | 5-fold CV on train (mean +/- std) |
|---|---|---|
| ROC-AUC | {metrics["roc_auc"]:.4f} (95% bootstrap CI {lo:.4f} to {hi:.4f}) | {np.mean(cv["roc_auc"]):.4f} +/- {np.std(cv["roc_auc"], ddof=1):.4f} |
| PR-AUC | {metrics["pr_auc"]:.4f} | {np.mean(cv["pr_auc"]):.4f} +/- {np.std(cv["pr_auc"], ddof=1):.4f} |
| KS | {metrics["ks"]:.4f} | {np.mean(cv["ks"]):.4f} +/- {np.std(cv["ks"], ddof=1):.4f} |
| Brier | {brier(yh, ph):.5f} | see Phase 4 |
| ECE | {expected_calibration_error(yh, ph):.5f} | see Phase 4 |

### Cost-based decision

**Assumption:** a missed default (approving someone who defaults) costs
**{COST_MISSED_DEFAULT:g}x** a lost good customer (rejecting someone who would have repaid).
This ratio is an assumption, not a measured fact; it is a parameter in `src/decision.py`.

- Threshold (approve if predicted default risk is below it), chosen on **training out-of-fold**
  predictions: **{t:.3f}**. Theory for calibrated probabilities: 1/(1+{COST_MISSED_DEFAULT:g}) = {t_theory:.3f}.
- On the holdout at that fixed threshold: approval rate **{chosen["approval_rate"]:.1%}**,
  default rate among approved **{chosen["default_rate_approved"]:.2%}**
  (vs {yh.mean():.2%} if everyone were approved).
- Expected cost per applicant: **{chosen["cost"]:.4f}** vs {approve_all:.4f} (approve everyone) and
  {reject_all:.4f} (reject everyone): {saving:.1%} lower than the better of the two.

Sensitivity to the cost assumption (threshold chosen on train for each ratio, evaluated on holdout):

{_md_table(pd.DataFrame(sens))}

### Subgroups (at the chosen threshold; AUC shown only for groups of at least {MIN_GROUP_FOR_AUC})

By gender:

{_md_table(gender)}

By age band (years):

{_md_table(age)}

Gaps here are measured, not corrected. Gender and age are inputs to the model (see Phase 5).

{LIMITATIONS}
Figures: `reports/figures/approval_vs_default.png`, `reports/figures/cost_vs_threshold.png`."""
    update_results_section("Phase 6: final holdout evaluation and decision", body)
    print(body)


if __name__ == "__main__":
    main()
