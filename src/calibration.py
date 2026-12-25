"""Phase 4: does calibrating the tuned LightGBM make its probabilities more honest?

Calibration = learning a small map from raw model score to real default probability.
Leakage rule: calibrators are fitted ONLY on out-of-fold scores of the outer-training rows
of each CV fold. The outer-validation rows never reach the model or the calibrators.

Run:  python -m src.calibration
"""

import json

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import SEED
from src.evaluate import brier, expected_calibration_error, mean_std, update_results_section
from src.pipeline import build_lgbm
from src.train import REPORTS, make_folds, prepare_xy

INNER_FOLDS = 3  # folds used to get out-of-fold scores for fitting the calibrators
METHODS = ["raw", "platt", "isotonic"]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)  # avoid log(0)
    return np.log(p / (1 - p))


class PlattScaler:
    """Platt scaling: logistic regression on the logit of the raw score (2 parameters)."""

    def fit(self, prob: np.ndarray, y: np.ndarray) -> "PlattScaler":
        self.lr = (
            LogisticRegression()
        )  # 1 feature, ~200k rows: default regularisation is negligible
        self.lr.fit(_logit(prob).reshape(-1, 1), y)
        return self

    def predict(self, prob: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(_logit(prob).reshape(-1, 1))[:, 1]


def fit_calibrators(raw_prob: np.ndarray, y: np.ndarray) -> dict:
    """Platt (smooth S-curve, few parameters) and isotonic (flexible step function)."""
    return {
        "platt": PlattScaler().fit(raw_prob, y),
        # clip: scores outside the training range get the nearest value instead of an error
        "isotonic": IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_prob, y),
    }


def calibrated_fold_predictions(X, y, train_idx, val_idx, params) -> dict[str, np.ndarray]:
    """Predictions on one outer-validation fold, raw and calibrated both ways."""
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]

    # 1) Out-of-fold scores INSIDE the outer-training rows (each row scored by a model
    #    that never saw it), so the calibrators learn from honest scores.
    oof = np.zeros(len(train_idx))
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    for a, b in inner.split(X_tr, y_tr):
        m = build_lgbm(X_tr, params).fit(X_tr.iloc[a], y_tr.iloc[a])
        oof[b] = m.predict_proba(X_tr.iloc[b])[:, 1]
    calibrators = fit_calibrators(oof, y_tr.to_numpy())

    # 2) Final model on all outer-training rows, scored on the untouched validation fold.
    model = build_lgbm(X_tr, params).fit(X_tr, y_tr)
    raw = model.predict_proba(X.iloc[val_idx])[:, 1]
    return {"raw": raw, **{k: c.predict(raw) for k, c in calibrators.items()}}


def metrics_for(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    return {
        "brier": brier(y, prob),
        "log_loss": float(log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6))),
        "ece": expected_calibration_error(y, prob),
        "roc_auc": float(roc_auc_score(y, prob)),
    }


def plot_reliability(y: np.ndarray, pooled: dict[str, np.ndarray], path) -> None:
    """Reliability curve: if calibrated, points sit on the diagonal
    (predicted 10% -> about 10% really default)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = {"raw": "#d95f02", "platt": "#1b9e77", "isotonic": "#7570b3"}
    for name in METHODS:
        # quantile bins: equal number of applicants per point
        frac_pos, mean_pred = calibration_curve(y, pooled[name], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name, color=colors[name])
    top = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, top], [0, top], "k--", label="perfect")
    ax.set_xlabel("Mean predicted default probability")
    ax.set_ylabel("Actual default rate")
    ax.set_title("Reliability curve (out-of-fold, tuned LightGBM)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    params = json.loads((REPORTS / "best_params.json").read_text())
    X, y = prepare_xy()
    folds = make_folds(X, y)

    per_fold: dict[str, list[dict]] = {m: [] for m in METHODS}
    pooled_prob: dict[str, list] = {m: [] for m in METHODS}
    pooled_y: list = []
    for i, (train_idx, val_idx) in enumerate(folds, start=1):
        preds = calibrated_fold_predictions(X, y, train_idx, val_idx, params)
        y_val = y.iloc[val_idx].to_numpy()
        for m in METHODS:
            per_fold[m].append(metrics_for(y_val, preds[m]))
            pooled_prob[m].append(preds[m])
        pooled_y.append(y_val)
        print(f"fold {i}/{len(folds)} done")

    pooled = {m: np.concatenate(v) for m, v in pooled_prob.items()}
    y_all = np.concatenate(pooled_y)
    plot_reliability(y_all, pooled, REPORTS / "figures" / "calibration.png")

    # Table: mean +/- std over folds
    rows = [
        "| Version | Brier (lower=better) | Log loss | ECE | ROC-AUC |",
        "|---|---|---|---|---|",
    ]
    for m in METHODS:
        cells = []
        for key in ["brier", "log_loss", "ece", "roc_auc"]:
            mean, std = mean_std([f[key] for f in per_fold[m]])
            cells.append(f"{mean:.5f} +/- {std:.5f}")
        rows.append(f"| {m} | " + " | ".join(cells) + " |")

    # Paired comparison per fold: positive gap = calibration lowered the Brier score
    verdicts = []
    helped = []
    for m in ["platt", "isotonic"]:
        gaps = [r["brier"] - c["brier"] for r, c in zip(per_fold["raw"], per_fold[m], strict=True)]
        wins = sum(g > 0 for g in gaps)
        if wins >= 4 and np.mean(gaps) > 0:  # better in (nearly) every fold, not just on average
            helped.append(m)
        verdicts.append(
            f"- {m}: Brier improved in {wins} of {len(gaps)} folds "
            f"(mean gain {np.mean(gaps):+.5f})."
        )
    verdict = (
        f"**Verdict: calibration helped ({', '.join(helped)}).**"
        if helped
        else "**Verdict: calibration did NOT help.** The raw model was already well calibrated "
        "(see the figure); neither method gave a consistent Brier improvement."
    )
    baseline = float(y_all.mean() * (1 - y_all.mean()))

    body = f"""Tuned LightGBM (C), pooled and per-fold out-of-fold predictions on the 80% training
part. Calibrators were fitted only on inner out-of-fold scores of each fold's training rows.
Holdout NOT used. Mean +/- std over {len(folds)} folds.

{chr(10).join(rows)}

Reference: Brier score of always predicting the default rate = {baseline:.5f}.

Paired per-fold comparison with raw:

{chr(10).join(verdicts)}

{verdict}

Figure: `reports/figures/calibration.png`."""
    update_results_section("Phase 4: calibration", body)
    (REPORTS / "calibration_results.json").write_text(json.dumps(per_fold, indent=2))
    print(body)


if __name__ == "__main__":
    main()
    pd.set_option("display.width", 100)
