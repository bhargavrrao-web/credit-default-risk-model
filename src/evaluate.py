"""Metrics. Accuracy is useless at an 8% default rate, so we use ranking metrics."""

import re
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """KS = biggest gap between the cumulative share of defaulters and of non-defaulters
    when applicants are sorted by score. Banks like it: 0 = useless, 1 = perfect split."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def score_all(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """All three metrics for one set of predicted default probabilities."""
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        # PR-AUC (average precision) focuses on the rare defaulters; baseline = default rate
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and standard deviation across CV folds (ddof=1: sample std of 5 folds)."""
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1))


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score = mean squared gap between predicted probability and the 0/1 outcome.
    Lower is better. Always predicting the default rate gives p*(1-p) (about 0.074 here)."""
    return float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """ECE: sort by score, cut into equal-size bins, and average |actual rate - mean
    predicted probability| weighted by bin size. Equal-size (quantile) bins are used
    because most scores are small, so equal-width bins would be nearly empty."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    order = np.argsort(y_prob, kind="stable")  # stable: tied scores keep input order
    total = 0.0
    for idx in np.array_split(order, n_bins):
        total += len(idx) * abs(y_true[idx].mean() - y_prob[idx].mean())
    return float(total / len(y_true))


RESULTS_PATH = Path(__file__).resolve().parents[1] / "reports" / "results.md"


def update_results_section(heading: str, body: str, path: Path = RESULTS_PATH) -> None:
    """Replace (or append) one '## heading' section of results.md, leave the rest alone.
    This lets each phase write its own numbers without wiping the other phases."""
    text = path.read_text(encoding="utf-8") if path.exists() else "# Results\n"
    parts = re.split(r"(?m)^(?=## )", text)  # cut right before every '## ' line
    head, sections = parts[0], parts[1:]
    new = f"## {heading}\n\n{body.strip()}\n\n"
    kept = [new if s.startswith(f"## {heading}\n") else s.rstrip() + "\n\n" for s in sections]
    if new not in kept:
        kept.append(new)
    path.parent.mkdir(exist_ok=True)
    path.write_text(head.rstrip() + "\n\n" + "".join(kept).rstrip() + "\n", encoding="utf-8")
