"""Metrics. Accuracy is useless at an 8% default rate, so we use ranking metrics."""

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
