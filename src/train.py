"""Phase 3: cross-validate three models on the TRAINING part only (holdout untouched).

Run:  python -m src.train
"""

import json
from collections.abc import Callable
from pathlib import Path

import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data import ROOT, SEED, TARGET, load_bureau, load_previous_application, load_train
from src.evaluate import mean_std, score_all
from src.features import build_features, feature_columns
from src.pipeline import DEFAULT_LGBM_PARAMS, build_lgbm, build_logreg

N_FOLDS = 5
N_TRIALS = 30  # hard cap from the project spec
REPORTS = ROOT / "reports"
METRICS = ["roc_auc", "pr_auc", "ks"]


def prepare_xy() -> tuple[pd.DataFrame, pd.Series]:
    """Training features and target. Only the 80% train part is ever loaded here."""
    df = build_features(load_train(), load_bureau(), load_previous_application())
    return df[feature_columns(df)], df[TARGET]


def make_folds(X: pd.DataFrame, y: pd.Series) -> list[tuple]:
    """5 stratified folds with a fixed seed: every model sees the SAME folds,
    so differences between models are not caused by different splits."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(X, y))


def cv_scores(build: Callable, X: pd.DataFrame, y: pd.Series, folds: list) -> dict:
    """Fit a fresh Pipeline on each training fold, score on the matching validation fold."""
    scores: dict[str, list[float]] = {m: [] for m in METRICS}
    for train_idx, val_idx in folds:
        model = build(X)  # new, unfitted pipeline: imputer/scaler learn from this fold only
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        for name, value in score_all(y.iloc[val_idx].to_numpy(), prob).items():
            scores[name].append(value)
    return scores


def tune_lgbm(X: pd.DataFrame, y: pd.Series, folds: list) -> dict:
    """Optuna search (max 30 trials). The objective is mean CV ROC-AUC on the training folds;
    the holdout is never used."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 300,  # fixed so trials stay comparable and fast
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        scores = cv_scores(lambda X_: build_lgbm(X_, params), X, y, folds)
        return mean_std(scores["roc_auc"])[0]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(
        objective,
        n_trials=N_TRIALS,
        callbacks=[lambda s, t: print(f"trial {t.number + 1}/{N_TRIALS}: AUC {t.value:.4f}")],
    )
    return {"n_estimators": 300, "subsample_freq": 1, **study.best_params}


def results_table(results: dict[str, dict]) -> str:
    """Markdown table of mean +/- std over the folds."""
    lines = ["| Model | ROC-AUC | PR-AUC | KS |", "|---|---|---|---|"]
    for name, scores in results.items():
        cells = []
        for metric in METRICS:
            mean, std = mean_std(scores[metric])
            cells.append(f"{mean:.4f} +/- {std:.4f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(results: dict[str, dict], best_params: dict, default_rate: float) -> None:
    """Write reports/results.md (numbers come straight from this run) plus raw JSON."""
    text = f"""# Results

## Phase 3: model comparison (5-fold stratified CV on the 80% training part)

Mean +/- std over {N_FOLDS} folds, seed {SEED}. The holdout has NOT been used.
Default rate in training data: {default_rate:.4f} (a random model's PR-AUC is about this).

{results_table(results)}

- A = logistic regression baseline, B = LightGBM defaults, C = LightGBM tuned with Optuna
  ({N_TRIALS} trials, objective = mean CV ROC-AUC).
- Caveat: C's parameters were chosen using these same folds, so its CV score is slightly
  optimistic. The untouched holdout (Phase 6) gives the honest estimate.

Tuned LightGBM parameters:

```json
{json.dumps(best_params, indent=2)}
```
"""
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.md").write_text(text, encoding="utf-8")
    (REPORTS / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    Path(REPORTS / "best_params.json").write_text(json.dumps(best_params, indent=2))


def main() -> None:
    X, y = prepare_xy()
    folds = make_folds(X, y)
    print(f"training data {X.shape}, default rate {y.mean():.4f}")

    results = {}
    results["A: Logistic regression"] = cv_scores(build_logreg, X, y, folds)
    print("A done")
    results["B: LightGBM (defaults)"] = cv_scores(
        lambda X_: build_lgbm(X_, DEFAULT_LGBM_PARAMS), X, y, folds
    )
    print("B done")

    best_params = tune_lgbm(X, y, folds)
    results["C: LightGBM (tuned)"] = cv_scores(lambda X_: build_lgbm(X_, best_params), X, y, folds)
    print(results_table(results))
    write_report(results, best_params, float(y.mean()))


if __name__ == "__main__":
    main()
