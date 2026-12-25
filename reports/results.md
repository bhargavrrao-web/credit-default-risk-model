# Results

## Phase 3: model comparison (5-fold stratified CV on the 80% training part)

Mean +/- std over 5 folds, seed 42. The holdout has NOT been used.
Default rate in training data: 0.0807 (a random model's PR-AUC is about this).

| Model | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| A: Logistic regression | 0.7517 +/- 0.0028 | 0.2302 +/- 0.0060 | 0.3753 +/- 0.0078 |
| B: LightGBM (defaults) | 0.7633 +/- 0.0016 | 0.2501 +/- 0.0051 | 0.3932 +/- 0.0067 |
| C: LightGBM (tuned) | 0.7659 +/- 0.0015 | 0.2541 +/- 0.0057 | 0.3970 +/- 0.0056 |

- A = logistic regression baseline, B = LightGBM defaults, C = LightGBM tuned with Optuna
  (30 trials, objective = mean CV ROC-AUC).
- Caveat: C's parameters were chosen using these same folds, so its CV score is slightly
  optimistic. The untouched holdout (Phase 6) gives the honest estimate.

Tuned LightGBM parameters:

```json
{
  "n_estimators": 300,
  "subsample_freq": 1,
  "learning_rate": 0.04396652485529592,
  "num_leaves": 40,
  "min_child_samples": 167,
  "colsample_bytree": 0.589121321531939,
  "subsample": 0.795058296515812,
  "reg_lambda": 6.351914980859123
}
```
