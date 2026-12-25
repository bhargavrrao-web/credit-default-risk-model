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

## Phase 4: calibration

Tuned LightGBM (C), pooled and per-fold out-of-fold predictions on the 80% training
part. Calibrators were fitted only on inner out-of-fold scores of each fold's training rows.
Holdout NOT used. Mean +/- std over 5 folds.

| Version | Brier (lower=better) | Log loss | ECE | ROC-AUC |
|---|---|---|---|---|
| raw | 0.06731 +/- 0.00023 | 0.24378 +/- 0.00066 | 0.00360 +/- 0.00150 | 0.76589 +/- 0.00154 |
| platt | 0.06731 +/- 0.00023 | 0.24380 +/- 0.00065 | 0.00356 +/- 0.00152 | 0.76589 +/- 0.00154 |
| isotonic | 0.06734 +/- 0.00022 | 0.24399 +/- 0.00075 | 0.00289 +/- 0.00082 | 0.76567 +/- 0.00167 |

Reference: Brier score of always predicting the default rate = 0.07421.

Paired per-fold comparison with raw:

- platt: Brier improved in 3 of 5 folds (mean gain +0.00000).
- isotonic: Brier improved in 0 of 5 folds (mean gain -0.00002).

**Verdict: calibration did NOT help.** The raw model was already well calibrated (see the figure); neither method gave a consistent Brier improvement.

Figure: `reports/figures/calibration.png`.
