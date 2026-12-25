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

## Phase 5: explainability

Tuned LightGBM fitted on fold-1 training rows; SHAP computed on 5000 unseen
fold-1 validation rows. Holdout NOT used. SHAP units are log-odds.

| Rank | Feature | Mean abs SHAP | Univariate AUC | Flag |
|---|---|---|---|---|
| 1 | EXT_SOURCE_2 | 0.3100 | 0.653 |  |
| 2 | EXT_SOURCE_3 | 0.3083 | 0.650 |  |
| 3 | EXT_SOURCE_1 | 0.1615 | 0.584 |  |
| 4 | CREDIT_GOODS_RATIO | 0.1267 | 0.569 |  |
| 5 | CODE_GENDER | 0.1091 | n/a (category) |  |
| 6 | BUREAU_DEBT_SUM | 0.0890 | 0.550 |  |
| 7 | NAME_EDUCATION_TYPE | 0.0874 | n/a (category) |  |
| 8 | DAYS_EMPLOYED | 0.0811 | 0.583 |  |
| 9 | OWN_CAR_AGE | 0.0798 | 0.528 |  |
| 10 | DAYS_BIRTH | 0.0777 | 0.588 |  |
| 11 | AMT_ANNUITY | 0.0676 | 0.501 |  |
| 12 | AMT_GOODS_PRICE | 0.0629 | 0.538 |  |
| 13 | PREV_REFUSED_RATE | 0.0593 | 0.566 |  |
| 14 | BUREAU_CREDIT_MEAN | 0.0538 | 0.517 |  |
| 15 | BUREAU_COUNT | 0.0509 | 0.513 |  |

Univariate AUC = how well that feature alone ranks defaulters (flag if above 0.8).
Categorical columns are ordinal-coded for LightGBM, so no univariate AUC is computed for them.

Single-applicant examples (illustrative risk percentiles 10 / 80 / 97, not the final cutoff):

- approved: predicted default probability 1.7%, actually repaid.
- borderline: predicted default probability 11.9%, actually repaid.
- declined: predicted default probability 30.3%, actually defaulted.

Age (from DAYS_BIRTH): mean SHAP of the age feature vs raw default rate

| Age band | Rows | Mean SHAP | Raw default rate (train) |
|---|---|---|---|
| (0, 25] | 236 | -0.206 | 0.124 |
| (25, 30] | 542 | -0.048 | 0.111 |
| (30, 40] | 1309 | +0.082 | 0.096 |
| (40, 50] | 1227 | +0.036 | 0.077 |
| (50, 60] | 1098 | -0.063 | 0.061 |
| (60, 100] | 588 | -0.076 | 0.049 |

Mean SHAP by quartile of the feature value (lowest quartile first):

- EXT_SOURCE_2: [0.543, 0.066, -0.152, -0.465]
- EXT_SOURCE_3: [0.644, 0.068, -0.227, -0.488]
- DAYS_EMPLOYED: [-0.113, -0.003, 0.076, 0.11]
- CODE_GENDER mean SHAP {'F': -0.086, 'M': 0.154} vs raw default rate {'F': 0.07, 'M': 0.101, 'XNA': 0.0}
- EXT_SOURCE_1 is missing for 56.6% of rows

Latest bureau DAYS_CREDIT = 0; latest previous-application DAYS_DECISION = -1 (0 or below means the record is not from after the application).

Analyst notes (written after reading the output above):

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

Figures: `reports/figures/shap_summary.png`, `shap_applicant_approved.png`,
`shap_applicant_borderline.png`, `shap_applicant_declined.png`.
