# Model card: credit default risk model

## Summary
A LightGBM classifier that estimates the probability that a Home Credit loan applicant will default,
plus a cost-based approve/reject threshold. Built as a portfolio / learning project, **not** a
production credit system.

## Intended use
- Demonstrating an end-to-end, leakage-aware credit-risk workflow: features, validation, calibration,
  explainability, a cost-based decision rule and a subgroup audit.
- Ranking applicants by risk and studying the trade-off between approval rate and default rate.

## Data
- Home Credit Default Risk (Kaggle): `application_train`, `bureau`, `previous_application`.
- 307,511 applicants; 8.07% default. Stratified 80/20 split with seed 42: 246,008 for training and
  validation, 61,503 holdout used once at the end.
- 137 features: application fields, 4 ratios, bureau and previous-application aggregates.
- Not committed to the repo (Kaggle terms). Contains gender and age.

## Model
Tuned LightGBM (300 trees, 30 Optuna trials inside 5-fold CV), categories ordinal-coded, raw
(uncalibrated) probabilities. Baselines: logistic regression and default-parameter LightGBM.

## Metrics
| | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| 5-fold CV on train (mean +/- std) | 0.7659 +/- 0.0015 | 0.2541 +/- 0.0057 | 0.3970 +/- 0.0056 |
| Holdout (scored once) | 0.7699 (95% CI 0.7630 to 0.7764) | 0.2654 | 0.4009 |

Holdout Brier score 0.06680, expected calibration error 0.00238 (well calibrated; Platt and isotonic
calibration gave no consistent improvement).

Decision rule (assuming a missed default costs 5x a lost good customer): approve if predicted risk
is below 0.170. On the holdout this approves 88.7% with a 5.55% default rate among approved, and an
expected cost per applicant of 0.3275 vs 0.4036 for approving everyone.

Subgroups (holdout): approval rate is 91.5% for women and 83.3% for men; 78.9% for applicants up to
30 and 97.2% for those over 60. AUC ranges from 0.726 (age 60+) to 0.778 (age 30-40).
Gender (CODE_GENDER) and age (DAYS_BIRTH, plus the age-derived EMPLOYED_AGE_RATIO) are model inputs.
The approval-rate gaps are 8.2 percentage points between women and men (91.5% vs 83.3%) and 18.4
points between applicants over 60 and up to 30 (97.2% vs 78.9%). They are measured, not corrected.

## Risks and known weaknesses
- **Fairness:** gender and age are inputs (gender ranks 5th in importance). Approval rates differ
  across groups; no mitigation was applied. Using gender or age in real credit decisions may be
  illegal in many jurisdictions.
- **Selection bias:** trained only on accepted applicants; performance on rejected applicants is unknown.
- **No out-of-time test:** a random split gives no evidence about drift or economic change.
- **Opaque inputs:** `EXT_SOURCE_1/2/3` are the strongest features and are third-party scores of
  unknown construction; availability at decision time is unverified.
- **Cost assumption:** the 5:1 ratio is a parameter, not measured; results change a lot with it
  (2:1 approves 97.8%, 10:1 approves 68.7%).
- **Explainability:** missing values carry signal, and the age effect is non-monotone; SHAP
  describes the model, not causes.
- **Uncertainty:** one holdout of 61,503 applicants; see the confidence interval.

## What this model should NOT be used for
- Real lending, pricing or credit-limit decisions about actual people.
- Any decision that uses gender, age or other protected characteristics, or that needs legal or
  regulatory approval, adverse-action reasons or a fairness review.
- Populations, countries or time periods different from the Home Credit data it was trained on.
- Automated decisions without human review, or as the only evidence for rejecting someone.

## Reproducibility
Fixed seed 42, pinned `requirements.txt`, unit tests for leakage and the one-touch holdout guard.
See the README for the three commands.
