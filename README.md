# Credit Default Risk Model

Predict which loan applicants will default, turn that score into an approve/reject rule that
minimises expected cost, and explain and audit the model honestly.

**TL;DR**

- Tuned LightGBM reaches 5-fold CV ROC-AUC 0.7659 vs 0.7517 for logistic regression. On the final
  holdout, scored once, ROC-AUC is 0.7699 (95% CI 0.7630 to 0.7764).
- With an assumed 5:1 cost ratio, the approval threshold 0.170 approves 88.7% of applicants. The
  default rate among approved falls from 8.07% to 5.55%, and expected cost is 18.9% lower than the
  better simple policy.
- Gender and age are model inputs with measured approval-rate gaps, not corrected (see Subgroups and
  Limitations).

Every number below comes from a real run of the code in this repo (see `reports/results.md`).
The final 20% holdout was scored **exactly once**.

## Problem

A lender must decide for each applicant whether to approve a loan. About 8% of applicants default,
so we need (1) a good ranking of risk, (2) probabilities that can be trusted, and (3) a cut-off that
reflects the fact that approving a defaulter costs more than rejecting a good customer.

## Data

[Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk/data).
Three files go into `data/raw/` (git-ignored, not committed): `application_train.csv`,
`bureau.csv`, `previous_application.csv`.

- 307,511 applicants, 8.07% defaulted (target column `TARGET`).
- Stratified 80/20 split (seed 42): 246,008 training rows, 61,503 holdout rows, both 8.07% default.
- Findings from the EDA (`notebooks/01_eda.ipynb`): 41 of 122 columns are more than 50% missing;
  `DAYS_EMPLOYED = 365243` is a placeholder (mostly pensioners, 17.9% of rows); the side tables have
  many rows per applicant, so they are aggregated before joining.

## Approach

| Step | What | Code |
|---|---|---|
| Features | 4 ratios (credit/income, annuity/income, credit/goods price, employed/age), placeholder fix with a flag, bureau and previous-application aggregates per applicant (137 model features) | `src/features.py` |
| Models | One sklearn Pipeline per model. A: logistic regression (median impute, scale, one-hot). B: LightGBM defaults. C: LightGBM tuned with Optuna (30 trials, inside CV) | `src/pipeline.py`, `src/train.py` |
| Validation | 5-fold stratified CV on the training part only, same folds for every model, fixed seed | `src/train.py` |
| Calibration | Platt and isotonic, fitted on out-of-fold scores of training folds only | `src/calibration.py` |
| Explainability | SHAP, single-applicant explanations, leakage screen | `src/explain.py` |
| Decision | Cost-based threshold chosen on training out-of-fold predictions, applied once to the holdout | `src/decision.py` |

No leakage: imputers, scalers and encoders live inside Pipelines and are fitted on training folds
only (a unit test checks the imputer median comes from the training rows). Features never use
`TARGET` (a unit test flips every target value and checks the features do not change). The holdout
loader is guarded so a second scoring run is refused.

## Results

### Model comparison (5-fold CV on training data, mean +/- std)

| Model | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| A: Logistic regression | 0.7517 +/- 0.0028 | 0.2302 +/- 0.0060 | 0.3753 +/- 0.0078 |
| B: LightGBM (defaults) | 0.7633 +/- 0.0016 | 0.2501 +/- 0.0051 | 0.3932 +/- 0.0067 |
| C: LightGBM (tuned) | 0.7659 +/- 0.0015 | 0.2541 +/- 0.0057 | 0.3970 +/- 0.0056 |

C's parameters were chosen on the same folds, so its CV score is slightly optimistic; the holdout is
the honest estimate.

### Final holdout test (scored once, model C, raw probabilities)

| Metric | Holdout |
|---|---|
| ROC-AUC | 0.7699 (95% bootstrap CI 0.7630 to 0.7764) |
| PR-AUC | 0.2654 (default rate is 0.0807) |
| KS | 0.4009 |
| Brier score | 0.06680 |
| Expected calibration error | 0.00238 |

### Calibration

Calibration did **not** help: the raw tuned model was already well calibrated.

| Version | Brier (lower is better) | ECE |
|---|---|---|
| raw | 0.06731 | 0.00360 |
| Platt | 0.06731 | 0.00356 |
| isotonic | 0.06734 | 0.00289 |

![Reliability curve](reports/figures/calibration.png)

### What drives the model (SHAP)

The three external credit scores (`EXT_SOURCE_1/2/3`) dominate, followed by credit/goods price ratio,
gender, outside debt and education. No feature looks like leakage (the best single feature alone has
AUC 0.653). Gender and age are sensitive attributes and are a concern (see limitations).

![SHAP summary](reports/figures/shap_summary.png)

Single-applicant explanations (approved, borderline, declined) are in
`reports/figures/shap_applicant_*.png` and `notebooks/03_explain_and_decision.ipynb`.

### Decision: cost-based threshold

**Assumption (not a measured fact):** approving a defaulter costs 5x a lost good customer. Approve if
predicted risk is below **0.170** (chosen on training out-of-fold predictions; theory for calibrated
probabilities is 1/6 = 0.167).

| Policy on the holdout | Approval rate | Default rate among approved | Expected cost per applicant |
|---|---|---|---|
| Approve everyone | 100% | 8.07% | 0.4036 |
| Reject everyone | 0% | n/a | 0.9193 |
| **Model, threshold 0.170** | **88.7%** | **5.55%** | **0.3275** (18.9% lower than the better simple policy) |

![Expected cost vs threshold](reports/figures/cost_vs_threshold.png)
![Approval rate vs default rate](reports/figures/approval_vs_default.png)

The result depends strongly on the cost ratio: at 2:1 the policy approves 97.8%, at 10:1 it approves
68.7% (see `reports/results.md`).

### Subgroups (holdout, at threshold 0.170)

| Group | n | Default rate | AUC | Approval rate | Default rate among approved |
|---|---|---|---|---|---|
| Female | 40,561 | 0.070 | 0.761 | 0.915 | 0.052 |
| Male | 20,940 | 0.102 | 0.772 | 0.833 | 0.063 |
| Age up to 30 | 8,866 | 0.113 | 0.747 | 0.789 | 0.072 |
| Age 30-40 | 16,490 | 0.096 | 0.778 | 0.848 | 0.062 |
| Age 40-50 | 15,282 | 0.076 | 0.767 | 0.899 | 0.052 |
| Age 50-60 | 13,610 | 0.064 | 0.756 | 0.941 | 0.049 |
| Age 60+ | 7,255 | 0.050 | 0.726 | 0.972 | 0.043 |

(2 applicants have gender "XNA"; too few to analyse.) Gaps are measured, not corrected.

## Limitations

- The 5:1 cost ratio is an assumption, and every loan is treated as the same size.
- **Selection bias:** the data only has accepted applicants with known outcomes. How the model
  performs on people who would have been rejected is unknown.
- Random split, not out-of-time: no evidence about behaviour under economic change or drift.
- Gender and age are model inputs and approval rates differ across groups. No fairness mitigation was
  applied, and this is not a legal or compliance review.
- The `EXT_SOURCE` scores are third-party and undocumented here; their availability at decision time
  must be confirmed. Missing values carry signal, which is hard to explain to a rejected applicant.
- SHAP explains the model, not causes. One holdout gives one estimate (see the confidence interval).

## How to reproduce

Tested with Python 3.12.6. Put the three Kaggle files in `data/raw/`, then:

```bash
pip install -r requirements.txt
python -m src.data
python -m src.train && python -m src.calibration && python -m src.explain && python -m src.decision
```

`src.train` takes about 25 minutes (30 Optuna trials x 5 folds). Run `pytest` and `ruff check .` to
verify the code. To score the holdout again you must delete `data/processed/holdout_predictions.csv`
on purpose; otherwise `src.decision` re-uses the saved predictions.

## Demo: Streamlit what-if page

A small loan-decision desk. Change an applicant's inputs (external scores, income, loan, employment,
credit history) and watch the verdict (approve, borderline or decline), a risk ruler that shows the
predicted default risk against the approval limit, and a waterfall of what moved the score in
percentage points. A slider sets the cost ratio and moves the approval limit. The waterfall is
approximate: it converts SHAP values to probability one driver at a time, so effects depend on order.

> TODO screenshot: verdict and risk ruler (save as `reports/figures/demo_verdict.png`, then embed here).
>
> TODO screenshot: waterfall of what moved the score (save as `reports/figures/demo_waterfall.png`, then embed here).

```bash
python -m src.app_defaults          # once: typical values, plus example applicants from real training rows
streamlit run app/streamlit_app.py  # opens http://localhost:8501
```

It needs the files created by the pipeline (`data/processed/final_model.joblib` and others), which are
git-ignored, so it runs locally after the reproduce steps. The three example buttons use real training
rows that are never committed. Gender and age are model inputs and sit in a collapsed, dashed
"Sensitive inputs" group; they are shown only to expose model behaviour. Set `CREDIT_RISK_REPO_URL`
(or add a git remote) and the footer links to the repository. Demo only, not a lending tool.

## Repository layout

```
src/        data, features, pipeline, train, calibration, evaluate, explain, decision, app_defaults
app/        streamlit_app.py (what-if demo)
tests/      unit tests (splits, features, no-leakage checks, metrics, SHAP, decision, holdout guard)
notebooks/  01_eda, 02_modeling, 03_explain_and_decision
reports/    results.md (all numbers), model_card.md, figures/
```

See [reports/model_card.md](reports/model_card.md) for intended use and what the model must not be used for.
