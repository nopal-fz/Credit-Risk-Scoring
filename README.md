# Credit Risk Scoring

[![tests](https://github.com/nopal-fz/Credit-Risk-Scoring/actions/workflows/tests.yml/badge.svg)](https://github.com/nopal-fz/Credit-Risk-Scoring/actions/workflows/tests.yml)
[![train](https://github.com/nopal-fz/Credit-Risk-Scoring/actions/workflows/train.yml/badge.svg)](https://github.com/nopal-fz/Credit-Risk-Scoring/actions/workflows/train.yml)

Predict the probability that a loan applicant defaults, turn it into an approve/refuse decision by expected profit, and serve it as an API that explains each decision. Data: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk), 307,511 applicants with an 8.1% default rate, spread over 7 tables (2.5 GB of CSV).

## Results

All numbers are on a held-out test set of 61,503 applicants that was used once, for this report. Full report: [`reports/report.md`](reports/report.md).

| | WoE scorecard | LightGBM |
| --- | --- | --- |
| AUC | 0.752 | **0.784** |
| Gini | 0.503 | **0.569** |
| KS | 0.377 | **0.429** |
| Defaults caught in the riskiest 10% | 32.6% | **37.3%** |
| Features used | 19 | 193 |

**Decision.** With a 15% margin on repaid loans and a 60% loss on defaults, approving an applicant pays off while their PD is below 0.20. LightGBM's probabilities are calibrated (every decile within about one percentage point of the observed rate), so that break-even rule can be applied directly:

| Rule | Approval rate | Bad rate among approved | Profit per applicant |
| --- | --- | --- | --- |
| Approve everyone | 100% | 8.1% | 55,807 |
| LightGBM, cutoff picked on validation | 92.4% | 6.0% | 59,665 |
| LightGBM, break-even PD 0.20 | 90.8% | 5.8% | 59,749 (+7.1%) |

The cutoff tuned on the validation set ends up slightly worse on test than the cutoff derived from the economics alone, because a well-calibrated model makes the theory usable and the tuned cutoff carries noise. The report also re-picks the cutoff under nine margin/loss combinations.

![Profit vs approval rate](reports/figures/profit.png)

**Fairness check.** `CODE_GENDER` is not a model input. Men are approved slightly less often (90.2% vs 93.5%), in line with their higher observed default rate (10.2% vs 7.0%); among approved applicants men still default more (7.4% vs 5.3%), so the model is not penalising them beyond their actual risk.

## How it works

```
7 raw CSVs ──DuckDB SQL──▶ 1 row per applicant (196 columns, ~60 s)
                │
                ├─▶ WoE binning ─▶ IV selection ─▶ logistic regression ─▶ points table   (champion)
                └─▶ LightGBM, early stopping on validation AUC ─▶ TreeSHAP reasons        (challenger)
                                │
                     cutoff by expected profit ─▶ FastAPI /score ─▶ Docker
```

| Step | Where | What it does |
| --- | --- | --- |
| Features | [`sql/`](sql) | Seven SQL files aggregate bureau records, monthly bureau status, earlier applications, installment payments, POS and credit card balances. Examples: share of installments paid late in the last year, credit card utilization over the last 6 months, share of earlier applications refused |
| Scorecard | [`woe.py`](src/credit_scoring/woe.py), [`scorecard.py`](src/credit_scoring/scorecard.py) | Quantile bins with a separate missing bin, Weight of Evidence, Information Value ranking, correlation filter, logistic regression. Features whose coefficient comes out with the wrong sign are dropped and the model refit (here: `DAYS_BIRTH`). Output is a points table: 600 points = 50:1 odds, +20 points doubles the odds |
| LightGBM | [`gbm.py`](src/credit_scoring/gbm.py) | Gradient boosting on all 193 features, native handling of categoricals and missing values, per-applicant SHAP values from LightGBM itself |
| Decision | [`profit.py`](src/credit_scoring/profit.py) | Realized-profit curve over approval rates; cutoff chosen on validation and compared with the break-even PD |
| API | [`api/main.py`](api/main.py) | `POST /score` returns PD, score, decision and the top risk reasons; `GET /applicants/{id}` scores bundled sample applicants |
| CI | [`.github/workflows`](.github/workflows) | `tests`: the whole pipeline on a 3,000-applicant synthetic fixture, then a Docker smoke test. `train`: downloads the Kaggle data, trains, fails if test AUC drops below [`thresholds.json`](thresholds.json), and commits the model and report |

Example response from `GET /applicants/{id}` (first two reasons shown; `impact` is the SHAP contribution to the log-odds of default):

```json
{
  "probability_of_default": 0.047,
  "score": 574,
  "decision": "approve",
  "cutoff_pd": 0.2217,
  "risk_reasons": [
    {"feature": "OCCUPATION_TYPE", "label": "Occupation", "value": "Security staff", "impact": 0.2254},
    {"feature": "CREDIT_TO_GOODS", "label": "Loan amount vs goods price", "value": 1.264, "impact": 0.1425}
  ]
}
```

## Limitations

- **No out-of-time validation.** The data has no application date, so the split is random and stratified. In production the model would need to be validated on later applications.
- **Simplified economics.** Margin and loss are fixed shares of the loan amount; loan term, funding cost and partial recoveries are ignored. The sensitivity table shows how the cutoff moves when these change.
- **External scores dominate.** `EXT_SOURCE_1/2/3` are the strongest features in both models, and the dataset does not say what they are.
- **Scorecard bins are not forced to be monotonic**, which a production scorecard usually requires.

## Run it

```bash
pip install -r requirements-dev.txt && pip install -e .

# the whole pipeline on a synthetic fixture (seconds)
python -m credit_scoring.fixture --out data/fixture
python -m credit_scoring.features --raw data/fixture --out data/fixture_features.parquet
python -m credit_scoring.train --features data/fixture_features.parquet --models /tmp/models --reports /tmp/reports
pytest -q

# real data: unzip the Kaggle CSVs into data/raw, then
python -m credit_scoring.features --raw data/raw --out data/features.parquet
python -m credit_scoring.train --features data/features.parquet

# API with the committed model
uvicorn api.main:app --reload        # http://127.0.0.1:8000/docs
docker build -t credit-scoring . && docker run -p 8000:8000 credit-scoring
```

Every setting (split, binning, LightGBM parameters, profit assumptions) is in [`config.yaml`](config.yaml).
