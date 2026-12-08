# Credit Risk Scoring

Predict the probability that a loan applicant defaults, turn it into an approve/refuse decision by expected profit, and serve it as an API with per-applicant reasons. Data: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (307,511 applicants, 7 tables).

**Results:** pending the first training run on the full data. The full report will be in [`reports/report.md`](reports/report.md).

## What is in here

| Step | Where | What it does |
| --- | --- | --- |
| Features | [`sql/`](sql) | Seven DuckDB SQL files aggregate bureau records, earlier applications, installment payments, POS and credit card balances into one row per applicant |
| Champion model | [`scorecard.py`](src/credit_scoring/scorecard.py), [`woe.py`](src/credit_scoring/woe.py) | Weight of Evidence binning, IV-based feature selection, logistic regression, points table (600 points = 50:1 odds, +20 points doubles the odds) |
| Challenger model | [`gbm.py`](src/credit_scoring/gbm.py) | LightGBM with early stopping; SHAP values from LightGBM's built-in TreeSHAP |
| Decision | [`profit.py`](src/credit_scoring/profit.py) | Cutoff that maximizes realized profit on the validation set, compared with the analytic break-even PD |
| Report | [`report.py`](src/credit_scoring/report.py) | AUC, Gini, KS, Brier, calibration, profit curve, sensitivity to the economics, approval rates by gender |
| API | [`api/main.py`](api/main.py) | FastAPI `/score` returning PD, score, decision and the top risk reasons |
| CI | [`.github/workflows`](.github/workflows) | Tests on a synthetic fixture on every push; training on the real data with a metrics gate |

## Run it

```bash
pip install -r requirements-dev.txt && pip install -e .

# whole pipeline on a 3,000-applicant synthetic fixture (seconds)
python -m credit_scoring.fixture --out data/fixture
python -m credit_scoring.features --raw data/fixture --out data/fixture_features.parquet
python -m credit_scoring.train --features data/fixture_features.parquet --models /tmp/models --reports /tmp/reports
pytest -q

# real data: put the Kaggle CSVs in data/raw, then
python -m credit_scoring.features --raw data/raw --out data/features.parquet
python -m credit_scoring.train --features data/features.parquet

# API
uvicorn api.main:app --reload        # http://127.0.0.1:8000/docs
docker build -t credit-scoring . && docker run -p 8000:8000 credit-scoring
```

All settings (split, scorecard binning, LightGBM parameters, profit assumptions) are in [`config.yaml`](config.yaml).
