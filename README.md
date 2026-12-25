# Forecasting the next half hour of electricity demand

I tried to beat a simple forecast for Victoria. What if demand stays exactly where it is?

[Look at the 60 test days](https://anujgill240.github.io/grid-forecast/) · [Training code](train.py) · [API tests](test_api.py)

If I used the most recent reading as the next forecast, I was off by **92 MW** on average. A gradient boosting model brought that down to **38 MW** across 2,880 half-hour intervals.

## Take a look at day 58

Demand peaked at 4.48 GW. The forecast for that interval was 4.52 GW, just 40 MW away. Yet day 58 had the highest daily mean absolute error in the demo, **68 MW**. Judging the model by that one peak would give a pretty generous impression of the whole day.

I held out the final 60 days of the fpp2 electricity demand series. The model uses recent readings, the same slot yesterday and last week, the previous temperature, the time slot and whether it’s a workday.

Each prediction gets the latest actual reading. If I had to forecast all of tomorrow before midnight, I’d need to run a different test.

[![ML checks](https://github.com/ANUJgill240/grid-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/grid-forecast/actions/workflows/tests.yml)

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

## Local inference

Supply GW at lags 1, 2, 48 and 336, target workday flag and zero-based half-hour slot, and temperature in Celsius at lag 1. The monitor checks training ranges.

Use a trusted checkout. Joblib models can execute Python when loaded. Only use the supplied artifact from a source you trust or regenerate it with train.py. Install requirements as above. Retraining is optional.

```sh
python -m unittest -v test_api
python -m uvicorn api:app --host 127.0.0.1 --port 8102
```

Open [Swagger UI](http://127.0.0.1:8102/docs) and try POST /predict with [sample.json](sample.json). The GitHub Pages site is a separate static explorer.

## Monitoring

GET /health reports readiness. GET /metrics reports status counts, p95 latency over the last 500 requests and a warning rate over the last 100 successful predictions. An alert appears at 20% warnings with at least 20 predictions. These are demonstration thresholds. Counters are per process and reset on restart. No request bodies are stored by the monitor. Input warnings cannot establish accuracy loss without outcome labels.

GitHub Actions validates the saved evaluation results, API responses, rejection handling and alert threshold on pushes and pull requests.

## Data and attribution

- [Victoria electricity demand (CSV)](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/fpp2/elecdemand.csv)


Anuj · Developed with assistance from OpenAI Codex.

## Further analysis

[XGBoost and LSTM demand forecasts](EXPERIMENT.md) · [Reproduce the experiment](experiment.py)
