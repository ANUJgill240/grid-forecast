# Grid forecast

[![ML checks](https://github.com/ANUJgill240/grid-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/grid-forecast/actions/workflows/tests.yml)

**Can a half-hour forecast beat the last observed demand?**

[Explore results](https://anujgill240.github.io/grid-forecast/) · [Training code](train.py) · [Validation checks](check.py)

Use the Victoria electricity demand series from fpp2. Predict each next interval with lagged demand, time of day and workday status. Reserve the last 60 days for rolling one-step evaluation. Compare mean absolute error in GW.

## Results

| Measure | Result |
| --- | ---: |
| Model MAE | 0.038 |
| Persistence MAE | 0.092 |
| Intervals | 2880 |



## Limits

Earlier actuals are available for every forecast. The reported error does not describe a full day forecast made in advance.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

## Data and attribution

- [power](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/fpp2/elecdemand.csv)


Anuj · Developed with assistance from OpenAI Codex.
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
