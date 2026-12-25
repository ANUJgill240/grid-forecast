# XGBoost and LSTM demand forecasts

All four methods forecast the same 2,880 half-hours in Victoria. Lower MAE is better. The LSTM reads a sequence of 12 feature rows. Each row uses only information available before its target interval.

| Measure | Value |
|---|---:|
| Persistence MAE (MW) | 91.9782 |
| Histogram boosting MAE (MW) | 38.0052 |
| XGBoost MAE (MW) | 40.0963 |
| LSTM MAE (MW) | 23.9432 |

One chronological split and one seed. These are rolling one-step forecasts with newly observed demand, not day-ahead predictions.

Reproduce from the repository root with Python 3.12. Install requirements.txt and experiment-requirements.txt, then run `python experiment.py` in a clean checkout. The original API remains available.
