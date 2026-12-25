from pathlib import Path
import numpy as np

report = []
def result(label, number):
    assert np.isfinite(number)
    report.append(f"| {label} | {number:.4f} |")


import torch
from torch import nn
from xgboost import XGBRegressor
from train import x, y, t, n, actual, pred, baseline

torch.manual_seed(42)
torch.set_num_threads(2)
target = y[t]
tree = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=.08,
                    n_jobs=2, random_state=42).fit(x[:-n], target[:-n])
# Normalize from the training period alone. Each sequence ends at the forecast origin.
z = (x - x[:-n].mean(0)) / x[:-n].std(0)
seq = torch.tensor(z, dtype=torch.float32).unfold(0, 12, 1).transpose(1, 2)
center, scale = target[:-n].mean(), target[:-n].std()
truth = torch.tensor((target[11:]-center)/scale, dtype=torch.float32)
lstm = nn.LSTM(x.shape[1], 32, batch_first=True)
head = nn.Linear(32, 1)
def forecast(batch):
    return head(lstm(batch)[0][:, -1]).flatten()
opt = torch.optim.Adam([*lstm.parameters(), *head.parameters()], lr=.005)
for epoch in range(10):
    for ids in torch.randperm(len(seq)-n).split(128):
        loss = nn.functional.mse_loss(forecast(seq[ids]), truth[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    recurrent = forecast(seq[-n:]).numpy()*scale + center
for label, values in [("Persistence", baseline), ("Histogram boosting", pred),
                      ("XGBoost", tree.predict(x[-n:])), ("LSTM", recurrent)]:
    assert len(values) == len(actual) == 2880
    result(label+" MAE (MW)", np.mean(abs(values-actual))*1000)
description = "All four methods forecast the same 2,880 half-hours in Victoria. Lower MAE is better. The LSTM reads a sequence of 12 feature rows. Each row uses only information available before its target interval."
limits = "One chronological split and one seed. These are rolling one-step forecasts with newly observed demand, not day-ahead predictions."

assert len(report) >= 2
Path("EXPERIMENT.md").write_text(
    "# XGBoost and LSTM demand forecasts\n\n" + description + "\n\n| Measure | Value |\n|---|---:|\n" +
    "\n".join(report) + "\n\n" + limits +
    "\n\nReproduce from the repository root with Python 3.12. Install requirements.txt and experiment-requirements.txt, then run `python experiment.py` in a clean checkout. The original API remains available.\n", encoding="utf8")
