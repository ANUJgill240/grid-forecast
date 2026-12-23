from pathlib import Path
import csv
import hashlib
import json
import urllib.request
import zipfile

import numpy as np

out = Path('docs')
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def download(name, url, digest):
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected version of {name}')
    return path

download('power', 'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/fpp2/elecdemand.csv', 'fd707850ff7efc39d5bdea163347a0a509fb81ffca3a18b154e29a70d1e992b3')


from sklearn.ensemble import HistGradientBoostingRegressor

_, y, work, temp = np.loadtxt("power", skiprows=1, delimiter=",").T
t = np.arange(336, len(y))
x = np.column_stack([y[t-1], y[t-2], y[t-48], y[t-336], work[t], t%48, temp[t-1]])
n = 60*48
model = HistGradientBoostingRegressor(random_state=42, early_stopping=False)
model.fit(x[:-n], y[t[:-n]])
pred = model.predict(x[-n:])
actual = y[-n:]
baseline = x[-n:, 0]
metrics = {"Model MAE": round(abs(pred-actual).mean(), 4),
           "Persistence MAE": round(abs(baseline-actual).mean(), 4), "Intervals": n}
options = []
for day in range(60):
    sl = slice(day*48, (day+1)*48)
    peak = actual[sl].argmax()
    options.append([f"Test day {day+1}", f"{actual[sl][peak]:.2f} GW observed peak",
                    f"Forecast at peak {pred[sl][peak]:.2f} GW · Daily MAE {abs(pred[sl]-actual[sl]).mean():.3f} GW"])

assert len(options) >= 2 and all(len(row) == 3 for row in options)
assert all(np.isfinite(float(v)) for v in metrics.values())
payload = dict(metrics=metrics, options=options)
(out / 'results.js').write_text('const results = ' + json.dumps(payload, allow_nan=False, default=float) + ';', encoding='utf8')
print(metrics)
