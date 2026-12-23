"""Loopback inference with bounded, in-memory monitoring."""
import json
import time
from collections import Counter, deque
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
sample = json.loads((ROOT / "sample.json").read_text())
app = FastAPI(title="grid-forecast", version="1.0")
bundle = joblib.load(ROOT / "model.joblib")
lock = Lock()
counts = Counter()
latencies = deque(maxlen=500)
flags = deque(maxlen=100)


def outside(row, bounds):
    return bool(np.any((row < bounds[0]) | (row > bounds[1])))


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True,
                              json_schema_extra={"examples": [sample]})
    last: float = Field(ge=0)
    previous: float = Field(ge=0)
    yesterday: float = Field(ge=0)
    last_week: float = Field(ge=0)
    workday: int = Field(ge=0, le=1)
    slot: int = Field(ge=0, le=47)
    temperature: float


def infer(item):
    model, bounds = bundle
    row = np.array(list(item.model_dump().values()))
    return {"demand_gw": float(model.predict([row])[0])}, outside(row, bounds)


@app.middleware("http")
async def monitor(request, call_next):
    if request.url.path != "/predict":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        with lock:
            counts[str(status)] += 1
            latencies.append((time.perf_counter()-start)*1000)


@app.get("/health")
def health():
    return {"status": "ready", "project": app.title}


@app.get("/metrics")
def metrics():
    with lock:
        rate = sum(flags)/max(len(flags), 1)
        return {"requests": sum(counts.values()), "status_codes": dict(counts),
                "p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0,
                "window": len(flags), "warning_rate": rate,
                "alert": len(flags) >= 20 and rate >= .2}


@app.post("/predict")
def predict(item: Input):
    result, flag = infer(item)
    with lock:
        flags.append(bool(flag))
    return {**result, "warning": bool(flag)}
