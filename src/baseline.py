"""Phase 4 Step 1 - Naive 24h-ago baseline, scored honestly.
Run: python src/baseline.py
Success = prints BASELINE PASS with MAE / RMSE / R2 per target.

What is a baseline? A very simple forecast that every smarter
model must beat. Ours: forecast for hour t = value at t-24h.
Example: tomorrow 2pm temperature = today 2pm temperature.

Targets (the 6 things AgentWeather must forecast 24h ahead):
temperature, humidity, wind, precipitation (rain mm),
UV Index, and AQI.

Data: data/raw/weather_backfill.jsonl only (Sep 1-Dec 8,
2,376 continuous hourly records). The 1 live record is left
out here because its timestamp (11:03) is not on the hour,
so it would break the clean hourly series.

Time-based split - no shuffling:
First 80% of time = train period, last 20% = test period.
We only score the baseline on the test period, so later
models are compared on exactly the same test hours.
Shuffling would leak the future into training, so we never do it.

Metrics, in simple words:
- MAE: average error size. Lower is better.
- RMSE: like MAE, but big errors count extra. Lower is better.
- R2: 1.0 is perfect, 0 means no better than guessing the
  average, negative means worse than guessing the average.
  Higher is better.
"""
import json
import math
from pathlib import Path

import pandas as pd

RAW_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather_backfill.jsonl"
TARGETS = ["temperature_c", "humidity_pct", "wind_speed_ms",
           "rain_1h_mm", "uv_index", "aqi"]
TEST_FRACTION = 0.20
LAG_HOURS = 24


def load():
    if not RAW_FILE.exists():
        print("FAIL: no backfill file yet:", RAW_FILE)
        print("Run python src/backfill.py first.")
        return None
    rows = []
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ow = r.get("openweather", {}) or {}
            aq = r.get("aqicn", {}) or {}
            rows.append({
                "time_utc": pd.to_datetime(r.get("fetched_at_utc")),
                "temperature_c": ow.get("temperature_c"),
                "humidity_pct": ow.get("humidity_pct"),
                "wind_speed_ms": ow.get("wind_speed_ms"),
                "rain_1h_mm": ow.get("rain_1h_mm"),
                "uv_index": ow.get("uv_index"),
                "aqi": aq.get("aqi"),
            })
    if not rows:
        print("FAIL: backfill file is empty:", RAW_FILE)
        return None
    df = pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)
    return df


def scores(actual, predicted):
    """MAE, RMSE, R2 for one target. Rows with nulls are skipped."""
    pairs = [(a, p) for a, p in zip(actual, predicted)
             if pd.notna(a) and pd.notna(p)]
    n = len(pairs)
    mae = sum(abs(a - p) for a, p in pairs) / n
    rmse = math.sqrt(sum((a - p) ** 2 for a, p in pairs) / n)
    mean_actual = sum(a for a, _ in pairs) / n
    ss_tot = sum((a - mean_actual) ** 2 for a, _ in pairs)
    ss_res = sum((a - p) ** 2 for a, p in pairs)
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return n, mae, rmse, r2


def main():
    df = load()
    if df is None:
        print("\nResult: BASELINE FAIL - no data scored")
        return False

    split = int(len(df) * (1 - TEST_FRACTION))
    test = df.iloc[split:].copy()
    print(f"Records: {len(df)} hourly, Sep 1-Dec 8 backfill")
    print(f"Train period: first {split} hours (not scored here)")
    print(f"Test period: last {len(test)} hours, "
          f"{test['time_utc'].iloc[0]} to {test['time_utc'].iloc[-1]} UTC")
    print(f"Baseline rule: forecast(t) = value(t-{LAG_HOURS}h)\n")

    print(f"{'Target':<16} {'MAE':>8} {'RMSE':>8} {'R2':>8}")
    for target in TARGETS:
        predicted = df[target].shift(LAG_HOURS).iloc[split:]
        n, mae, rmse, r2 = scores(test[target], predicted)
        print(f"{target:<16} {mae:8.2f} {rmse:8.2f} {r2:8.3f}  (n={n})")

    print("\nResult: BASELINE PASS - naive 24h-ago baseline scored")
    return True


if __name__ == "__main__":
    main()
