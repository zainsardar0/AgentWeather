"""Phase 4 Step 3 - SARIMAX model, scored vs the baseline.
Run: python src/train_sarimax.py
Success = prints SARIMAX PASS with MAE / RMSE / R2 per target.

What is SARIMAX? A classic time-series model. In simple words
it learns three things from the series itself: how much today
depends on recent hours (AR), how much it depends on recent
forecast errors (MA), and the daily seasonal pattern (S, with
a 24-hour season). The X means external inputs - we use none
here, so this is really SARIMA, kept under the SARIMAX name
from the project plan.

How forecasting works here - rolling 24h blocks:
Fit once on the train period (first 80%). Then forecast the
next 24 hours, reveal the real values for that day, update
the model's state with them (without refitting), forecast
the next 24 hours, and so on through the test period.
That is how a real daily forecast system works, and it uses
only information available at each forecast time - no leakage.
Same test hours as baseline.py, so scores compare directly.

Order: SARIMAX(1,0,1)(1,0,1,24) - one AR term, one MA term,
one seasonal AR and MA term at 24 hours, no differencing.
Predictions for wind / rain / UV / AQI are clipped at 0,
humidity is clipped to 0-100, because negative rain or
humidity above 100% cannot happen in real life.
"""
import json
import math
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

RAW_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather_backfill.jsonl"
TARGETS = ["temperature_c", "humidity_pct", "wind_speed_ms",
           "rain_1h_mm", "uv_index", "aqi"]
TEST_FRACTION = 0.20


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
    return pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)


def scores(actual, predicted):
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


def clip(target, values):
    if target == "humidity_pct":
        return [min(100.0, max(0.0, v)) for v in values]
    if target in ("wind_speed_ms", "rain_1h_mm", "uv_index", "aqi"):
        return [max(0.0, v) for v in values]
    return values


def forecast_target(series, split):
    train = series.iloc[:split].astype(float)
    test = series.iloc[split:].astype(float)
    model = SARIMAX(train, order=(1, 0, 1),
                    seasonal_order=(1, 0, 1, 24),
                    enforce_stationarity=False,
                    enforce_invertibility=False)
    current = model.fit(disp=False, maxiter=50)
    predicted = []
    for start in range(0, len(test), 24):
        block = test.iloc[start:start + 24]
        forecast = current.get_forecast(steps=len(block)).predicted_mean
        predicted.extend(forecast.tolist())
        # Reveal the real day, update state, do not refit parameters.
        current = current.append(block, refit=False)
    return test, predicted


def main():
    df = load()
    if df is None:
        print("\nResult: SARIMAX FAIL - no data trained")
        return False

    split = int(len(df) * (1 - TEST_FRACTION))
    print(f"Records: {len(df)} hourly, Sep 1-Dec 8 backfill")
    print(f"Train: first {split} hours, Test: last {len(df) - split} hours "
          f"(same test hours as baseline.py)")
    print("Rolling forecast: predict 24h, reveal real day, repeat\n")
    print(f"{'Target':<16} {'MAE':>8} {'RMSE':>8} {'R2':>8}")

    for target in TARGETS:
        test, predicted = forecast_target(df[target], split)
        predicted = clip(target, predicted)
        n, mae, rmse, r2 = scores(test, predicted)
        print(f"{target:<16} {mae:8.2f} {rmse:8.2f} {r2:8.3f}  (n={n})")

    print("\nResult: SARIMAX PASS - SARIMAX scored on test hours")
    return True


if __name__ == "__main__":
    main()
