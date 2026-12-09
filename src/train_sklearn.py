"""Phase 4 Step 2 - scikit-learn model, scored vs the baseline.
Run: python src/train_sklearn.py
Success = prints SKLEARN PASS with MAE / RMSE / R2 per target.

Model: RandomForestRegressor, one model per target (6 targets).
A random forest is many decision trees voting together - it
learns patterns like "AQI is worse in the evening in November"
without us writing those rules by hand.

No leakage rule - this is the important part:
We forecast 24 hours ahead, so for target hour t the model may
only use information from t-24h and earlier, plus the calendar
(hour / day / month of t, which we know in advance).
Using t-1h would be cheating - that is a 1-hour forecast,
not a 24-hour forecast, and it would not compare fairly
with the baseline.

Features per target:
- target value 24h ago, 48h ago, and 168h ago (1 week)
- mean of the target over the 24h ending 24h ago
- the other main numbers 24h ago (temperature, humidity,
  wind, rain, UV, AQI)
- hour, day_of_week, month of the target hour (Lahore time)

Split: same as baseline.py - first 80% train, last 20% test,
no shuffling. Same test hours, so scores compare directly.
"""
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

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


def build_features(df, target):
    """Features for forecasting `target` 24h ahead. See module docstring."""
    local = df["time_utc"].dt.tz_convert("Asia/Karachi")
    x = pd.DataFrame(index=df.index)
    x["lag24"] = df[target].shift(24)
    x["lag48"] = df[target].shift(48)
    x["lag168"] = df[target].shift(168)
    x["mean24_lag24"] = df[target].shift(24).rolling(24).mean()
    for col in TARGETS:
        x[f"{col}_lag24"] = df[col].shift(24)
    x["hour"] = local.dt.hour
    x["day_of_week"] = local.dt.dayofweek
    x["month"] = local.dt.month
    return x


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


def main():
    df = load()
    if df is None:
        print("\nResult: SKLEARN FAIL - no data trained")
        return False

    split = int(len(df) * (1 - TEST_FRACTION))
    print(f"Records: {len(df)} hourly, Sep 1-Dec 8 backfill")
    print(f"Train: first {split} hours, Test: last {len(df) - split} hours "
          f"(same test hours as baseline.py)\n")
    print(f"{'Target':<16} {'MAE':>8} {'RMSE':>8} {'R2':>8}")

    for target in TARGETS:
        x = build_features(df, target)
        y = df[target]
        train_mask = x.index < split
        test_mask = x.index >= split
        # Drop rows where lag features are not available yet (first week).
        train_ok = train_mask & x.notna().all(axis=1) & y.notna()
        test_ok = test_mask & x.notna().all(axis=1) & y.notna()
        model = RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1)
        model.fit(x[train_ok], y[train_ok])
        predicted = model.predict(x[test_ok])
        n, mae, rmse, r2 = scores(y[test_ok], predicted)
        print(f"{target:<16} {mae:8.2f} {rmse:8.2f} {r2:8.3f}  (n={n})")

    print("\nResult: SKLEARN PASS - RandomForest scored on test hours")
    return True


if __name__ == "__main__":
    main()
