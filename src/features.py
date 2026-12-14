"""Feature pipeline: raw records -> clean features -> Hopsworks.
Run: python src/features.py
Success = prints FEATURES PASS and inserts N rows into Hopsworks.

Phase 3 Step 3 update: reads BOTH raw files and merges them -
data/raw/weather_backfill.jsonl (3 months, Sep-Nov 2026) and
data/raw/weather_raw.jsonl (live records from ingest.py).
Duplicate timestamps are dropped, keeping the last one.
Expected now: 2,496 backfill (Sep 1-Dec 13) + 1 live = 2,497 rows.
Time features (hour / day_of_week / month) use Lahore time
(Asia/Karachi), not UTC, so hour 14 means 2pm in Lahore.
temp_change_1h is only set when the previous record is
exactly 1 hour before - across a gap it stays null.

What is a feature? A feature is one clean number the model will
use later, made from a raw record. Example: hour (0-23) is a feature
made from the fetch time; temp_change_1h is a feature made from
today's temperature minus the previous record's temperature.

Imputation - what we do when a value is missing (documented, no guessing):
- rain / snow: 0.0 when the API reports none (already set in ingest.py).
- temperature, humidity, wind, pressure: take the previous record's
  value (forward-fill). If there is no previous record, keep null.
- pollutants (pm10, o3, no2, so2, co): keep null when missing.
  We do not invent a pollutant value.
- uv_index: null in live records, because OpenWeather 2.5/weather
  does not return it. Backfilled records do have a real uv_index.

Derived features (need history, so they are null / partial at first):
- temp_change_1h: temperature now minus temperature in the previous
  record. Null for the very first record (no previous record).
- temp_rolling_3h, humidity_rolling_3h, aqi_rolling_3h: average of
  the last up to 3 records, including this one. With 1 record, the
  average is just that record's own value.

Feature group in Hopsworks:
- name: lahore_weather_features, version 1
- primary_key: ["city", "fetched_at"] - one row per city per hour
- event_time: fetched_at
- online_enabled: False - offline store only for now, enough for training.
"""
import json
from pathlib import Path

import pandas as pd

import hopsworks

from config import (
    HOPSWORKS_API_KEY, HOPSWORKS_PROJECT,
    HOPSWORKS_HOST, HOPSWORKS_PORT,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_FILES = [RAW_DIR / "weather_backfill.jsonl",
             RAW_DIR / "weather_raw.jsonl"]
FEATURE_GROUP_NAME = "lahore_weather_features"
FEATURE_GROUP_VERSION = 1


def load_raw():
    """Read both raw files into one flat DataFrame, sorted by time."""
    rows = []
    for raw_file in RAW_FILES:
        if not raw_file.exists():
            print("Note: skipping missing file:", raw_file.name)
            continue
        count_before = len(rows)
        with open(raw_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                ow = r.get("openweather", {}) or {}
                aq = r.get("aqicn", {}) or {}
                rows.append({
                    "city": r.get("city", "Lahore"),
                    "fetched_at": pd.to_datetime(r.get("fetched_at_utc")),
                    "temperature_c": ow.get("temperature_c"),
                    "feels_like_c": ow.get("feels_like_c"),
                    "humidity_pct": ow.get("humidity_pct"),
                    "pressure_hpa": ow.get("pressure_hpa"),
                    "wind_speed_ms": ow.get("wind_speed_ms"),
                    "wind_deg": ow.get("wind_deg"),
                    "clouds_pct": ow.get("clouds_pct"),
                    "rain_1h_mm": ow.get("rain_1h_mm", 0.0),
                    "snow_1h_mm": ow.get("snow_1h_mm", 0.0),
                    "visibility_m": ow.get("visibility_m"),
                    "uv_index": ow.get("uv_index"),
                    "aqi": aq.get("aqi"),
                    "pm25": aq.get("pm25"),
                    "pm10": aq.get("pm10"),
                    "o3": aq.get("o3"),
                    "no2": aq.get("no2"),
                    "so2": aq.get("so2"),
                    "co": aq.get("co"),
                })
        print(f"{raw_file.name}: {len(rows) - count_before} record(s)")
    if not rows:
        print("FAIL: no raw records found in", RAW_DIR)
        print("Run python src/backfill.py and/or python src/ingest.py first.")
        return None
    df = pd.DataFrame(rows).sort_values("fetched_at").reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=["city", "fetched_at"],
                            keep="last").reset_index(drop=True)
    if len(df) < before:
        print(f"Dropped {before - len(df)} duplicate timestamp(s)")
    return df


def build_features(df):
    """Add time features, impute, and add derived features."""
    # Time features in Lahore time - hour, day of week (0=Monday), month.
    local = df["fetched_at"].dt.tz_convert("Asia/Karachi")
    df["hour"] = local.dt.hour.astype("int64")
    df["day_of_week"] = local.dt.dayofweek.astype("int64")
    df["month"] = local.dt.month.astype("int64")

    # Imputation: forward-fill weather numbers from the previous record.
    # Pollutants and uv_index are NOT filled - they stay null if missing.
    weather_cols = ["temperature_c", "feels_like_c", "humidity_pct",
                    "pressure_hpa", "wind_speed_ms", "wind_deg",
                    "clouds_pct", "visibility_m"]
    df[weather_cols] = df[weather_cols].ffill()

    # Derived features. temp_change_1h only when the previous
    # record is exactly 1 hour before, else null (a gap is not 1 hour).
    gap_h = df["fetched_at"].diff().dt.total_seconds() / 3600
    df["temp_change_1h"] = df["temperature_c"].diff().where(gap_h == 1)
    df["temp_rolling_3h"] = df["temperature_c"].rolling(3, min_periods=1).mean()
    df["humidity_rolling_3h"] = df["humidity_pct"].rolling(3, min_periods=1).mean()
    df["aqi_rolling_3h"] = df["aqi"].rolling(3, min_periods=1).mean()

    # Hopsworks needs a real type for every column. A column that is
    # null in every row so far (uv_index, pm10, o3, ...) has no type
    # of its own, so Hopsworks rejects it with "dtype 'null' not
    # supported". Cast every number column to float, so a null is
    # still a float null, not a typeless null.
    float_cols = ["temperature_c", "feels_like_c", "humidity_pct",
                  "pressure_hpa", "wind_speed_ms", "wind_deg",
                  "clouds_pct", "rain_1h_mm", "snow_1h_mm",
                  "visibility_m", "uv_index", "aqi", "pm25", "pm10",
                  "o3", "no2", "so2", "co", "temp_change_1h",
                  "temp_rolling_3h", "humidity_rolling_3h",
                  "aqi_rolling_3h"]
    for col in float_cols:
        df[col] = df[col].astype("Float64")
    return df


def main():
    df = load_raw()
    if df is None:
        print("\nResult: FEATURES FAIL - no features saved")
        return False
    df = build_features(df)
    print(f"Loaded {len(df)} raw record(s), built {len(df.columns)} features each")

    # Log in to Hopsworks (same login as test_hopsworks.py).
    try:
        project = hopsworks.login(
            host=HOPSWORKS_HOST, port=HOPSWORKS_PORT,
            api_key_value=HOPSWORKS_API_KEY,
        )
    except TypeError:
        project = hopsworks.login()
    print("Connected to project:", project.name)
    if project.name != HOPSWORKS_PROJECT:
        print("Note: Hopsworks project is", project.name,
              "but .env says", HOPSWORKS_PROJECT)
    fs = project.get_feature_store()
    fg = fs.get_or_create_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION,
        primary_key=["city", "fetched_at"],
        event_time="fetched_at",
        online_enabled=False,
        # Hopsworks 5.2 defaults to time_travel_format="DELTA", but
        # that needs the delta library, which is not installed
        # locally. HUDI is the classic format and works without it.
        time_travel_format="HUDI",
        description="Lahore hourly weather + AQI features for 24h forecasting",
    )
    fg.insert(df)
    last = df.iloc[-1]
    print(f"Last record: {last['fetched_at']} - {last['temperature_c']} C, "
          f"humidity {last['humidity_pct']}%, AQI {last['aqi']}, "
          f"temp_change_1h {last['temp_change_1h']}")
    print(f"Inserted {len(df)} row(s) into feature group "
          f"{FEATURE_GROUP_NAME} v{FEATURE_GROUP_VERSION}")
    print("\nResult: FEATURES PASS - features saved to Hopsworks")
    return True


if __name__ == "__main__":
    main()
