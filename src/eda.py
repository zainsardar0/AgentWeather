"""Phase 3 Step 2 - EDA: look at the 3 months of backfill data.
Run: python src/eda.py
Success = prints EDA PASS and a summary of the records.

What is EDA? Exploratory Data Analysis - looking at your data
before training, to see patterns, gaps, and ranges. If you train
without looking, you do not know if the data is even sane.

This step is text only, no charts and no new packages.
It reads data/raw/weather_backfill.jsonl (the 3 months from
Step 1) and prints:
- how many records, and the time range
- missing values per field (gaps)
- min / mean / max for the main numbers
- monthly averages (Sep / Oct / Nov) - does the season change?
- hour-of-day averages - when is it hottest, when is AQI worst?
- rain: total, and how many hours had rain
- AQI bands: how many hours in each US AQI category
"""
import json
from pathlib import Path

import pandas as pd

RAW_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather_backfill.jsonl"

NUMERIC = ["temperature_c", "feels_like_c", "humidity_pct",
           "pressure_hpa", "wind_speed_ms", "rain_1h_mm",
           "uv_index", "aqi", "pm25", "pm10"]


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
                "feels_like_c": ow.get("feels_like_c"),
                "humidity_pct": ow.get("humidity_pct"),
                "pressure_hpa": ow.get("pressure_hpa"),
                "wind_speed_ms": ow.get("wind_speed_ms"),
                "rain_1h_mm": ow.get("rain_1h_mm"),
                "uv_index": ow.get("uv_index"),
                "aqi": aq.get("aqi"),
                "pm25": aq.get("pm25"),
                "pm10": aq.get("pm10"),
            })
    if not rows:
        print("FAIL: backfill file is empty:", RAW_FILE)
        return None
    df = pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)
    df["time_pkt"] = df["time_utc"].dt.tz_convert("Asia/Karachi")
    return df


def main():
    df = load()
    if df is None:
        print("\nResult: EDA FAIL - no data checked")
        return False

    print(f"Records: {len(df)}")
    print(f"Time range (PKT): {df['time_pkt'].iloc[0]} to {df['time_pkt'].iloc[-1]}")
    print(f"Unique timestamps: {df['time_utc'].nunique()} (should equal records)")

    print("\nMissing values:")
    for col in NUMERIC:
        missing = df[col].isna().sum()
        print(f"  {col}: {missing} ({missing / len(df) * 100:.1f}%)")

    print("\nMain numbers (min / mean / max):")
    for col in NUMERIC:
        s = df[col]
        print(f"  {col}: {s.min():.1f} / {s.mean():.1f} / {s.max():.1f}")

    print("\nMonthly averages (PKT):")
    monthly = df.groupby(df["time_pkt"].dt.month)[["temperature_c", "aqi", "pm25"]].mean()
    for month, row in monthly.iterrows():
        print(f"  Month {month}: temp {row['temperature_c']:.1f} C, "
              f"AQI {row['aqi']:.0f}, PM2.5 {row['pm25']:.0f}")

    print("\nHour of day (PKT) - hottest and worst AQI hours:")
    hourly = df.groupby(df["time_pkt"].dt.hour)[["temperature_c", "aqi"]].mean()
    print(f"  Hottest hour on average: {hourly['temperature_c'].idxmax()}:00 "
          f"({hourly['temperature_c'].max():.1f} C)")
    print(f"  Coldest hour on average: {hourly['temperature_c'].idxmin()}:00 "
          f"({hourly['temperature_c'].min():.1f} C)")
    print(f"  Worst AQI hour on average: {hourly['aqi'].idxmax()}:00 "
          f"(AQI {hourly['aqi'].max():.0f})")
    print(f"  Best AQI hour on average: {hourly['aqi'].idxmin()}:00 "
          f"(AQI {hourly['aqi'].min():.0f})")

    rain = df["rain_1h_mm"]
    print("\nRain:")
    print(f"  Total rain: {rain.sum():.1f} mm")
    print(f"  Hours with rain > 0: {(rain > 0).sum()} of {len(df)}")
    print(f"  Wettest hour: {rain.max():.1f} mm")

    print("\nAQI bands (US AQI, hours):")
    bands = [(0, 50, "Good"), (51, 100, "Moderate"),
             (101, 150, "Unhealthy for sensitive groups"),
             (151, 200, "Unhealthy"), (201, 300, "Very unhealthy"),
             (301, 500, "Hazardous")]
    for low, high, label in bands:
        count = ((df["aqi"] >= low) & (df["aqi"] <= high)).sum()
        print(f"  {low}-{high} {label}: {count} hours")

    print(f"\nResult: EDA PASS - {len(df)} records checked")
    return True


if __name__ == "__main__":
    main()
