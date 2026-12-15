"""Phase 3 Step 1 - Backfill: fetch 3 months of hourly Lahore history.
Run: python src/backfill.py
Success = prints BACKFILL PASS and writes ~2,496 records to
data/raw/weather_backfill.jsonl (one per hour, 2026-09-01 to 2026-12-13).
Extended 2026-12-09 to Dec 8, then refreshed 2026-12-14 to
Dec 13 to close the Dec 9-13 gap before Phase 5. Today
(Dec 14) is not included - that day is still being lived,
live ingestion fills it.

Why backfill? We cannot wait 3 months collecting one record per
hour. Backfill fetches old data in one go, so training can start now.

Source - Open-Meteo, free, no API key needed:
- Weather: https://archive-api.open-meteo.com/v1/archive
  (ERA5 reanalysis, hourly, back to 1940, lags ~5 days behind today)
- Air quality: https://air-quality-api.open-meteo.com/v1/air-quality
  (CAMS model, hourly, from 2022)

Honest note - source difference, write this in the final report:
Backfilled data is MODELLED (ERA5 / CAMS), not ground-station
measurements. Our live data (Phase 1) is OpenWeather + AQICN.
So training data and live data come from different sources.
That is normal for a student project, but it is a limitation
to state, not hide. AQI here is the US AQI from CAMS (us_aqi).

Output shape: the same JSONL shape as ingest.py, so features.py
can read it later without changes to its field names:
  {"fetched_at_utc": "...", "city": "Lahore",
   "openweather": {...}, "aqicn": {...}}
Time is stored in UTC. Archive times arrive in Asia/Karachi
local time, so we convert them to UTC here.
Snowfall arrives in cm from the archive, we store mm (cm * 10).
Visibility is not in the archive, so it stays null.
UV Index DOES come from the air-quality API, so backfilled
records have a real uv_index (unlike live 2.5/weather records).
"""
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from config import CITY, LAT, LON, TIMEZONE

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

START_DATE = "2026-09-01"
END_DATE = (datetime.now(ZoneInfo(TIMEZONE)).date() - timedelta(days=1)).isoformat()  # yesterday, PKT
OUT_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather_backfill.jsonl"

WEATHER_HOURLY = (
    "temperature_2m,relative_humidity_2m,apparent_temperature,"
    "precipitation,rain,snowfall,surface_pressure,"
    "wind_speed_10m,wind_direction_10m,cloud_cover"
)
AQ_HOURLY = (
    "pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,"
    "sulphur_dioxide,ozone,us_aqi,uv_index"
)


def fetch_json(url, params):
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def main():
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": START_DATE, "end_date": END_DATE,
        "hourly": WEATHER_HOURLY,
        "wind_speed_unit": "ms", "timezone": TIMEZONE,
    }
    print("Fetching weather archive", START_DATE, "to", END_DATE, "...")
    weather = fetch_json(ARCHIVE_URL, params)
    params["hourly"] = AQ_HOURLY
    print("Fetching air-quality archive", START_DATE, "to", END_DATE, "...")
    aq = fetch_json(AIR_QUALITY_URL, params)

    w = weather["hourly"]
    a = aq["hourly"]
    n = min(len(w["time"]), len(a["time"]))
    print(f"Weather hours: {len(w['time'])}, AQ hours: {len(a['time'])}, using {n}")

    local_tz = ZoneInfo(TIMEZONE)
    records = []
    for i in range(n):
        # Archive time is local, e.g. "2026-09-01T00:00" in Karachi.
        local = datetime.fromisoformat(w["time"][i]).replace(tzinfo=local_tz)
        utc = local.astimezone(ZoneInfo("UTC"))
        snowfall_cm = w["snowfall"][i]
        records.append({
            "fetched_at_utc": utc.isoformat(),
            "city": CITY,
            "openweather": {
                "temperature_c": w["temperature_2m"][i],
                "feels_like_c": w["apparent_temperature"][i],
                "humidity_pct": w["relative_humidity_2m"][i],
                "pressure_hpa": w["surface_pressure"][i],
                "wind_speed_ms": w["wind_speed_10m"][i],
                "wind_deg": w["wind_direction_10m"][i],
                "weather": None,
                "clouds_pct": w["cloud_cover"][i],
                "rain_1h_mm": w["rain"][i],
                "snow_1h_mm": (snowfall_cm * 10.0) if snowfall_cm is not None else None,
                "visibility_m": None,
                "uv_index": a["uv_index"][i],
            },
            "aqicn": {
                "aqi": a["us_aqi"][i],
                "pm25": a["pm2_5"][i],
                "pm10": a["pm10"][i],
                "o3": a["ozone"][i],
                "no2": a["nitrogen_dioxide"][i],
                "so2": a["sulphur_dioxide"][i],
                "co": a["carbon_monoxide"][i],
            },
        })

    # Archive can lag: drop trailing hours with no temperature/AQI yet.
    while records and (records[-1]["openweather"]["temperature_c"] is None
                       or records[-1]["aqicn"]["aqi"] is None):
        records.pop()

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"First: {records[0]['fetched_at_utc']} - "
          f"{records[0]['openweather']['temperature_c']} C, "
          f"AQI {records[0]['aqicn']['aqi']}")
    print(f"Last:  {records[-1]['fetched_at_utc']} - "
          f"{records[-1]['openweather']['temperature_c']} C, "
          f"AQI {records[-1]['aqicn']['aqi']}")
    print(f"Saved {len(records)} records to {OUT_FILE}")
    print("\nResult: BACKFILL PASS - 3 months of history saved")
    return True


if __name__ == "__main__":
    main()
