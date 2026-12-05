"""Phase 1 - Ingestion: fetch Lahore weather + AQI once and save one raw record.
Run: python src/ingest.py
Run it once per hour (Phase 8 automates this with GitHub Actions).
Success = prints PASS and appends one line to data/raw/weather_raw.jsonl.

What is a "raw record"? One line of JSON with the numbers exactly as the
APIs returned them, plus the time they were fetched. Nothing is cleaned,
averaged or guessed here - cleaning happens in Phase 2.

What is NOT in this record yet (honest note):
- UV Index: the OpenWeather endpoint used here (2.5/weather) does not
  return a UV value, so uv_index is saved as null for now. UV is added
  in a later phase from a forecast endpoint, not invented here.
- Precipitation: rain/snow in the last hour, if the API reports any.
  If the API reports nothing, it is saved as 0.0 (no rain reported).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from config import (
    CITY, LAT, LON, OPENWEATHER_API_KEY, AQICN_TOKEN, AQICN_CITY,
)

# data/raw/weather_raw.jsonl, found from this file's location so the
# script works no matter which folder you run it from.
RAW_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather_raw.jsonl"


def fetch_openweather():
    """One call to OpenWeather current weather for Lahore. Returns a dict or None."""
    if not OPENWEATHER_API_KEY or OPENWEATHER_API_KEY.startswith("your_"):
        print("SKIP OpenWeather: set OPENWEATHER_API_KEY in .env first")
        return None
    url = "https://api.openweathermap.org/data/2.5/weather"
    r = requests.get(url, params={
        "lat": LAT, "lon": LON, "appid": OPENWEATHER_API_KEY, "units": "metric",
    }, timeout=15)
    if r.status_code != 200:
        print("OpenWeather FAIL, status:", r.status_code, r.text[:200])
        return None
    d = r.json()
    main = d.get("main", {})
    wind = d.get("wind", {})
    weather = (d.get("weather") or [{}])[0]
    return {
        "temperature_c": main.get("temp"),
        "feels_like_c": main.get("feels_like"),
        "humidity_pct": main.get("humidity"),
        "pressure_hpa": main.get("pressure"),
        "wind_speed_ms": wind.get("speed"),
        "wind_deg": wind.get("deg"),
        "weather": weather.get("description"),
        "clouds_pct": d.get("clouds", {}).get("all"),
        "rain_1h_mm": d.get("rain", {}).get("1h", 0.0),
        "snow_1h_mm": d.get("snow", {}).get("1h", 0.0),
        "visibility_m": d.get("visibility"),
        # UV is not returned by this endpoint - saved as null, not guessed.
        "uv_index": None,
    }


def fetch_aqicn():
    """One call to AQICN for Lahore. Returns a dict or None."""
    if not AQICN_TOKEN or AQICN_TOKEN.startswith("your_"):
        print("SKIP AQICN: set AQICN_TOKEN in .env first")
        return None
    url = f"https://api.waqi.info/feed/{AQICN_CITY}/"
    r = requests.get(url, params={"token": AQICN_TOKEN}, timeout=15)
    if r.status_code != 200:
        print("AQICN FAIL, status:", r.status_code, r.text[:200])
        return None
    d = r.json()
    if d.get("status") != "ok":
        print("AQICN FAIL, api status:", d.get("status"), str(d)[:200])
        return None
    data = d.get("data", {})
    iaqi = data.get("iaqi", {})

    def v(name):
        # Each pollutant is {"v": number} or missing entirely.
        item = iaqi.get(name)
        return item.get("v") if isinstance(item, dict) else None

    return {
        "aqi": data.get("aqi"),
        "pm25": v("pm25"),
        "pm10": v("pm10"),
        "o3": v("o3"),
        "no2": v("no2"),
        "so2": v("so2"),
        "co": v("co"),
    }


def main():
    now_utc = datetime.now(timezone.utc)
    ow = fetch_openweather()
    aq = fetch_aqicn()
    if ow is None or aq is None:
        print("\nResult: INGEST FAIL - no record saved (a missing hour is a gap, "
              "Phase 2 handles gaps with imputation).")
        return False
    record = {
        "fetched_at_utc": now_utc.isoformat(),
        "city": CITY,
        "openweather": ow,
        "aqicn": aq,
    }
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"Lahore: {ow['temperature_c']} C, humidity {ow['humidity_pct']}%, "
          f"wind {ow['wind_speed_ms']} m/s, AQI {aq['aqi']}, PM2.5 {aq['pm25']}")
    print("Saved to:", RAW_FILE)
    print("\nResult: INGEST PASS - 1 raw record saved")
    return True


if __name__ == "__main__":
    main()
