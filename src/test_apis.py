"""Phase 0 test: one call to OpenWeather + one call to AQICN for Lahore.
Run: python src/test_apis.py
Success = both print 200 / ok and real Lahore numbers.
"""
import requests
from config import (
    CITY, LAT, LON, OPENWEATHER_API_KEY, AQICN_TOKEN, AQICN_CITY,
)


def test_openweather():
    print("--- OpenWeather ---")
    if not OPENWEATHER_API_KEY or OPENWEATHER_API_KEY.startswith("your_"):
        print("SKIP: set OPENWEATHER_API_KEY in .env first")
        return False
    url = "https://api.openweathermap.org/data/2.5/weather"
    r = requests.get(url, params={
        "lat": LAT, "lon": LON, "appid": OPENWEATHER_API_KEY, "units": "metric",
    }, timeout=15)
    print("status:", r.status_code)
    if r.status_code != 200:
        print("body:", r.text[:300])
        return False
    d = r.json()
    print(f"{CITY}: {d['main']['temp']} C, humidity {d['main']['humidity']}%, "
          f"wind {d['wind']['speed']} m/s, weather: {d['weather'][0]['description']}")
    return True


def test_aqicn():
    print("--- AQICN ---")
    if not AQICN_TOKEN or AQICN_TOKEN.startswith("your_"):
        print("SKIP: set AQICN_TOKEN in .env first")
        return False
    url = f"https://api.waqi.info/feed/{AQICN_CITY}/"
    r = requests.get(url, params={"token": AQICN_TOKEN}, timeout=15)
    print("status:", r.status_code)
    d = r.json()
    print("api status:", d.get("status"))
    if d.get("status") != "ok":
        print("body:", str(d)[:300])
        return False
    data = d["data"]
    print(f"{CITY}: AQI {data.get('aqi')}, PM2.5 {data.get('iaqi', {}).get('pm25', {}).get('v')}")
    return True


if __name__ == "__main__":
    ow = test_openweather()
    aq = test_aqicn()
    print("\nResult: OpenWeather =", "PASS" if ow else "FAIL/SKIP",
          "| AQICN =", "PASS" if aq else "FAIL/SKIP")
    if ow and aq:
        print("Phase 0 API test PASSED - ready for Phase 1")
