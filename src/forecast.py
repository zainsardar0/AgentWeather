"""Phase 5 Step 1 - Forecast engine.
Run: python src/forecast.py
Success = prints FORECAST PASS and writes outputs/forecast_24h.json

What is the forecast engine? The part that actually produces
the next-24-hours forecast, using the model chosen for each
target in models/selected_models.json (Phase 4 Step 5):
- baseline targets: forecast = value at same hour yesterday
- sarimax targets: fit SARIMAX(1,0,1)(1,0,1,24) on all
  available history, then forecast the next 24 hours

LangGraph agents come next and will call this engine.
Keeping the engine separate means agents, dashboard, and
tests can all reuse the same forecast code.

Input: data/raw/weather_backfill.jsonl (hourly history).
Output: outputs/forecast_24h.json with one record per
forecast hour, times in Lahore time (Asia/Karachi).
Wind / rain / UV / AQI are clipped at 0, humidity to 0-100.
"""
import json
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "weather_backfill.jsonl"
SELECTION_FILE = ROOT / "models" / "selected_models.json"
OUT_FILE = ROOT / "outputs" / "forecast_24h.json"
TARGETS = ["temperature_c", "humidity_pct", "wind_speed_ms",
           "rain_1h_mm", "uv_index", "aqi"]
HORIZON = 24


def load_history():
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
    return pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)


def clip(target, values):
    if target == "humidity_pct":
        return [min(100.0, max(0.0, float(v))) for v in values]
    if target in ("wind_speed_ms", "rain_1h_mm", "uv_index", "aqi"):
        return [max(0.0, float(v)) for v in values]
    return [float(v) for v in values]


def forecast_target(df, target, model_name):
    if model_name == "baseline":
        # Same hour yesterday: last 24 values, in order.
        return clip(target, df[target].iloc[-HORIZON:].tolist())
    if model_name == "sarimax":
        series = df[target].astype(float)
        model = SARIMAX(series, order=(1, 0, 1),
                        seasonal_order=(1, 0, 1, 24),
                        enforce_stationarity=False,
                        enforce_invertibility=False)
        result = model.fit(disp=False, maxiter=50)
        forecast = result.get_forecast(steps=HORIZON).predicted_mean
        return clip(target, forecast.tolist())
    raise ValueError(f"No forecast method implemented for model: {model_name}")


def make_forecast():
    """Produce the next-24h forecast and return it as a dict.

    Also writes outputs/forecast_24h.json. LangGraph agents
    call this function; running the file directly calls main().
    Returns None if the input files are missing.
    """
    if not RAW_FILE.exists():
        print("FAIL: no backfill file yet:", RAW_FILE)
        print("Run python src/backfill.py first.")
        return None
    if not SELECTION_FILE.exists():
        print("FAIL: no model selection file yet:", SELECTION_FILE)
        print("Run python src/model_selection.py first.")
        return None

    df = load_history()
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    selected = selection["selected_models"]

    last_time = df["time_utc"].iloc[-1]
    forecast_times = pd.date_range(
        last_time + pd.Timedelta(hours=1), periods=HORIZON, freq="h")

    forecasts = {}
    for target in TARGETS:
        model_name = selected[target]["model"]
        print(f"Forecasting {target} with {model_name} ...")
        forecasts[target] = forecast_target(df, target, model_name)

    records = []
    for i, time_utc in enumerate(forecast_times):
        local = time_utc.tz_convert("Asia/Karachi")
        record = {"time_pkt": local.strftime("%Y-%m-%d %H:%M")}
        for target in TARGETS:
            record[target] = round(forecasts[target][i], 2)
        records.append(record)

    output = {
        "city": "Lahore",
        "generated_from_last_record_utc": str(last_time),
        "horizon_hours": HORIZON,
        "models_used": {t: selected[t]["model"] for t in TARGETS},
        "forecast": records,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    return output


def main():
    output = make_forecast()
    if output is None:
        return False
    records = output["forecast"]
    temps = [r["temperature_c"] for r in records]
    aqis = [r["aqi"] for r in records]
    print(f"\nForecast for {records[0]['time_pkt']} to "
          f"{records[-1]['time_pkt']} PKT")
    print(f"Temperature: {min(temps):.1f} to {max(temps):.1f} C")
    print(f"AQI: average {sum(aqis) / len(aqis):.0f}, "
          f"maximum {max(aqis):.0f}")
    print(f"Rain total: {sum(r['rain_1h_mm'] for r in records):.2f} mm")
    print(f"UV maximum: {max(r['uv_index'] for r in records):.1f}")
    print(f"\nSaved forecast to {OUT_FILE}")
    print("\nResult: FORECAST PASS - next 24h forecast produced")
    return True


if __name__ == "__main__":
    main()
