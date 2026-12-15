# AgentWeather — Project Report

End-to-end 24-hour weather and air-quality forecasting for Lahore, Pakistan
(31.5204, 74.3587). Targets: AQI, temperature (°C), precipitation (mm),
humidity (%), UV Index, wind speed (m/s).

## 1. Data sources

| Source | What | Notes |
|---|---|---|
| OpenWeather `2.5/weather` | Live temperature, humidity, wind, pressure, rain/snow | Free tier; no UV in this endpoint, so live `uv_index` is null |
| AQICN (WAQI) `feed/lahore` | Live AQI, PM2.5 and other pollutants | Free token |
| Open-Meteo Archive (ERA5) | Historical hourly weather backfill | **Modelled reanalysis, not ground station** |
| Open-Meteo Air Quality (CAMS) | Historical hourly AQI, PM2.5/PM10, UV | **Modelled, not ground station** |

Training data: 2,496 hourly backfill records, 2026-09-01 to 2026-12-13,
plus live ingestion records. Model comparison used Sep 1–Dec 8 backfill
(2,376 records) with an 80/20 time split (test = last 476 hours,
2026-11-18 23:00 to 2026-12-08 18:00 UTC).

**Limitation:** training data is modelled (ERA5/CAMS) while live data is
OpenWeather/AQICN. The two sources differ, and this is stated rather than
hidden. Backfill exists because waiting months to collect hourly live data
was not viable.

EDA (Sep–Nov, 2,184 records): zero missing values in main fields;
temperature 11.1/25.0/36.4 °C (min/mean/max), AQI 77/169/282; monthly
temperature fell Sep 29.4 → Nov 20.6 °C while AQI rose Sep 158 → Nov 196
(smog season); hottest hour 14:00 PKT, coldest 06:00, worst AQI 18:00;
rain total 85.1 mm in 131 hours; 0 Good-AQI hours, mostly Unhealthy.

## 2. Imputation and features

27 features per record, stored in Hopsworks Feature Store
(`lahore_weather_features` v1, primary key city + fetched_at, event time
fetched_at, offline only): PKT time features (hour, day_of_week, month),
raw weather/AQI/pollutant values, `temp_change_1h` (gap-aware: null unless
the previous record is exactly 1 hour earlier), and 3-hour rolling means
for temperature, humidity, AQI.

Missing-value rules:
- Rain/snow: 0.0 when the API reports none.
- Temperature, humidity, wind, pressure: forward-fill from previous
  record, otherwise null.
- Pollutants: remain null when missing — values are never invented.
- Live UV: null (endpoint does not provide it); backfilled UV is real.
- Multi-day gaps are never imputed; the backfill is extended instead.

## 3. Model choices

Four families, identical test hours, MAE/RMSE/R², no shuffling, no tuning
on the test set:

- **Naive baseline** — forecast = value 24h ago. Temperature MAE 0.60,
  AQI 31.13. Strong because daily cycles are regular.
- **RandomForest** (scikit-learn, 200 trees) — 24h-ahead lag features only
  (lag24/48/168, 24h mean ending lag24, other variables lag24, PKT
  calendar). Worse than baseline on **every** target (temperature 0.80,
  AQI 46.81, R² -0.109): test-period distribution shift — trees cannot
  extrapolate beyond training-range AQI, so they under-predict December
  smog. HistGradientBoosting, ExtraTrees and Ridge were also checked and
  still lost overall.
- **SARIMAX(1,0,1)(1,0,1,24)** — rolling 24h-block forecasting, state
  updated with actuals (`refit=False`). Best AQI by far (MAE 17.65,
  R² 0.821); slightly beat baseline on wind and rain.
- **PyTorch LSTM** — 48h sequence ending t-24, predicts **change from
  lag-24** (absolute-value version failed: temperature MAE 3.60 under
  seasonal shift). Temperature 0.73, AQI 31.68 — close to baseline overall.

**Selection rule:** lowest MAE per target wins. Selected: baseline for
temperature/humidity/UV, SARIMAX for wind/rain/AQI. Wind and rain wins
were close and are recorded as low-confidence. The selection is registered
in the Hopsworks Model Registry as `lahore_weather_forecast` v1 with
per-target MAE metrics; SARIMAX refits on latest data at forecast time, so
there is no single trained file.

**More data experiment:** extending history to ~6 and ~9 months (same test
period) gave mixed/worse overall results (RandomForest AQI 46.81 → 51.98 →
50.21; LSTM temperature 0.70 → 0.75 → 0.88). Limited seasonal data is part
of the explanation; older summer data hurts December forecasts through
distribution shift. The 3-month selection was kept.

**SHAP:** explains the RandomForest (temperature and AQI). Yesterday's
same-hour value dominates (mean |SHAP| temperature lag24 4.46, AQI lag24
14.41) — the clearest evidence for why the baseline was hard to beat. Wind
speed lag24 also matters for AQI (2.82), consistent with wind dispersing
smog. SHAP does not explain the live baseline/SARIMAX forecast.
Note: `lag24` duplicates the target's own `*_lag24` column, so SHAP splits
credit between the two identical columns.

## 4. Agents

LangGraph graph: Forecast → Alert → Report → Drift, sharing Forecast
Ledger state (forecast, alerts, report, drift, decision log).

- **Forecast agent** — runs the selected models, writes
  `outputs/forecast_24h.json`.
- **Alert agent** — fixed thresholds: AQI 101–150 sensitive groups, 151+
  unhealthy for everyone (standard US AQI bands), rain ≥10 mm heavy,
  UV ≥6, heat ≥40 °C, cold ≤5 °C, wind ≥10 m/s.
- **Report agent** — summary numbers computed in code; Groq
  (`openai/gpt-oss-20b`, low reasoning effort) writes 4–6 sentences using
  only those numbers; fixed template fallback if the key is missing or the
  call fails, with the outcome logged either way.
- **Drift agent** — last 7 days vs previous 23 days; drift if temperature
  mean moves ≥2 °C, AQI ≥20%, or humidity ≥10 points.

Every run appends to `logs/forecast_ledger.jsonl`; `src/monitor.py`
summarises runs, alerts by type, Groq vs template rate (LLM failure rate),
and drift frequency.

## 5. Agent performance (first logged run, 2026-12-14)

- Forecast for 2026-12-14 PKT: temperature 9.0–18.2 °C, AQI average 148
  max 150, rain 0.0 mm, UV max 2.8.
- Alerts: 1 raised — AIR QUALITY (AQI reaches 150, sensitive groups).
  Correct band: 150 is the top of 101–150, not 151+ "unhealthy for
  everyone".
- Report: written by Groq (1/1 runs), template fallback 0% LLM failure
  rate so far. Small sample — the rate becomes meaningful as daily runs
  accumulate.
- Drift: detected in temperature (18.0 → 14.1 °C) and AQI
  (215.5 → 157.8, drift **downward** as late-November smog eased);
  humidity ok (70.7 → 79.1%). Ledger advises considering retraining.

## 6. Issues and fixes

| Issue | Fix |
|---|---|
| Hopsworks 4.6.8 failed on Windows (`twofish` needs MSVC) | Hopsworks 5.x removed that dependency |
| Plain `hopsworks` missing Pyarrow | Use `hopsworks[python]` extra |
| Client/backend version warning | Pin `hopsworks[python]==5.2.5` to match backend |
| Feature group creation: DELTA format not installed | Pass `time_travel_format="HUDI"` |
| All-null columns rejected (`dtype 'null'`) | Cast numeric columns to pandas `Float64` |
| December data gap after backfill end date | Extend backfill when archive catches up; never impute a week |
| LSTM absolute predictions failed under seasonal shift | Predict change from lag-24 (correction to baseline) |
| Groq reasoning model can spend budget on hidden reasoning | `reasoning_effort="low"` + explicit token budget + template fallback |
| Streamlit `use_container_width` deprecated | Use `width='stretch'` |

## 7. Known limitations / future work

- Modelled training data vs ground-station live data (see §1).
- One season of training data; seasonal generalisation unproven.
- Rain probability and wind-direction forecasting not yet implemented.
- Live UV source still needed.
- Drift agent flags drift but retraining is manual.
- Ledger log is local; deployment needs a persistence decision.
- Dashboard temperature/AQI chart shares one scale (temperature looks flat).
