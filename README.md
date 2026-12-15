# 🌦️ AgentWeather — Lahore 24h Weather & AQI Forecasting

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-green)
![Hopsworks](https://img.shields.io/badge/Hopsworks-Feature%20Store%20%2B%20Registry-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)
![Groq](https://img.shields.io/badge/Groq-LLM-purple)

**🔴 Live dashboard:** https://agentweather-lr.streamlit.app — updated daily by GitHub Actions (hourly ingestion + daily forecast).

An end-to-end forecasting system for **Lahore, Pakistan** (31.5204, 74.3587) that predicts the next 24 hours of **AQI, temperature (°C), precipitation (mm), humidity (%), UV Index, and wind speed (m/s)** — with four LangGraph agents (Forecast, Alert, Weather Report, Drift) sharing a Forecast Ledger, a Hopsworks Feature Store + Model Registry, SHAP explanations, and a Streamlit dashboard.

## 🤔 Why

Lahore's winter smog makes air quality a daily health decision, not a curiosity. Most weather apps show a number; AgentWeather shows the forecast, raises alerts when thresholds are crossed, explains it in plain English, and watches its own data for drift — and it is honest about which model actually won for each target instead of assuming the most complex model is best.

## 🏗️ Architecture

```mermaid
flowchart LR
    OW[OpenWeather API] --> ING[Ingestion]
    AQ[AQICN API] --> ING
    OM[Open-Meteo Archive<br/>ERA5 + CAMS backfill] --> ING
    ING --> FS[Hopsworks Feature Store<br/>lahore_weather_features v1]
    FS --> TR[Training: Baseline vs<br/>RandomForest vs SARIMAX vs LSTM]
    TR --> SEL[Model selection<br/>lowest MAE per target]
    SEL --> MR[Hopsworks Model Registry<br/>lahore_weather_forecast v1]
    SEL --> FA[Forecast Agent]
    FA --> AA[Alert Agent]
    AA --> RA[Report Agent<br/>Groq LLM + template fallback]
    RA --> DA[Drift Agent]
    DA --> LED[Forecast Ledger<br/>logs/forecast_ledger.jsonl]
    LED --> MON[Monitoring summary]
    FA --> DASH[Streamlit Dashboard]
```

## 📊 Model results (shared test period: last 476 hours, 2026-11-18 to 2026-12-08 UTC)

| Target | Selected model | MAE | RMSE | R² |
|---|---|---|---|---|
| Temperature | Baseline (same hour yesterday) | 0.60 | 0.81 | 0.953 |
| Humidity | Baseline | 4.20 | 5.87 | 0.848 |
| Wind speed | SARIMAX | 0.48 | 0.61 | -0.367 |
| Rain | SARIMAX | 0.01 | 0.08 | -0.013 |
| UV Index | Baseline | 0.08 | 0.21 | 0.952 |
| AQI | SARIMAX | 17.65 | 22.85 | 0.821 |

Four model families were compared on identical test hours: naive 24h-ago baseline, scikit-learn RandomForest, SARIMAX(1,0,1)(1,0,1,24), and a PyTorch LSTM. RandomForest lost to the baseline on every target under December distribution shift; the LSTM (predicting change from lag-24) was close to baseline overall. Full scores for every model are in `models/selected_models.json`.

## 🧠 Key Engineering Decisions & Trade-Offs

| Decision | Why |
|---|---|
| Lowest-MAE model selection per target | Different models genuinely win on different targets; complexity is not accuracy |
| 24h-ahead lag features only (no t-1h) | Using t-1h would be a 1-hour forecast, not comparable to the baseline |
| Time-based split, no shuffling, no tuning on test | Honest scores; tuning on the test set would inflate them |
| SARIMAX refit at forecast time | Adapts to the latest smog level; no stale trained file |
| Summary numbers computed in code, LLM only writes prose | The Groq report cannot invent values; template fallback if the call fails |
| Fixed alert thresholds (standard US AQI bands) | Predictable, explainable alerts |
| Drift = last 7 days vs previous 23 days | Catches seasonal change that hurt the RandomForest |
| One `requirements.txt`, pinned versions | Reproducible installs on Windows |

## 🚀 Run it

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
copy .env.example .env   # fill in your keys, never commit .env
python src/backfill.py   # 3+ months hourly history
python src/agents.py     # Forecast -> Alert -> Report -> Drift
streamlit run app.py     # dashboard at http://localhost:8501
```

## 📁 Project structure

```
AgentWeather/
  app.py                  Streamlit dashboard
  REPORT.md               Full project report
  requirements.txt
  models/selected_models.json
  src/
    ingest.py             Hourly live record (OpenWeather + AQICN)
    backfill.py           Historical data (Open-Meteo ERA5 + CAMS)
    features.py           27 features -> Hopsworks Feature Store
    baseline.py           Naive 24h-ago baseline
    train_sklearn.py      RandomForest
    train_sarimax.py      SARIMAX
    train_lstm.py         PyTorch LSTM
    model_selection.py    Lowest-MAE selection
    forecast.py           24h forecast engine
    agents.py             LangGraph Forecast/Alert/Report/Drift
    monitor.py            Monitoring summary from ledger log
    register_model.py     Hopsworks Model Registry
    explain.py            SHAP explanations (RandomForest)
```

## ⚠️ Limitations (stated honestly)

- Backfilled training data is **modelled** (Open-Meteo ERA5 weather + CAMS air quality), while live data is OpenWeather/AQICN ground data. Training and live sources differ.
- Training history is one season (Sep–Dec); more older data gave mixed/worse results in testing due to seasonal distribution shift.
- Rain probability and wind-direction forecasting are not yet implemented; precipitation is rain amount, wind is speed.
- Live UV is null from OpenWeather `2.5/weather`; backfilled UV is real.
- SHAP explains the RandomForest, not the live baseline/SARIMAX forecast.
- Wind and rain model-selection wins were close and low-confidence.

See [REPORT.md](REPORT.md) for data sources, imputation, issues/fixes, and agent performance.
