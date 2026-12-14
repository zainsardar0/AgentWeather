"""Phase 7 Step 1 - Streamlit dashboard.
Run: streamlit run app.py
Then open the Local URL it prints (usually http://localhost:8501).

What is Streamlit? A Python library that turns a plain
Python script into a web page - no HTML or JavaScript
needed. This dashboard only reads outputs/agent_run.json,
the latest run written by src/agents.py, and shows it:
forecast charts, alerts, the weather report, drift status,
and every agent decision from the Forecast Ledger.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
AGENT_RUN = ROOT / "outputs" / "agent_run.json"

st.set_page_config(page_title="AgentWeather - Lahore", layout="wide")
st.title("AgentWeather - Lahore 24h Forecast")

if not AGENT_RUN.exists():
    st.error("No agent run found yet. Run `python src/agents.py` first.")
    st.stop()

run = json.loads(AGENT_RUN.read_text(encoding="utf-8"))
forecast = run["forecast"]
records = forecast["forecast"]
df = pd.DataFrame(records).set_index("time_pkt")

st.caption(
    f"Forecast period: {records[0]['time_pkt']} to "
    f"{records[-1]['time_pkt']} PKT"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperature", f"{df['temperature_c'].min():.1f} - "
                           f"{df['temperature_c'].max():.1f} C")
col2.metric("AQI max", f"{df['aqi'].max():.0f}")
col3.metric("Rain total", f"{df['rain_1h_mm'].sum():.1f} mm")
col4.metric("UV max", f"{df['uv_index'].max():.1f}")

st.subheader("Alerts")
if run["alerts"]:
    for alert in run["alerts"]:
        st.warning(alert)
else:
    st.success("No alerts - no thresholds crossed.")

st.subheader("Weather report")
st.write(run["report"])

st.subheader("Hourly forecast")
st.line_chart(df[["temperature_c", "aqi"]])
st.line_chart(df[["humidity_pct", "wind_speed_ms", "uv_index"]])
st.dataframe(df, width='stretch')

st.subheader("Drift check (last 7 days vs previous 23 days)")
drift = run["drift"]
if drift["drift_detected"]:
    st.warning("Drift detected in: "
               + ", ".join(drift["drifted_variables"])
               + ". Consider retraining soon.")
else:
    st.success("No drift detected.")
st.dataframe(pd.DataFrame(drift["checks"]), width='stretch')

st.subheader("Forecast Ledger - agent decisions")
for entry in run["ledger"]:
    st.write(f"**[{entry['agent']}]** {entry['decision']}")

st.subheader("Models used")
st.write(forecast["models_used"])
