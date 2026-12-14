"""Phase 5 Step 2 - LangGraph agents: Forecast -> Alert.
Run: python src/agents.py
Success = prints AGENTS PASS and writes outputs/agent_run.json

What is LangGraph? A library for building agent workflows as
a graph: each agent is a node (one job), edges decide the
order, and all nodes share one state object. Here the shared
state is the Forecast Ledger: the forecast, the alerts, and
a log of every decision each agent made.

Graph in this step:
  START -> forecast_agent -> alert_agent -> END

- Forecast agent: calls make_forecast() from forecast.py
  (selected models: baseline + SARIMAX) and stores the
  24-hour forecast in the ledger.
- Alert agent: checks the forecast against fixed thresholds
  and records an alert for each problem it finds. Thresholds
  are rules, not guesses: AQI bands are the standard US AQI
  bands (101-150 unhealthy for sensitive groups, 151+
  unhealthy for everyone).

Weather Report and Drift agents join this graph in later
steps. No LLM is used yet; Groq comes with the Report agent.
"""
import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from forecast import make_forecast

ROOT = Path(__file__).resolve().parents[1]
OUT_FILE = ROOT / "outputs" / "agent_run.json"


class ForecastLedger(TypedDict):
    forecast: dict
    alerts: list
    ledger: list


def log(state, agent, decision):
    return state["ledger"] + [{"agent": agent, "decision": decision}]


def forecast_agent(state):
    output = make_forecast()
    if output is None:
        raise RuntimeError("Forecast engine failed - see messages above.")
    records = output["forecast"]
    decision = (
        f"Produced 24h forecast for {records[0]['time_pkt']} to "
        f"{records[-1]['time_pkt']} PKT using "
        + ", ".join(f"{t}={m}" for t, m in output["models_used"].items()))
    return {"forecast": output, "ledger": log(state, "forecast", decision)}


def alert_agent(state):
    records = state["forecast"]["forecast"]
    alerts = []

    aqi_max = max(r["aqi"] for r in records)
    if aqi_max >= 151:
        alerts.append(f"UNHEALTHY AIR: AQI reaches {aqi_max:.0f} "
                      "(151+ is unhealthy for everyone).")
    elif aqi_max >= 101:
        alerts.append(f"AIR QUALITY: AQI reaches {aqi_max:.0f} "
                      "(101-150 is unhealthy for sensitive groups).")

    rain_total = sum(r["rain_1h_mm"] for r in records)
    if rain_total >= 10:
        alerts.append(f"HEAVY RAIN: {rain_total:.1f} mm expected in 24h.")
    elif rain_total > 0:
        alerts.append(f"RAIN: {rain_total:.1f} mm expected in 24h.")

    uv_max = max(r["uv_index"] for r in records)
    if uv_max >= 6:
        alerts.append(f"HIGH UV: UV Index reaches {uv_max:.1f}.")

    temp_max = max(r["temperature_c"] for r in records)
    temp_min = min(r["temperature_c"] for r in records)
    if temp_max >= 40:
        alerts.append(f"EXTREME HEAT: temperature reaches {temp_max:.1f} C.")
    if temp_min <= 5:
        alerts.append(f"COLD: temperature drops to {temp_min:.1f} C.")

    wind_max = max(r["wind_speed_ms"] for r in records)
    if wind_max >= 10:
        alerts.append(f"STRONG WIND: wind reaches {wind_max:.1f} m/s.")

    if alerts:
        decision = f"Raised {len(alerts)} alert(s)."
    else:
        decision = "No thresholds crossed, no alerts."
    return {"alerts": alerts, "ledger": log(state, "alert", decision)}


def build_graph():
    graph = StateGraph(ForecastLedger)
    graph.add_node("forecast_agent", forecast_agent)
    graph.add_node("alert_agent", alert_agent)
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", END)
    return graph.compile()


def main():
    app = build_graph()
    result = app.invoke({"forecast": {}, "alerts": [], "ledger": []})

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\nForecast Ledger:")
    for entry in result["ledger"]:
        print(f"  [{entry['agent']}] {entry['decision']}")
    print("\nAlerts:")
    if result["alerts"]:
        for alert in result["alerts"]:
            print(f"  - {alert}")
    else:
        print("  none")
    print(f"\nSaved agent run to {OUT_FILE}")
    print("\nResult: AGENTS PASS - Forecast and Alert agents ran")
    return True


if __name__ == "__main__":
    main()
