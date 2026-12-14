"""Phase 5 Steps 2-4 + Phase 6 Step 1 - LangGraph agents:
Forecast -> Alert -> Report -> Drift, with ledger logging.
Run: python src/agents.py
Success = prints AGENTS PASS, writes outputs/agent_run.json,
and appends one line to logs/forecast_ledger.jsonl

What is LangGraph? A library for building agent workflows as
a graph: each agent is a node (one job), edges decide the
order, and all nodes share one state object. Here the shared
state is the Forecast Ledger: the forecast, the alerts, and
a log of every decision each agent made.

Graph in this step:
  START -> forecast_agent -> alert_agent -> report_agent
        -> drift_agent -> END

- Forecast agent: calls make_forecast() from forecast.py
  (selected models: baseline + SARIMAX) and stores the
  24-hour forecast in the ledger.
- Alert agent: checks the forecast against fixed thresholds
  and records an alert for each problem it finds. Thresholds
  are rules, not guesses: AQI bands are the standard US AQI
  bands (101-150 unhealthy for sensitive groups, 151+
  unhealthy for everyone).

- Report agent: turns the forecast summary and alerts into
  a short plain-English report using the Groq LLM. If the
  Groq key is missing or the call fails, it falls back to a
  fixed template report and logs the failure in the ledger,
  so the system still produces a report. The LLM only sees
  summary numbers computed in code and is told to use only
  those numbers - it never invents weather values.

- Drift agent: checks whether the data itself is changing.
  Drift means recent data looks different from older data,
  so models trained on the old data may become less accurate
  (this is what hurt RandomForest in Phase 4). It compares
  the last 7 days against the previous 23 days for
  temperature, AQI, and humidity, and flags drift when
  temperature moves 2 C or more, AQI moves 20% or more, or
  humidity moves 10 points or more.

Phase 6 Step 1 - ledger logging: every run also appends one
JSON line to logs/forecast_ledger.jsonl (run time, forecast
summary, alerts, report source, drift result, and every
agent decision). outputs/agent_run.json only keeps the
latest run; the ledger log keeps the full history, which is
what monitoring and the final report measure (alert quality,
drift frequency, LLM call failures).
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from config import GROQ_API_KEY
from forecast import load_history, make_forecast

ROOT = Path(__file__).resolve().parents[1]
OUT_FILE = ROOT / "outputs" / "agent_run.json"
LEDGER_FILE = ROOT / "logs" / "forecast_ledger.jsonl"


class ForecastLedger(TypedDict):
    forecast: dict
    alerts: list
    report: str
    drift: dict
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


def summarize(records):
    """Deterministic summary numbers, computed in code."""
    temps = [r["temperature_c"] for r in records]
    aqis = [r["aqi"] for r in records]
    return {
        "period": f"{records[0]['time_pkt']} to {records[-1]['time_pkt']} PKT",
        "temp_min_c": round(min(temps), 1),
        "temp_max_c": round(max(temps), 1),
        "aqi_avg": round(sum(aqis) / len(aqis)),
        "aqi_max": round(max(aqis)),
        "rain_total_mm": round(sum(r["rain_1h_mm"] for r in records), 2),
        "uv_max": round(max(r["uv_index"] for r in records), 1),
        "wind_max_ms": round(max(r["wind_speed_ms"] for r in records), 1),
        "humidity_avg_pct": round(
            sum(r["humidity_pct"] for r in records) / len(records)),
    }


def template_report(summary, alerts):
    lines = [
        f"Lahore weather report, {summary['period']}.",
        f"Temperature {summary['temp_min_c']} to {summary['temp_max_c']} C, "
        f"humidity around {summary['humidity_avg_pct']}%.",
        f"AQI averages {summary['aqi_avg']} and reaches {summary['aqi_max']}.",
        f"Rain total {summary['rain_total_mm']} mm, "
        f"UV maximum {summary['uv_max']}, "
        f"wind up to {summary['wind_max_ms']} m/s.",
    ]
    if alerts:
        lines.append("Alerts: " + " ".join(alerts))
    else:
        lines.append("No alerts.")
    return " ".join(lines)


def groq_report(summary, alerts):
    """Ask Groq to write the report. Raises on any failure."""
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)
    prompt = (
        "Write a short weather report for Lahore in plain English, "
        "4 to 6 sentences, for a general reader. Use ONLY the numbers "
        "given here, do not invent any values. Mention the alerts "
        "and give one practical suggestion.\n\n"
        f"Forecast summary: {json.dumps(summary)}\n"
        f"Alerts: {json.dumps(alerts)}"
    )
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="low",
        max_completion_tokens=1024,
    )
    text = response.choices[0].message.content
    if not text or not text.strip():
        raise ValueError("Groq returned an empty report")
    return text.strip()


def report_agent(state):
    records = state["forecast"]["forecast"]
    summary = summarize(records)
    alerts = state["alerts"]

    key = (GROQ_API_KEY or "").strip()
    if not key or "your" in key.lower() or "placeholder" in key.lower():
        report = template_report(summary, alerts)
        decision = ("Groq key missing, used template report. "
                    "Set GROQ_API_KEY in .env for LLM reports.")
        return {"report": report,
                "ledger": log(state, "report", decision)}

    try:
        report = groq_report(summary, alerts)
        decision = "Wrote report with Groq (openai/gpt-oss-20b)."
    except Exception as exc:
        report = template_report(summary, alerts)
        decision = (f"Groq call failed ({type(exc).__name__}), "
                    "used template report.")
    return {"report": report, "ledger": log(state, "report", decision)}


def drift_agent(state):
    df = load_history()
    recent = df.iloc[-168:]          # last 7 days, hourly
    prior = df.iloc[-720:-168]       # previous 23 days

    checks = []
    temp_change = recent["temperature_c"].mean() - prior["temperature_c"].mean()
    checks.append({
        "variable": "temperature_c",
        "prior_mean": round(float(prior["temperature_c"].mean()), 1),
        "recent_mean": round(float(recent["temperature_c"].mean()), 1),
        "change": round(float(temp_change), 1),
        "drift": bool(abs(temp_change) >= 2.0),
    })

    aqi_prior = prior["aqi"].mean()
    aqi_recent = recent["aqi"].mean()
    aqi_pct = (aqi_recent - aqi_prior) / aqi_prior * 100
    checks.append({
        "variable": "aqi",
        "prior_mean": round(float(aqi_prior), 1),
        "recent_mean": round(float(aqi_recent), 1),
        "change_pct": round(float(aqi_pct), 1),
        "drift": bool(abs(aqi_pct) >= 20.0),
    })

    hum_change = recent["humidity_pct"].mean() - prior["humidity_pct"].mean()
    checks.append({
        "variable": "humidity_pct",
        "prior_mean": round(float(prior["humidity_pct"].mean()), 1),
        "recent_mean": round(float(recent["humidity_pct"].mean()), 1),
        "change": round(float(hum_change), 1),
        "drift": bool(abs(hum_change) >= 10.0),
    })

    drifted = [c["variable"] for c in checks if c["drift"]]
    drift = {"checks": checks, "drift_detected": bool(drifted),
             "drifted_variables": drifted}
    if drifted:
        decision = ("Drift detected in " + ", ".join(drifted) +
                    " (last 7 days vs previous 23 days). "
                    "Consider retraining soon.")
    else:
        decision = "No drift detected (last 7 days vs previous 23 days)."
    return {"drift": drift, "ledger": log(state, "drift", decision)}


def build_graph():
    graph = StateGraph(ForecastLedger)
    graph.add_node("forecast_agent", forecast_agent)
    graph.add_node("alert_agent", alert_agent)
    graph.add_node("report_agent", report_agent)
    graph.add_node("drift_agent", drift_agent)
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "report_agent")
    graph.add_edge("report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)
    return graph.compile()


def append_ledger_log(result):
    """Append this run as one JSON line to the ledger log."""
    records = result["forecast"]["forecast"]
    report_decision = next(
        (e["decision"] for e in result["ledger"] if e["agent"] == "report"),
        "")
    entry = {
        "run_at_pkt": datetime.now(ZoneInfo("Asia/Karachi")).isoformat(
            timespec="seconds"),
        "forecast_period": (f"{records[0]['time_pkt']} to "
                            f"{records[-1]['time_pkt']} PKT"),
        "models_used": result["forecast"]["models_used"],
        "summary": summarize(records),
        "alerts": result["alerts"],
        "report_source": ("groq" if report_decision.startswith(
            "Wrote report with Groq") else "template"),
        "drift": result["drift"],
        "ledger": result["ledger"],
    }
    LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def main():
    app = build_graph()
    result = app.invoke({"forecast": {}, "alerts": [],
                         "report": "", "drift": {}, "ledger": []})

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
    print("\nWeather Report:")
    print(f"  {result['report']}")
    print("\nDrift check (last 7 days vs previous 23 days):")
    for check in result["drift"]["checks"]:
        flag = "DRIFT" if check["drift"] else "ok"
        print(f"  {check['variable']}: {check['prior_mean']} -> "
              f"{check['recent_mean']} [{flag}]")
    append_ledger_log(result)
    print(f"\nSaved agent run to {OUT_FILE}")
    print(f"Appended run to ledger log {LEDGER_FILE}")
    print("\nResult: AGENTS PASS - all 4 agents ran")
    return True


if __name__ == "__main__":
    main()
