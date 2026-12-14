"""Phase 6 Step 2 - Monitoring summary.
Run: python src/monitor.py
Success = prints MONITOR PASS

What is monitoring? Watching how the system itself is
performing over time, not just today's forecast. This script
reads the ledger log (logs/forecast_ledger.jsonl, written by
agents.py on every run) and summarises:

- total agent runs logged
- alerts raised, by type
- report source: Groq vs template fallback
  (template = LLM missing or failed, so this is the
  LLM failure rate)
- how often drift was detected, and in which variables
- the most recent run

These numbers are the agent-performance evidence for the
final report. With only a few runs they are small; they
become meaningful as daily runs accumulate.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER_FILE = ROOT / "logs" / "forecast_ledger.jsonl"


def main():
    if not LEDGER_FILE.exists():
        print("FAIL: no ledger log yet:", LEDGER_FILE)
        print("Run python src/agents.py first.")
        return False

    entries = []
    with open(LEDGER_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if not entries:
        print("FAIL: ledger log is empty.")
        return False

    total = len(entries)
    alert_types = Counter()
    total_alerts = 0
    for entry in entries:
        for alert in entry.get("alerts", []):
            total_alerts += 1
            alert_types[alert.split(":")[0]] += 1

    sources = Counter(e.get("report_source", "unknown") for e in entries)
    groq_runs = sources.get("groq", 0)
    template_runs = sources.get("template", 0)

    drift_runs = sum(1 for e in entries
                     if e.get("drift", {}).get("drift_detected"))
    drift_vars = Counter()
    for entry in entries:
        for var in entry.get("drift", {}).get("drifted_variables", []):
            drift_vars[var] += 1

    print(f"Agent runs logged: {total}")
    print(f"First run: {entries[0].get('run_at_pkt')}")
    print(f"Latest run: {entries[-1].get('run_at_pkt')}")
    print(f"\nAlerts raised: {total_alerts} "
          f"({total_alerts / total:.1f} per run)")
    for name, count in alert_types.most_common():
        print(f"  {name}: {count}")
    print(f"\nReports written by Groq: {groq_runs}/{total}")
    print(f"Template fallback (LLM missing/failed): "
          f"{template_runs}/{total} "
          f"({template_runs / total * 100:.0f}%)")
    print(f"\nDrift detected: {drift_runs}/{total} runs "
          f"({drift_runs / total * 100:.0f}%)")
    for name, count in drift_vars.most_common():
        print(f"  {name}: {count}")

    print("\nResult: MONITOR PASS - monitoring summary produced")
    return True


if __name__ == "__main__":
    main()
