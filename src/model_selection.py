"""Phase 4 Step 5 - Model selection.
Run: python src/model_selection.py
Success = prints MODEL SELECTION PASS and writes
models/selected_models.json

What is model selection? Choosing which model the system
will actually use for each target, based on measured scores
instead of guessing or picking the most complex model.

Rule used here: lowest MAE on the shared test period wins.
MAE is the main score because it is in real units - for
example, temperature MAE 0.60 means the forecast was wrong
by 0.60 degrees on average. RMSE and R2 are recorded as
supporting scores.

Scores below are the verified runs on Muhammad's machine:
- baseline: Phase 4 Step 1, commit 5cfef28
- random_forest: Phase 4 Step 2, commit 84c1dfd
- sarimax: Phase 4 Step 3, commit c6a7c8d
- lstm: Phase 4 Step 4, commit 02d4564
Test period for all: last 476 hours, 2026-11-18 23:00 UTC
to 2026-12-08 18:00 UTC. Training data: Sep 1-Dec 8 backfill.

Honest notes:
- Wind and rain wins are very close, so confidence is low.
- Limited seasonal data is a limitation. An extended-history
  check on 2026-12-09 found more older data gave mixed
  results, so selection stays on the verified 3-month runs.
"""
import json
from pathlib import Path

OUT_FILE = (Path(__file__).resolve().parents[1]
            / "models" / "selected_models.json")

# target -> model -> (MAE, RMSE, R2)
SCORES = {
    "temperature_c": {
        "baseline": (0.60, 0.81, 0.953),
        "random_forest": (0.80, 1.06, 0.920),
        "sarimax": (0.95, 1.27, 0.885),
        "lstm": (0.73, 1.01, 0.928),
    },
    "humidity_pct": {
        "baseline": (4.20, 5.87, 0.848),
        "random_forest": (6.07, 8.25, 0.700),
        "sarimax": (5.02, 7.53, 0.750),
        "lstm": (6.10, 7.82, 0.730),
    },
    "wind_speed_ms": {
        "baseline": (0.50, 0.62, -0.434),
        "random_forest": (0.54, 0.66, -0.616),
        "sarimax": (0.48, 0.61, -0.367),
        "lstm": (0.55, 0.67, -0.654),
    },
    "rain_1h_mm": {
        "baseline": (0.02, 0.10, -0.717),
        "random_forest": (0.03, 0.10, -0.510),
        "sarimax": (0.01, 0.08, -0.013),
        "lstm": (0.03, 0.09, -0.258),
    },
    "uv_index": {
        "baseline": (0.08, 0.21, 0.952),
        "random_forest": (0.09, 0.23, 0.944),
        "sarimax": (0.12, 0.30, 0.904),
        "lstm": (0.15, 0.28, 0.920),
    },
    "aqi": {
        "baseline": (31.13, 40.54, 0.438),
        "random_forest": (46.81, 56.94, -0.109),
        "sarimax": (17.65, 22.85, 0.821),
        "lstm": (31.68, 38.88, 0.483),
    },
}


def main():
    selected = {}
    print("Model selection rule: lowest MAE wins\n")
    print(f"{'Target':<16} {'Selected':<15} {'MAE':>8} {'RMSE':>8} {'R2':>8}")

    for target, models in SCORES.items():
        best_model, (mae, rmse, r2) = min(
            models.items(), key=lambda item: item[1][0])
        selected[target] = {
            "model": best_model,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
        }
        print(f"{target:<16} {best_model:<15} {mae:8.2f} {rmse:8.2f} {r2:8.3f}")

    output = {
        "selection_rule": "lowest MAE on shared test period",
        "test_period_utc": "2026-11-18 23:00 to 2026-12-08 18:00",
        "test_hours": 476,
        "training_data": "2026-09-01 to 2026-12-08 backfill",
        "selected_models": selected,
        "all_scores": {
            target: {
                model: {"mae": mae, "rmse": rmse, "r2": r2}
                for model, (mae, rmse, r2) in models.items()
            }
            for target, models in SCORES.items()
        },
    }

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved selection to {OUT_FILE}")
    print("\nResult: MODEL SELECTION PASS - best model chosen per target")
    return True


if __name__ == "__main__":
    main()
