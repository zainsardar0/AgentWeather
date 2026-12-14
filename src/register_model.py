"""Phase 6 Step 3 - Register selected models in Hopsworks.
Run: python src/register_model.py
Success = prints REGISTRY PASS and the model name/version.

What is a Model Registry? One shared place where a project
records which model version is in use, with its measured
scores, so anyone can see what is deployed and how good it
was in testing. Your features already live in the Hopsworks
Feature Store; this step registers the model side.

What gets registered: the selected-model record from
models/selected_models.json (Phase 4 Step 5) as a generic
Python model named lahore_weather_forecast, with one MAE
metric per target. The forecast engine refits SARIMAX on
the latest data at run time and the baseline needs no
training, so there is no single trained file to upload -
the registry entry records the selection and its scores,
and uploads selected_models.json as the model artifact.
"""
import json
from pathlib import Path

import hopsworks

from config import (HOPSWORKS_API_KEY, HOPSWORKS_HOST,
                    HOPSWORKS_PORT, HOPSWORKS_PROJECT)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SELECTION_FILE = MODELS_DIR / "selected_models.json"
MODEL_NAME = "lahore_weather_forecast"


def main():
    if not SELECTION_FILE.exists():
        print("FAIL: no selection file yet:", SELECTION_FILE)
        print("Run python src/model_selection.py first.")
        return False
    if not HOPSWORKS_API_KEY or HOPSWORKS_API_KEY.startswith("your_"):
        print("FAIL: set HOPSWORKS_API_KEY in .env first")
        return False

    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    selected = selection["selected_models"]
    metrics = {f"mae_{target}": scores["mae"]
               for target, scores in selected.items()}
    description = (
        "Lahore 24h weather+AQI forecast. Selected by lowest MAE "
        f"on {selection['test_hours']} test hours "
        f"({selection['test_period_utc']} UTC), training data "
        f"{selection['training_data']}. "
        + ", ".join(f"{t}={s['model']}" for t, s in selected.items())
        + ". SARIMAX is refit on latest data at forecast time; "
          "baseline is same-hour-yesterday."
    )

    print("Connecting to Hopsworks ...")
    project = hopsworks.login(
        host=HOPSWORKS_HOST, port=HOPSWORKS_PORT,
        api_key_value=HOPSWORKS_API_KEY,
    )
    print("Connected to project:", project.name)
    if HOPSWORKS_PROJECT and project.name != HOPSWORKS_PROJECT:
        print("Note: Hopsworks project is", project.name,
              "but .env says", HOPSWORKS_PROJECT)

    mr = project.get_model_registry()
    model = mr.python.create_model(
        name=MODEL_NAME,
        metrics=metrics,
        description=description,
    )
    model.save(str(MODELS_DIR), keep_original_files=True)

    print(f"\nRegistered model: {MODEL_NAME} version {model.version}")
    print("Metrics:", metrics)
    print("\nResult: REGISTRY PASS - selected models registered "
          "in Hopsworks Model Registry")
    return True


if __name__ == "__main__":
    main()
