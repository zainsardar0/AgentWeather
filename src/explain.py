"""Phase 7 Step 2 - SHAP explanations.
Run: python src/explain.py
Success = prints SHAP PASS with ranked features per target.

What is SHAP? A method that measures how much each input
feature pushed a model's prediction up or down. Averaged
over many predictions, it ranks which features the model
relies on most.

Honest framing: SHAP here explains the RandomForest from
Phase 4 (temperature and AQI). The live forecast uses the
baseline and SARIMAX, which won model selection - SHAP
does not explain those. This step shows what the
RandomForest learned from the lag features, which is the
explainability evidence for the final report.
"""
import json
from pathlib import Path

import shap
from sklearn.ensemble import RandomForestRegressor

from train_sklearn import build_features, load

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "shap_summary.json"
TARGETS = ["temperature_c", "aqi"]
TEST_FRACTION = 0.20


def main():
    df = load()
    if df is None:
        print("\nResult: SHAP FAIL - no data")
        return False

    split = int(len(df) * (1 - TEST_FRACTION))
    summary = {}

    for target in TARGETS:
        x = build_features(df, target)
        y = df[target]
        train_ok = (x.index < split) & x.notna().all(axis=1) & y.notna()
        test_ok = (x.index >= split) & x.notna().all(axis=1) & y.notna()

        model = RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1)
        model.fit(x[train_ok], y[train_ok])

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(x[test_ok])
        mean_abs = abs(shap_values).mean(axis=0)

        ranked = sorted(zip(x.columns, mean_abs),
                        key=lambda pair: pair[1], reverse=True)
        summary[target] = [
            {"feature": name, "mean_abs_shap": round(float(value), 4)}
            for name, value in ranked
        ]

        print(f"\n{target} - features ranked by mean |SHAP| "
              f"(test hours: {int(test_ok.sum())})")
        for name, value in ranked:
            print(f"  {name:<22} {value:.4f}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {OUTPUT}")
    print("\nResult: SHAP PASS - RandomForest explanations produced")
    return True


if __name__ == "__main__":
    main()
