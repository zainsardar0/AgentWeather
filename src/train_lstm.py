"""Phase 4 Step 4 - LSTM model, scored vs the baseline.
Run: python src/train_lstm.py
Success = prints LSTM PASS with MAE / RMSE / R2 per target.

What is an LSTM? A neural network built for sequences. It
reads the last 48 hours one hour at a time and keeps a memory
of what it has seen, then predicts the value 24 hours ahead.
Unlike RandomForest, it sees the order of hours, not just
a few lag numbers.

Forecast task, same as baseline.py:
For target hour t, input is the 48 hours ending at t-24h,
output is all 6 targets at hour t. No information after
t-24h is used, so there is no leakage. Same test hours as
baseline.py, so scores compare directly.

One model predicts all 6 targets together (temperature,
humidity, wind, rain, UV, AQI). It predicts the CHANGE from
24h ago, not the absolute value: forecast = value(t-24h) +
predicted change. In simple words, it learns a correction
to the baseline. Predicting absolute values failed badly in
testing here because the season shifts (temperature falls,
AQI rises into December) and the network cannot extrapolate
to levels it rarely saw in training. The change-from-yesterday
target adapts to the recent level automatically.
Values are normalised using train-period mean/std only.
Wind / rain / UV / AQI predictions are clipped at 0,
humidity to 0-100.

Training: 30 epochs, batch size 32, Adam optimiser,
hidden size 64, seed fixed at 42 so runs are repeatable.
CPU only - no GPU needed for a dataset this small.
"""
import json
import math
import random
from pathlib import Path

import pandas as pd
import torch
from torch import nn

RAW_FILE = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather_backfill.jsonl"
TARGETS = ["temperature_c", "humidity_pct", "wind_speed_ms",
           "rain_1h_mm", "uv_index", "aqi"]
TEST_FRACTION = 0.20
SEQ_LEN = 48
HORIZON = 24
EPOCHS = 30
BATCH = 32
HIDDEN = 64


def load():
    if not RAW_FILE.exists():
        print("FAIL: no backfill file yet:", RAW_FILE)
        print("Run python src/backfill.py first.")
        return None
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
    if not rows:
        print("FAIL: backfill file is empty:", RAW_FILE)
        return None
    return pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)


def scores(actual, predicted):
    pairs = [(a, p) for a, p in zip(actual, predicted)
             if pd.notna(a) and pd.notna(p)]
    n = len(pairs)
    mae = sum(abs(a - p) for a, p in pairs) / n
    rmse = math.sqrt(sum((a - p) ** 2 for a, p in pairs) / n)
    mean_actual = sum(a for a, _ in pairs) / n
    ss_tot = sum((a - mean_actual) ** 2 for a, _ in pairs)
    ss_res = sum((a - p) ** 2 for a, p in pairs)
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return n, mae, rmse, r2


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden, output_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, batch_first=True)
        self.head = nn.Linear(hidden, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def make_samples(values, hours, target_idx):
    """One sample per target hour: 48h input ending 24h before it."""
    xs, ys = [], []
    for t in target_idx:
        end = t - HORIZON  # last input hour index, inclusive
        start = end - SEQ_LEN + 1
        if start < 0:
            continue
        seq = values[start:end + 1]
        hour_col = hours[start:end + 1].reshape(-1, 1)
        xs.append(torch.cat([seq, hour_col], dim=1))
        # Target is the change from 24h ago, in normalised units.
        ys.append(values[t] - values[t - HORIZON])
    return torch.stack(xs), torch.stack(ys)


def main():
    random.seed(42)
    torch.manual_seed(42)

    df = load()
    if df is None:
        print("\nResult: LSTM FAIL - no data trained")
        return False

    split = int(len(df) * (1 - TEST_FRACTION))
    print(f"Records: {len(df)} hourly, Sep 1-Dec 8 backfill")
    print(f"Train: first {split} hours, Test: last {len(df) - split} hours "
          f"(same test hours as baseline.py)")
    print(f"Input: {SEQ_LEN}h sequence ending {HORIZON}h before target, "
          f"epochs={EPOCHS}\n")

    raw = df[TARGETS].astype(float)
    mean = raw.iloc[:split].mean()
    std = raw.iloc[:split].std().replace(0, 1)
    values = torch.tensor(((raw - mean) / std).to_numpy(),
                          dtype=torch.float32)
    local_hour = df["time_utc"].dt.tz_convert("Asia/Karachi").dt.hour
    hours = torch.tensor((local_hour / 23.0).to_numpy(),
                         dtype=torch.float32)

    x_train, y_train = make_samples(values, hours, range(split))
    x_test, y_test_norm = make_samples(values, hours,
                                       range(split, len(df)))
    print(f"Train samples: {len(x_train)}, Test samples: {len(x_test)}")

    model = LSTMModel(input_size=len(TARGETS) + 1,
                      hidden=HIDDEN, output_size=len(TARGETS))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(x_train))
        total_loss = 0.0
        for i in range(0, len(x_train), BATCH):
            idx = order[i:i + BATCH]
            optimiser.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(idx)
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            print(f"Epoch {epoch + 1}/{EPOCHS} "
                  f"train loss {total_loss / len(x_train):.4f}")

    model.eval()
    with torch.no_grad():
        predicted_norm = model(x_test).numpy()
    lag24 = df[TARGETS].iloc[split - HORIZON:len(df) - HORIZON].to_numpy()
    predicted = lag24 + predicted_norm * std.to_numpy()
    actual = df[TARGETS].iloc[split:].to_numpy()

    print(f"\n{'Target':<16} {'MAE':>8} {'RMSE':>8} {'R2':>8}")
    for j, target in enumerate(TARGETS):
        preds = predicted[:, j].tolist()
        if target == "humidity_pct":
            preds = [min(100.0, max(0.0, p)) for p in preds]
        elif target in ("wind_speed_ms", "rain_1h_mm", "uv_index", "aqi"):
            preds = [max(0.0, p) for p in preds]
        n, mae, rmse, r2 = scores(actual[:, j].tolist(), preds)
        print(f"{target:<16} {mae:8.2f} {rmse:8.2f} {r2:8.3f}  (n={n})")

    print("\nResult: LSTM PASS - LSTM scored on test hours")
    return True


if __name__ == "__main__":
    main()
