"""
Inference / Prediction Script
================================
Load the trained model and predict AQI for the next N hours
given the most recent rows of the dataset.

Usage
-----
    python predict.py                    # forecast next 24 hours
    python predict.py --hours 48
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from model import load_model
from feature_engineering import build_features


AQI_BANDS = [
    (50,  "Good",                           "🟢"),
    (100, "Moderate",                        "🟡"),
    (150, "Unhealthy for Sensitive Groups",  "🟠"),
    (200, "Unhealthy",                       "🔴"),
    (300, "Very Unhealthy",                  "🟣"),
    (500, "Hazardous",                       "⚫"),
]


def aqi_label(value: float) -> tuple[str, str]:
    for threshold, label, emoji in AQI_BANDS:
        if value <= threshold:
            return label, emoji
    return "Hazardous", "⚫"


def predict_next_hours(hours: int = 24, model_path: str = "models/rf_aqi.pkl") -> None:
    if not Path(model_path).exists():
        print(f"  Model not found at '{model_path}'. Run pipeline.py first.")
        return

    model, feature_names = load_model(model_path)

    # Load and feature-engineer the full dataset
    df = pd.read_csv("data/aqi_dataset.csv", parse_dates=["datetime"])
    df_feat, _ = build_features(df)

    # Use the last `hours` rows as our "live" window
    window = df_feat.tail(hours).copy().reset_index(drop=True)
    X = window[feature_names].values
    preds = model.predict(X).round(0).astype(int)

    print(f"\n  AQI Forecast — next {hours} hours")
    print(f"  {'Hour':<6}  {'Datetime':<20}  {'Pred AQI':>8}  Category")
    print("  " + "-" * 65)
    for i, (pred, (_, row)) in enumerate(zip(preds, window.iterrows())):
        label, emoji = aqi_label(pred)
        dt = pd.to_datetime(row["datetime"]) + pd.Timedelta(hours=len(window) - hours + i + 1)
        print(f"  {i+1:<6}  {str(dt):<20}  {pred:>8}  {emoji} {label}")

    avg = preds.mean()
    label, emoji = aqi_label(avg)
    print(f"\n  Average forecast AQI: {avg:.0f}  →  {emoji} {label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--model", type=str, default="models/rf_aqi.pkl")
    args = parser.parse_args()
    predict_next_hours(args.hours, args.model)
