"""
AQI Forecast – Full Pipeline
==============================
Runs end-to-end:
  1. Generate (or load) dataset
  2. EDA
  3. Feature engineering
  4. Train Random Forest (with optional hyperparameter tuning)
  5. Evaluate on hold-out test set
  6. Generate all model plots
  7. Save model

Usage
-----
    python pipeline.py                   # full run with tuning
    python pipeline.py --no-tune         # skip hyperparameter search
    python pipeline.py --skip-eda        # skip EDA plots (faster)
    python pipeline.py --no-tune --skip-eda
"""

import argparse
import time
import numpy as np
import pandas as pd
from pathlib import Path

from data_generator    import generate_aqi_dataset
from eda               import run_eda
from feature_engineering import build_features, print_feature_summary
from model import (
    temporal_split, train_random_forest, evaluate,
    plot_feature_importance, plot_predictions,
    plot_residuals, plot_error_by_category,
    save_model,
)


def main(tune: bool = True, skip_eda: bool = False) -> None:
    t0 = time.time()
    print("\n" + "=" * 60)
    print("  AQI FORECAST – Random Forest Pipeline")
    print("=" * 60)

    # ── 1. Data ────────────────────────────────────────────────────────────
    data_path = Path("data/aqi_dataset.csv")
    if data_path.exists():
        print(f"\n[Data]  Loading existing dataset from {data_path}")
        df = pd.read_csv(data_path, parse_dates=["datetime"])
    else:
        print("\n[Data]  Generating synthetic AQI dataset …")
        df = generate_aqi_dataset(save_path=str(data_path))

    # ── 2. EDA ─────────────────────────────────────────────────────────────
    if not skip_eda:
        run_eda(df)
    else:
        print("\n[EDA]   Skipped (--skip-eda)")

    # ── 3. Feature Engineering ─────────────────────────────────────────────
    print("\n[FeatEng]  Building features …")
    df_feat, feature_names = build_features(df)
    print_feature_summary(df_feat, feature_names)

    # ── 4. Train / Test Split ──────────────────────────────────────────────
    print("\n[Split]  Splitting data …")
    X_train, X_test, y_train, y_test, train_df, test_df = temporal_split(
        df_feat, feature_names
    )

    # ── 5. Train Model ─────────────────────────────────────────────────────
    print(f"\n[Model]  Training Random Forest  (tune={tune}) …")
    model = train_random_forest(X_train, y_train, tune=tune, n_iter=15)

    # ── 6. Evaluate ────────────────────────────────────────────────────────
    print("\n[Eval]  Performance:")
    train_pred = model.predict(X_train)
    test_pred  = model.predict(X_test)
    train_metrics = evaluate(y_train, train_pred, "Train")
    test_metrics  = evaluate(y_test,  test_pred,  "Test ")

    # ── 7. Plots ───────────────────────────────────────────────────────────
    print("\n[Plots]  Generating model plots …")
    plot_feature_importance(model, feature_names, top_n=20)
    plot_predictions(y_test, test_pred, test_df["datetime"].values)
    plot_residuals(y_test, test_pred)
    plot_error_by_category(y_test, test_pred)

    # ── 8. Save ────────────────────────────────────────────────────────────
    save_model(model, feature_names)

    # ── 9. Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print("  FINAL RESULTS (Test Set)")
    print("=" * 60)
    print(f"  MAE  : {test_metrics['MAE']:.2f}  AQI points")
    print(f"  RMSE : {test_metrics['RMSE']:.2f}  AQI points")
    print(f"  R²   : {test_metrics['R2']:.4f}")
    print(f"  MAPE : {test_metrics['MAPE']:.2f}%")
    print(f"  Q-table states explored : {len(model.estimators_)} trees")
    print(f"  Total runtime           : {elapsed:.1f}s")
    print("=" * 60)
    print("\n  Outputs:")
    print("    data/aqi_dataset.csv")
    print("    models/rf_aqi.pkl")
    print("    plots/eda/         (8 EDA plots)")
    print("    plots/model/       (4 model plots)")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AQI Forecast Pipeline")
    parser.add_argument("--no-tune",   action="store_true", help="Skip hyperparameter search")
    parser.add_argument("--skip-eda",  action="store_true", help="Skip EDA visualisations")
    args = parser.parse_args()
    main(tune=not args.no_tune, skip_eda=args.skip_eda)
