"""
Feature Engineering
====================
Transforms the raw AQI dataset into a model-ready feature matrix.

Engineered features
--------------------
  Lag features       : AQI at t-1, t-3, t-6, t-12, t-24 hours
  Rolling statistics : 3h / 6h / 24h rolling mean and std of AQI & PM2.5
  Calendar flags     : rush-hour indicator, day-of-year, quarter
  Interaction terms  : temp × humidity, wind × PM2.5
  Pollutant ratios   : PM2.5/PM10, NOx proxy
"""

import pandas as pd
import numpy as np


FEATURE_COLS: list[str] = []   # populated by build_features()


def build_features(df: pd.DataFrame, target: str = "AQI") -> tuple[pd.DataFrame, list[str]]:
    """
    Engineer all features and return (feature_df, feature_names).

    Parameters
    ----------
    df     : raw dataframe (must contain all pollutant + meteo columns)
    target : column to predict (kept in output but not in feature_names)

    Returns
    -------
    df_feat        : DataFrame with original + engineered columns (NaN rows dropped)
    feature_names  : list of input feature column names
    """
    df = df.copy().sort_values("datetime").reset_index(drop=True)

    # ── 1. Lag features ──────────────────────────────────────────────────────
    for lag in [1, 3, 6, 12, 24]:
        df[f"AQI_lag_{lag}h"]   = df["AQI"].shift(lag)
        df[f"PM25_lag_{lag}h"]  = df["PM2.5"].shift(lag)

    # ── 2. Rolling statistics ────────────────────────────────────────────────
    for window in [3, 6, 24]:
        df[f"AQI_roll_mean_{window}h"]  = df["AQI"].shift(1).rolling(window).mean()
        df[f"AQI_roll_std_{window}h"]   = df["AQI"].shift(1).rolling(window).std()
        df[f"PM25_roll_mean_{window}h"] = df["PM2.5"].shift(1).rolling(window).mean()

    # ── 3. Calendar features ─────────────────────────────────────────────────
    df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"]   = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"]   = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    df["day_of_year"] = df["datetime"].dt.dayofyear
    df["quarter"]     = df["datetime"].dt.quarter
    df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)

    # ── 4. Interaction terms ─────────────────────────────────────────────────
    df["temp_x_humidity"]  = df["temperature"] * df["humidity"]
    df["wind_x_pm25"]      = df["wind_speed"]  * df["PM2.5"]

    # ── 5. Pollutant ratios ───────────────────────────────────────────────────
    df["PM25_PM10_ratio"]  = (df["PM2.5"] / df["PM10"].replace(0, np.nan)).fillna(0)
    df["NOx_proxy"]        = df["NO2"] + df["CO"] * 10

    # ── 6. Season encoding (one-hot) ──────────────────────────────────────────
    df = pd.get_dummies(df, columns=["season"], prefix="season", drop_first=False)
    for col in ["season_Winter","season_Spring","season_Summer","season_Autumn"]:
        if col not in df.columns:
            df[col] = 0

    # ── Drop rows with NaNs introduced by lags/rolling ───────────────────────
    df = df.dropna().reset_index(drop=True)

    # ── Build feature list ───────────────────────────────────────────────────
    exclude = {
        "datetime", target, "AQI_category",
        "year",          # leaks future info in some setups; keep month/day
    }
    feature_names = [c for c in df.columns if c not in exclude
                     and df[c].dtype in [np.float64, np.int64, np.uint8,
                                         np.float32, np.int32, bool, int, float]]

    print(f"[FeatEng] {len(feature_names)} features  |  {len(df):,} samples after lag/roll drop")
    return df, feature_names


def print_feature_summary(df: pd.DataFrame, feature_names: list[str]) -> None:
    groups = {
        "Raw pollutants"     : [f for f in feature_names if f in
                                 ["PM2.5","PM10","NO2","SO2","CO","O3"]],
        "Meteorology"        : [f for f in feature_names if f in
                                 ["temperature","humidity","wind_speed","pressure"]],
        "Lag features"       : [f for f in feature_names if "lag"  in f],
        "Rolling features"   : [f for f in feature_names if "roll" in f],
        "Calendar features"  : [f for f in feature_names if any(x in f for x in
                                 ["hour","month","day","quarter","rush","weekend"])],
        "Interaction/ratio"  : [f for f in feature_names if any(x in f for x in
                                 ["_x_","ratio","proxy","season"])],
    }
    print("\n  Feature groups:")
    for grp, cols in groups.items():
        print(f"    {grp:<22} ({len(cols):2d}): {', '.join(cols[:6])}"
              + (" …" if len(cols) > 6 else ""))


if __name__ == "__main__":
    import pandas as pd
    df = pd.read_csv("data/aqi_dataset.csv", parse_dates=["datetime"])
    df_feat, feats = build_features(df)
    print_feature_summary(df_feat, feats)
    print(f"\n  Sample (first 3 rows, first 8 features):")
    print(df_feat[feats[:8]].head(3).to_string())
