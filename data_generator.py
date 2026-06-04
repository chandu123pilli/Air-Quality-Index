"""
AQI Dataset Generator
======================
Generates a realistic synthetic Air Quality Index dataset with:
  - 3 years of hourly readings (2021-2023)
  - Pollutants: PM2.5, PM10, NO2, SO2, CO, O3
  - Meteorological features: temperature, humidity, wind speed, pressure
  - Temporal features: hour, day, month, season, weekday
  - Realistic seasonal, diurnal, and weekend patterns
  - Correlated noise for realism
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_aqi_dataset(
    start: str = "2021-01-01",
    end: str = "2023-12-31",
    freq: str = "h",
    seed: int = 42,
    save_path: str = "data/aqi_dataset.csv",
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, end=end, freq=freq)
    n = len(idx)

    hour    = idx.hour
    month   = idx.month
    weekday = idx.dayofweek          # 0=Mon … 6=Sun
    year    = idx.year

    # ── Seasonal cycle (pollution peaks in winter) ──
    season_cycle = 30 * np.sin(2 * np.pi * (month - 1) / 12 + np.pi)

    # ── Diurnal cycle (rush-hour peaks at 8 AM and 6 PM) ──
    diurnal = (
        20 * np.exp(-0.5 * ((hour - 8) / 2) ** 2) +
        15 * np.exp(-0.5 * ((hour - 18) / 2) ** 2)
    )

    # ── Weekend effect (lower traffic pollution) ──
    weekend_penalty = np.where(weekday >= 5, -10, 0)

    # ── Year-over-year slight improvement ──
    year_trend = -5 * (year - 2021)

    # ── Base PM2.5 ──
    pm25_base = 45 + season_cycle + diurnal + weekend_penalty + year_trend
    pm25 = np.clip(pm25_base + rng.normal(0, 8, n), 2, 300).round(1)

    # ── PM10 correlated with PM2.5 ──
    pm10 = np.clip(pm25 * 1.6 + rng.normal(0, 10, n), 5, 500).round(1)

    # ── NO2: traffic-driven, strong diurnal ──
    no2 = np.clip(
        25 + 0.4 * diurnal + season_cycle * 0.3 + weekend_penalty * 0.5 +
        rng.normal(0, 6, n), 1, 200
    ).round(1)

    # ── SO2: industrial, less diurnal ──
    so2 = np.clip(
        10 + season_cycle * 0.15 + rng.normal(0, 4, n), 0.5, 100
    ).round(1)

    # ── CO (mg/m³): traffic peaks ──
    co = np.clip(
        0.8 + 0.02 * diurnal + rng.normal(0, 0.2, n), 0.1, 10
    ).round(2)

    # ── O3: photochemical, peaks midday in summer ──
    o3_diurnal = 30 * np.exp(-0.5 * ((hour - 13) / 3) ** 2)
    o3_summer  = 20 * np.clip(np.sin(np.pi * (month - 1) / 11), 0, None)
    o3 = np.clip(o3_diurnal + o3_summer + rng.normal(0, 8, n), 0, 180).round(1)

    # ── Meteorological features ──
    temp_base = 15 + 15 * np.sin(2 * np.pi * (month - 3) / 12)
    temp_diurnal = 5 * np.sin(2 * np.pi * (hour - 6) / 24)
    temperature = (temp_base + temp_diurnal + rng.normal(0, 2, n)).round(1)

    # Humidity inversely correlated with temperature
    humidity = np.clip(
        80 - 0.8 * temperature + rng.normal(0, 8, n), 20, 100
    ).round(1)

    wind_speed = np.clip(
        3 + rng.exponential(2, n) + 1 * np.sin(2 * np.pi * month / 12), 0, 25
    ).round(1)

    pressure = np.clip(
        1013 + 5 * np.sin(2 * np.pi * month / 12) + rng.normal(0, 3, n), 980, 1040
    ).round(1)

    # ── AQI calculation (US EPA sub-index formula, simplified) ──
    def aqi_from_pm25(pm):
        # Breakpoints: (C_low, C_high, I_low, I_high)
        bp = [
            (0.0,  12.0,   0,  50),
            (12.1, 35.4,  51, 100),
            (35.5, 55.4, 101, 150),
            (55.5, 150.4,151, 200),
            (150.5,250.4,201, 300),
            (250.5,500.4,301, 500),
        ]
        result = np.zeros(len(pm))
        for c_lo, c_hi, i_lo, i_hi in bp:
            mask = (pm >= c_lo) & (pm <= c_hi)
            result[mask] = (
                (i_hi - i_lo) / (c_hi - c_lo) * (pm[mask] - c_lo) + i_lo
            )
        return np.clip(result, 0, 500).round(0).astype(int)

    aqi = aqi_from_pm25(pm25)

    # ── AQI category ──
    def aqi_category(a):
        cats = []
        for v in a:
            if v <= 50:    cats.append("Good")
            elif v <= 100: cats.append("Moderate")
            elif v <= 150: cats.append("Unhealthy for Sensitive Groups")
            elif v <= 200: cats.append("Unhealthy")
            elif v <= 300: cats.append("Very Unhealthy")
            else:          cats.append("Hazardous")
        return cats

    df = pd.DataFrame({
        "datetime":    idx,
        "year":        year,
        "month":       month,
        "day":         idx.day,
        "hour":        hour,
        "weekday":     weekday,
        "is_weekend":  (weekday >= 5).astype(int),
        "season":      pd.cut(month, bins=[0,3,6,9,12],
                              labels=["Winter","Spring","Summer","Autumn"],
                              include_lowest=True),
        "PM2.5":       pm25,
        "PM10":        pm10,
        "NO2":         no2,
        "SO2":         so2,
        "CO":          co,
        "O3":          o3,
        "temperature": temperature,
        "humidity":    humidity,
        "wind_speed":  wind_speed,
        "pressure":    pressure,
        "AQI":         aqi,
        "AQI_category": aqi_category(aqi),
    })

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[DataGen] Dataset saved → {save_path}  ({len(df):,} rows, {df.shape[1]} cols)")
    return df


if __name__ == "__main__":
    df = generate_aqi_dataset()
    print(df.head())
    print("\nAQI Category distribution:")
    print(df["AQI_category"].value_counts())
