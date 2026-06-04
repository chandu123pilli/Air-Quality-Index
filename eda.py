"""
Exploratory Data Analysis (EDA)
=================================
Generates a rich set of visualisations and a printed statistical summary for
the AQI dataset.

Plots produced
--------------
  1. AQI distribution (histogram + KDE)
  2. AQI category pie chart
  3. Seasonal AQI box plots
  4. Hourly AQI heatmap (hour × month)
  5. Pollutant correlation heatmap
  6. PM2.5 vs AQI scatter (coloured by category)
  7. Monthly average AQI trend line
  8. Weekend vs weekday AQI comparison

All plots are saved to  plots/eda/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path


# ── Palette ──────────────────────────────────────────────────────────────────
AQI_COLORS = {
    "Good":                              "#00e400",
    "Moderate":                          "#ffff00",
    "Unhealthy for Sensitive Groups":    "#ff7e00",
    "Unhealthy":                         "#ff0000",
    "Very Unhealthy":                    "#8f3f97",
    "Hazardous":                         "#7e0023",
}

PLOT_DIR = Path("plots/eda")
sns.set_theme(style="whitegrid", palette="muted")


def _save(fig, name: str) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [EDA] saved → {path}")


# ── Individual plot functions ─────────────────────────────────────────────────

def plot_aqi_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("AQI Distribution", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.hist(df["AQI"], bins=60, color="#3498db", edgecolor="white", alpha=0.85)
    ax.axvline(df["AQI"].mean(),  color="red",    linestyle="--", label=f"Mean={df['AQI'].mean():.0f}")
    ax.axvline(df["AQI"].median(),color="orange", linestyle="--", label=f"Median={df['AQI'].median():.0f}")
    ax.set_xlabel("AQI"); ax.set_ylabel("Frequency")
    ax.set_title("Histogram + Mean/Median"); ax.legend()

    counts = df["AQI_category"].value_counts()
    colors = [AQI_COLORS.get(c, "#aaa") for c in counts.index]
    axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%",
                colors=colors, startangle=140, textprops={"fontsize": 8})
    axes[1].set_title("Category Breakdown")
    _save(fig, "01_aqi_distribution.png")


def plot_seasonal_boxplot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["Winter", "Spring", "Summer", "Autumn"]
    season_data = [df[df["season"] == s]["AQI"].values for s in order]
    bp = ax.boxplot(season_data, labels=order, patch_artist=True, notch=True,
                    medianprops={"color": "black", "linewidth": 2})
    colors = ["#74b9ff", "#55efc4", "#ffeaa7", "#fab1a0"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_title("AQI Distribution by Season", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season"); ax.set_ylabel("AQI")
    ax.grid(axis="y", alpha=0.4)
    _save(fig, "02_seasonal_boxplot.png")


def plot_hourly_heatmap(df: pd.DataFrame) -> None:
    pivot = df.groupby(["hour", "month"])["AQI"].mean().unstack()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.3,
                cbar_kws={"label": "Mean AQI"},
                xticklabels=["Jan","Feb","Mar","Apr","May","Jun",
                              "Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_title("Mean AQI by Hour of Day × Month", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Hour of Day")
    _save(fig, "03_hourly_heatmap.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    features = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3",
                "temperature", "humidity", "wind_speed", "pressure", "AQI"]
    corr = df[features].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, ax=ax, annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Pollutant & Meteorology Correlation Matrix",
                 fontsize=13, fontweight="bold")
    _save(fig, "04_correlation_heatmap.png")


def plot_pm25_vs_aqi(df: pd.DataFrame) -> None:
    sample = df.sample(3000, random_state=42)
    fig, ax = plt.subplots(figsize=(9, 6))
    for cat, grp in sample.groupby("AQI_category"):
        ax.scatter(grp["PM2.5"], grp["AQI"], c=AQI_COLORS.get(cat, "#aaa"),
                   label=cat, alpha=0.5, s=10, edgecolors="none")
    ax.set_xlabel("PM2.5 (µg/m³)"); ax.set_ylabel("AQI")
    ax.set_title("PM2.5 vs AQI (coloured by category)", fontsize=13, fontweight="bold")
    ax.legend(markerscale=3, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    _save(fig, "05_pm25_vs_aqi.png")


def plot_monthly_trend(df: pd.DataFrame) -> None:
    monthly = df.groupby(["year", "month"])["AQI"].mean().reset_index()
    monthly["date"] = pd.to_datetime(monthly[["year","month"]].assign(day=1))
    fig, ax = plt.subplots(figsize=(13, 5))
    for year, grp in monthly.groupby("year"):
        ax.plot(grp["date"], grp["AQI"], marker="o", markersize=4, label=str(year))
    ax.set_title("Monthly Average AQI Trend (2021-2023)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Mean AQI")
    ax.xaxis.set_major_formatter(
        plt.matplotlib.dates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(); ax.grid(alpha=0.3)
    _save(fig, "06_monthly_trend.png")


def plot_weekend_vs_weekday(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Weekend vs Weekday AQI", fontsize=13, fontweight="bold")

    # Box plot
    ax = axes[0]
    data_wd = df[df["is_weekend"] == 0]["AQI"]
    data_we = df[df["is_weekend"] == 1]["AQI"]
    bp = ax.boxplot([data_wd, data_we], labels=["Weekday", "Weekend"],
                    patch_artist=True, notch=True,
                    medianprops={"color":"black","linewidth":2})
    bp["boxes"][0].set_facecolor("#74b9ff")
    bp["boxes"][1].set_facecolor("#fd79a8")
    ax.set_ylabel("AQI"); ax.grid(axis="y", alpha=0.4)

    # Hourly profile
    ax2 = axes[1]
    for label, mask in [("Weekday", df["is_weekend"]==0), ("Weekend", df["is_weekend"]==1)]:
        hourly = df[mask].groupby("hour")["AQI"].mean()
        ax2.plot(hourly, marker="o", markersize=4, label=label)
    ax2.set_xlabel("Hour of Day"); ax2.set_ylabel("Mean AQI")
    ax2.set_title("Hourly AQI Profile")
    ax2.legend(); ax2.grid(alpha=0.3)
    _save(fig, "07_weekend_vs_weekday.png")


def plot_pollutant_distributions(df: pd.DataFrame) -> None:
    pollutants = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Pollutant Distributions", fontsize=13, fontweight="bold")
    palette = ["#3498db","#e74c3c","#2ecc71","#f39c12","#9b59b6","#1abc9c"]
    for ax, col, color in zip(axes.flat, pollutants, palette):
        ax.hist(df[col], bins=50, color=color, edgecolor="white", alpha=0.85)
        ax.set_title(col); ax.set_xlabel("Concentration"); ax.set_ylabel("Count")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, "08_pollutant_distributions.png")


# ── Master EDA runner ─────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # Statistical summary
    print(f"\n  Shape          : {df.shape}")
    print(f"  Date range     : {df['datetime'].min()}  →  {df['datetime'].max()}")
    print(f"  Missing values : {df.isnull().sum().sum()}")
    print(f"\n  AQI stats:")
    print(df["AQI"].describe().to_string(dtype=False))
    print(f"\n  Category counts:")
    print(df["AQI_category"].value_counts().to_string())

    print("\n  Generating plots …")
    plot_aqi_distribution(df)
    plot_seasonal_boxplot(df)
    plot_hourly_heatmap(df)
    plot_correlation_heatmap(df)
    plot_pm25_vs_aqi(df)
    plot_monthly_trend(df)
    plot_weekend_vs_weekday(df)
    plot_pollutant_distributions(df)
    print(f"\n  All EDA plots saved to  {PLOT_DIR}/")


if __name__ == "__main__":
    df = pd.read_csv("data/aqi_dataset.csv", parse_dates=["datetime"])
    run_eda(df)
