"""
Random Forest AQI Forecasting Model
=====================================
  - Temporal train/test split (last 6 months = test)
  - Hyperparameter tuning via RandomizedSearchCV
  - Evaluation: MAE, RMSE, R², MAPE
  - Feature importance analysis
  - Model persistence (joblib)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings("ignore")

MODEL_DIR = Path("models")
PLOT_DIR  = Path("plots/model")
sns.set_theme(style="whitegrid")


# ── Evaluation helpers ────────────────────────────────────────────────────────

def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate(y_true, y_pred, split_name: str = "") -> dict:
    metrics = {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2":   r2_score(y_true, y_pred),
        "MAPE": mape(np.array(y_true), np.array(y_pred)),
    }
    label = f"  [{split_name}]" if split_name else " "
    print(f"{label}  MAE={metrics['MAE']:.2f}  RMSE={metrics['RMSE']:.2f}"
          f"  R²={metrics['R2']:.4f}  MAPE={metrics['MAPE']:.2f}%")
    return metrics


# ── Train / Test split ────────────────────────────────────────────────────────

def temporal_split(df: pd.DataFrame, feature_names: list[str],
                   target: str = "AQI", test_months: int = 6):
    """Split by time: last `test_months` months become the test set."""
    cutoff = df["datetime"].max() - pd.DateOffset(months=test_months)
    train  = df[df["datetime"] <= cutoff]
    test   = df[df["datetime"] >  cutoff]

    X_train = train[feature_names].values
    y_train = train[target].values
    X_test  = test[feature_names].values
    y_test  = test[target].values

    print(f"[Split]  Train: {len(train):,} rows "
          f"({train['datetime'].min().date()} → {train['datetime'].max().date()})")
    print(f"[Split]  Test : {len(test):,} rows  "
          f"({test['datetime'].min().date()} → {test['datetime'].max().date()})")
    return X_train, X_test, y_train, y_test, train, test


# ── Model training ────────────────────────────────────────────────────────────

def train_random_forest(
    X_train, y_train,
    tune: bool = True,
    n_iter: int = 20,
    cv_folds: int = 3,
    seed: int = 42,
) -> RandomForestRegressor:

    base_params = dict(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )

    if tune:
        param_dist = {
            "n_estimators":      [100, 200, 300, 400],
            "max_depth":         [10, 15, 20, 25, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf":  [1, 2, 4],
            "max_features":      ["sqrt", "log2", 0.5],
        }
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        search = RandomizedSearchCV(
            RandomForestRegressor(n_jobs=-1, random_state=seed),
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="neg_mean_absolute_error",
            cv=tscv,
            verbose=1,
            random_state=seed,
            n_jobs=-1,
        )
        print("[Model]  Running RandomizedSearchCV …")
        search.fit(X_train, y_train)
        print(f"[Model]  Best params: {search.best_params_}")
        print(f"[Model]  Best CV MAE: {-search.best_score_:.2f}")
        return search.best_estimator_
    else:
        model = RandomForestRegressor(**base_params)
        model.fit(X_train, y_train)
        return model


# ── Visualisations ────────────────────────────────────────────────────────────

def _save(fig, name: str) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] saved → {path}")


def plot_feature_importance(model, feature_names: list[str], top_n: int = 20) -> None:
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    top = imp.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, top_n))
    top[::-1].plot(kind="barh", ax=ax, color=colors[::-1])
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance (Mean Decrease in Impurity)")
    ax.grid(axis="x", alpha=0.4)
    _save(fig, "01_feature_importance.png")


def plot_predictions(y_true, y_pred, dates, n_days: int = 7) -> None:
    n = n_days * 24
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle("Random Forest AQI Predictions", fontsize=14, fontweight="bold")

    # Time-series zoom
    ax = axes[0]
    ax.plot(dates[:n], y_true[:n],  label="Actual AQI",    color="#2c3e50", linewidth=1.6)
    ax.plot(dates[:n], y_pred[:n],  label="Predicted AQI", color="#e74c3c",
            linewidth=1.4, linestyle="--", alpha=0.85)
    ax.set_title(f"First {n_days} Days of Test Set")
    ax.set_xlabel("Date"); ax.set_ylabel("AQI")
    ax.legend(); ax.grid(alpha=0.3)

    # Scatter: actual vs predicted
    ax2 = axes[1]
    ax2.scatter(y_true, y_pred, alpha=0.3, s=6, color="#3498db", edgecolors="none")
    lims = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
    ax2.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    ax2.set_xlabel("Actual AQI"); ax2.set_ylabel("Predicted AQI")
    ax2.set_title("Actual vs Predicted (full test set)")
    ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, "02_predictions.png")


def plot_residuals(y_true, y_pred) -> None:
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Residual Analysis", fontsize=13, fontweight="bold")

    axes[0].hist(residuals, bins=60, color="#9b59b6", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="red", linestyle="--")
    axes[0].set_title("Residual Distribution")
    axes[0].set_xlabel("Residual (Actual − Predicted)")

    axes[1].scatter(y_pred, residuals, alpha=0.2, s=5, color="#1abc9c", edgecolors="none")
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Predicted AQI"); axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals vs Predicted")
    axes[1].grid(alpha=0.3)
    _save(fig, "03_residuals.png")


def plot_error_by_category(y_true, y_pred) -> None:
    def cat(v):
        if v <= 50:    return "Good"
        elif v <= 100: return "Moderate"
        elif v <= 150: return "USG"
        elif v <= 200: return "Unhealthy"
        else:          return "Very Unhealthy+"

    result = pd.DataFrame({"actual": y_true, "pred": y_pred})
    result["category"] = result["actual"].apply(cat)
    result["abs_error"] = np.abs(result["actual"] - result["pred"])
    order = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy+"]

    fig, ax = plt.subplots(figsize=(10, 5))
    grp = result.groupby("category")["abs_error"]
    means = grp.mean().reindex(order, fill_value=0)
    stds  = grp.std().reindex(order, fill_value=0)
    colors = ["#00e400","#ffcc00","#ff7e00","#ff0000","#8f3f97"]
    ax.bar(order, means, yerr=stds, capsize=5, color=colors, edgecolor="white", alpha=0.9)
    ax.set_title("Mean Absolute Error by AQI Category", fontsize=13, fontweight="bold")
    ax.set_xlabel("AQI Category"); ax.set_ylabel("MAE")
    ax.grid(axis="y", alpha=0.4)
    _save(fig, "04_error_by_category.png")


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(model, feature_names: list[str], path: str = "models/rf_aqi.pkl") -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names}, path)
    print(f"[Model]  Saved → {path}")


def load_model(path: str = "models/rf_aqi.pkl"):
    data = joblib.load(path)
    return data["model"], data["features"]
