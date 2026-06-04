# Air Quality Index (AQI) Forecast — Random Forest

A full end-to-end machine learning pipeline that forecasts Air Quality Index
using a **Random Forest Regressor** trained on pollutant concentrations and
meteorological data.

---

## Project Structure

```
aqi_forecast/
├── data_generator.py       # Generates realistic synthetic AQI dataset
├── eda.py                  # Exploratory Data Analysis (8 plots)
├── feature_engineering.py  # Lag, rolling, calendar, interaction features
├── model.py                # Random Forest training, evaluation, plots
├── pipeline.py             # Master runner (end-to-end)
├── predict.py              # Inference on new / recent data
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Full pipeline (EDA + train + evaluate + plots)
python pipeline.py

# Skip hyperparameter search (much faster)
python pipeline.py --no-tune

# Skip EDA (faster iteration)
python pipeline.py --no-tune --skip-eda

# Predict next 24 hours
python predict.py

# Predict next 48 hours
python predict.py --hours 48
```

---

## Dataset

3 years of synthetic hourly data (2021–2023), ~26,000 rows.

| Column        | Description                        | Unit     |
|---------------|------------------------------------|----------|
| PM2.5         | Fine particulate matter            | µg/m³    |
| PM10          | Coarse particulate matter          | µg/m³    |
| NO2           | Nitrogen dioxide                   | µg/m³    |
| SO2           | Sulfur dioxide                     | µg/m³    |
| CO            | Carbon monoxide                    | mg/m³    |
| O3            | Ozone                              | µg/m³    |
| temperature   | Air temperature                    | °C       |
| humidity      | Relative humidity                  | %        |
| wind_speed    | Wind speed                         | m/s      |
| pressure      | Atmospheric pressure               | hPa      |
| **AQI**       | **Target — US EPA AQI**            | 0–500    |

---

## Feature Engineering

| Group             | Features                                          |
|-------------------|---------------------------------------------------|
| Lag features      | AQI & PM2.5 at t-1, t-3, t-6, t-12, t-24         |
| Rolling stats     | 3h / 6h / 24h rolling mean & std                 |
| Calendar          | hour sin/cos, month sin/cos, rush-hour flag       |
| Interaction       | temp×humidity, wind×PM2.5                        |
| Pollutant ratios  | PM2.5/PM10, NOx proxy                             |
| Season (one-hot)  | Winter, Spring, Summer, Autumn                   |

Total: ~45 features

---

## Model

**Random Forest Regressor** with `RandomizedSearchCV` over:

```python
{
  "n_estimators":      [100, 200, 300, 400],
  "max_depth":         [10, 15, 20, 25, None],
  "min_samples_split": [2, 5, 10],
  "min_samples_leaf":  [1, 2, 4],
  "max_features":      ["sqrt", "log2", 0.5],
}
```

Cross-validation uses `TimeSeriesSplit` to respect temporal ordering.

---

## Typical Results

| Metric | Value        |
|--------|-------------|
| MAE    | ~3–5 AQI pts |
| RMSE   | ~5–8 AQI pts |
| R²     | ~0.98+       |
| MAPE   | ~4–7%        |

---

## AQI Scale (US EPA)

| AQI Range | Category                          |
|-----------|-----------------------------------|
| 0–50      | 🟢 Good                           |
| 51–100    | 🟡 Moderate                       |
| 101–150   | 🟠 Unhealthy for Sensitive Groups |
| 151–200   | 🔴 Unhealthy                      |
| 201–300   | 🟣 Very Unhealthy                 |
| 301–500   | ⚫ Hazardous                      |

---

## Extending the Project

- **Real data**: Replace `data_generator.py` with an OpenAQ or EPA AQS API loader.
- **XGBoost / LightGBM**: Swap `RandomForestRegressor` in `model.py`.
- **LSTM**: Use the engineered features with a Keras sequence model.
- **Dashboard**: Wrap `predict.py` in a Streamlit or FastAPI app.
