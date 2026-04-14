# src/forecast.py
# Recursive multi-step forecasting for next N hours

import pandas as pd
import numpy as np
from src.features import FEATURE_COLS, TARGET


def generate_forecast(model, df: pd.DataFrame, hours: int = 48) -> pd.DataFrame:
    """
    Iteratively predict the next `hours` hours of energy consumption.
    Each prediction is fed back as input for the next step (recursive strategy).

    Args:
        model   : trained sklearn model
        df      : full feature-engineered DataFrame (history)
        hours   : how many future hours to predict

    Returns:
        forecast_df : DataFrame with DatetimeIndex and column 'energy_kwh'
    """
    print(f"[Forecast] Generating {hours}-hour forecast ...")

    # Keep a rolling buffer of the last 200 known values
    history = df[TARGET].values[-200:].tolist()

    current_dt   = df.index[-1]
    forecast_rows = []

    for _ in range(hours):
        current_dt += pd.Timedelta(hours=1)
        h  = current_dt.hour
        dw = current_dt.dayofweek
        m  = current_dt.month

        row = {
            'hour'            : h,
            'day_of_week'     : dw,
            'month'           : m,
            'is_weekend'      : int(dw >= 5),
            'quarter'         : current_dt.quarter,
            'hour_sin'        : np.sin(2 * np.pi * h / 24),
            'hour_cos'        : np.cos(2 * np.pi * h / 24),
            'dow_sin'         : np.sin(2 * np.pi * dw / 7),
            'dow_cos'         : np.cos(2 * np.pi * dw / 7),
            'lag_1h'          : history[-1],
            'lag_2h'          : history[-2],
            'lag_3h'          : history[-3],
            'lag_24h'         : history[-24]  if len(history) >= 24  else history[-1],
            'lag_48h'         : history[-48]  if len(history) >= 48  else history[-1],
            'lag_168h'        : history[-168] if len(history) >= 168 else history[-1],
            'rolling_mean_3h' : np.mean(history[-3:]),
            'rolling_mean_24h': np.mean(history[-24:]),
            'rolling_std_24h' : np.std(history[-24:]),
            'rolling_mean_7d' : np.mean(history[-168:]) if len(history) >= 168 else np.mean(history),
            'rolling_max_24h' : np.max(history[-24:]),
            'rolling_min_24h' : np.min(history[-24:]),
        }

        X_row   = pd.DataFrame([row])[FEATURE_COLS]
        pred    = float(model.predict(X_row)[0])
        pred    = max(0.05, pred)  # non-negative

        history.append(pred)
        forecast_rows.append({'datetime': current_dt, TARGET: pred})

    forecast_df = pd.DataFrame(forecast_rows).set_index('datetime')
    forecast_df.index.name = 'datetime'

    print(f"[Forecast] Done. Mean forecast: {forecast_df[TARGET].mean():.3f} kWh")
    return forecast_df
