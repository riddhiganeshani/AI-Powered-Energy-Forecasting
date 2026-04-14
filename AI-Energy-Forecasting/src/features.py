# src/features.py
# Feature engineering for time-series energy forecasting

import pandas as pd
import numpy as np

# The exact feature columns used by the model (order matters for prediction)
FEATURE_COLS = [
    'hour', 'day_of_week', 'month', 'is_weekend', 'quarter',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'lag_1h', 'lag_2h', 'lag_3h', 'lag_24h', 'lag_48h', 'lag_168h',
    'rolling_mean_3h', 'rolling_mean_24h', 'rolling_std_24h',
    'rolling_mean_7d', 'rolling_max_24h', 'rolling_min_24h',
]

TARGET = 'energy_kwh'


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a rich feature matrix from raw hourly energy data.
    Adds temporal, lag, and statistical rolling features.
    """
    df = df.copy()

    # ── Temporal features ──────────────────────────────────────────────
    df['hour']        = df.index.hour
    df['day_of_week'] = df.index.dayofweek      # 0 = Monday
    df['month']       = df.index.month
    df['quarter']     = df.index.quarter
    df['is_weekend']  = (df.index.dayofweek >= 5).astype(int)

    # Cyclical encoding: converts hour 0..23 into smooth sine/cosine
    # so the model understands that hour 23 is close to hour 0
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)

    # ── Lag features (historical consumption as input) ──────────────────
    df['lag_1h']   = df[TARGET].shift(1)     # 1 hour ago
    df['lag_2h']   = df[TARGET].shift(2)     # 2 hours ago
    df['lag_3h']   = df[TARGET].shift(3)     # 3 hours ago
    df['lag_24h']  = df[TARGET].shift(24)    # same hour yesterday
    df['lag_48h']  = df[TARGET].shift(48)    # same hour 2 days ago
    df['lag_168h'] = df[TARGET].shift(168)   # same hour last week

    # ── Rolling window statistics ────────────────────────────────────────
    s = df[TARGET].shift(1)  # always shift by 1 to avoid data leakage
    df['rolling_mean_3h']  = s.rolling(3).mean()
    df['rolling_mean_24h'] = s.rolling(24).mean()
    df['rolling_std_24h']  = s.rolling(24).std()
    df['rolling_mean_7d']  = s.rolling(168).mean()
    df['rolling_max_24h']  = s.rolling(24).max()
    df['rolling_min_24h']  = s.rolling(24).min()

    # Drop rows that have NaN from lags/rolling
    df.dropna(inplace=True)

    print(f"[Features] Final shape   : {df.shape}")
    print(f"[Features] Feature count : {len(FEATURE_COLS)}")
    return df
