# src/preprocess.py
# Data loading and cleaning pipeline

import pandas as pd
import numpy as np
import os


def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load energy CSV and perform cleaning:
      - Parse datetime index
      - Handle missing / zero values
      - Validate range (remove extreme outliers)
    Returns clean hourly DataFrame with column 'energy_kwh'.
    """
    print(f"[Preprocess] Loading from {filepath} ...")

    df = pd.read_csv(filepath, index_col='datetime', parse_dates=True)

    # Rename if needed
    if 'energy_kwh' not in df.columns and len(df.columns) == 1:
        df.columns = ['energy_kwh']

    df = df[['energy_kwh']].copy()
    df['energy_kwh'] = pd.to_numeric(df['energy_kwh'], errors='coerce')

    # --- Missing value handling ---
    n_missing_before = df['energy_kwh'].isnull().sum()
    df.replace(0.0, np.nan, inplace=True)
    df = df.ffill(limit=3)
    df.interpolate(method='linear', inplace=True)
    df.dropna(inplace=True)
    n_missing_after = df['energy_kwh'].isnull().sum()

    # --- Outlier removal (IQR method) ---
    Q1 = df['energy_kwh'].quantile(0.01)
    Q3 = df['energy_kwh'].quantile(0.99)
    df = df[(df['energy_kwh'] >= Q1) & (df['energy_kwh'] <= Q3)]

    print(f"[Preprocess] Records loaded  : {len(df):,}")
    print(f"[Preprocess] Missing before  : {n_missing_before}")
    print(f"[Preprocess] Missing after   : {n_missing_after}")
    print(f"[Preprocess] Date range      : {df.index.min()} → {df.index.max()}")
    print(f"[Preprocess] Mean consumption: {df['energy_kwh'].mean():.3f} kWh")

    return df


def save_processed(df: pd.DataFrame, out_path: str = "data/processed/cleaned_energy.csv"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path)
    print(f"[Preprocess] Saved to {out_path}")
