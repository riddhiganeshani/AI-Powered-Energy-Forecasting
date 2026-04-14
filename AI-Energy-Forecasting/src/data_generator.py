# src/data_generator.py
# Generates realistic synthetic household energy consumption data
# This simulates real-world UCI dataset format for students without access to original

import pandas as pd
import numpy as np
import os

def generate_energy_data(years: int = 3, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic hourly energy consumption data.
    Simulates real household patterns:
    - Morning and evening peaks
    - Weekend vs weekday differences
    - Seasonal variation (summer/winter higher)
    - Random noise
    """
    np.random.seed(seed)

    # Date range: 3 years of hourly data
    start = pd.Timestamp("2021-01-01 00:00:00")
    end   = pd.Timestamp(f"{2021 + years - 1}-12-31 23:00:00")
    index = pd.date_range(start=start, end=end, freq='h')

    n = len(index)
    base = np.zeros(n)

    for i, ts in enumerate(index):
        h  = ts.hour
        dw = ts.dayofweek   # 0=Mon, 6=Sun
        m  = ts.month

        # --- Base consumption by hour of day ---
        if   6  <= h <= 8:   hourly = 1.8   # morning peak (cooking, shower)
        elif 9  <= h <= 11:  hourly = 1.1
        elif 12 <= h <= 13:  hourly = 1.3   # lunch
        elif 14 <= h <= 17:  hourly = 0.9
        elif 18 <= h <= 21:  hourly = 2.2   # evening peak (TV, cooking, lights)
        elif 22 <= h <= 23:  hourly = 1.4
        elif 0  <= h <= 5:   hourly = 0.4   # night minimum
        else:                hourly = 1.0

        # --- Weekend boost ---
        if dw >= 5:
            hourly *= 1.25

        # --- Seasonal variation ---
        # Winter (Dec-Jan-Feb) and Summer (Jun-Jul-Aug) use more energy
        if m in [12, 1, 2]:    hourly *= 1.35   # winter heating
        elif m in [6, 7, 8]:   hourly *= 1.20   # summer cooling
        elif m in [3, 4, 5]:   hourly *= 0.90   # spring mild
        elif m in [9, 10, 11]: hourly *= 0.95   # autumn mild

        base[i] = hourly

    # Add realistic noise
    noise = np.random.normal(0, 0.15, n)
    data  = np.maximum(0.05, base + noise)

    df = pd.DataFrame({'energy_kwh': data}, index=index)
    df.index.name = 'datetime'
    return df


def save_raw_data(filepath: str = "data/raw/energy_data.csv"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = generate_energy_data(years=3)
    df.to_csv(filepath)
    print(f"[DataGen] Saved {len(df):,} hourly records to {filepath}")
    print(f"[DataGen] Date range: {df.index.min()} → {df.index.max()}")
    return df


if __name__ == "__main__":
    save_raw_data()
