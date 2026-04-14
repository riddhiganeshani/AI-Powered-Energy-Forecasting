#!/usr/bin/env python3
"""
main.py — AI-Powered Energy Consumption Forecasting System
=========================================================
Single entry point. Runs the complete pipeline end-to-end:

  1. Generate / load data
  2. Preprocess
  3. Feature engineering
  4. Model training
  5. Evaluation
  6. Forecasting
  7. Visualization
  8. Export JSON for dashboard

Usage:
    python main.py
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

# ── Make sure src/ is importable ─────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import save_raw_data
from src.preprocess     import load_and_clean, save_processed
from src.features       import engineer_features, FEATURE_COLS, TARGET
from src.model          import train_model, evaluate_model
from src.forecast       import generate_forecast
from src.visualize      import plot_all

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║       ⚡  AI-POWERED ENERGY CONSUMPTION FORECASTING          ║
║           Python · Random Forest · Time-Series               ║
╚══════════════════════════════════════════════════════════════╝
"""

def main():
    t0 = time.time()
    print(BANNER)

    os.makedirs("data/raw",       exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("outputs",        exist_ok=True)
    os.makedirs("models",         exist_ok=True)
    os.makedirs("images",         exist_ok=True)

    # ── Step 1: Generate synthetic data ──────────────────────────────────
    print("─" * 60)
    print("STEP 1 │ Generating synthetic energy data ...")
    raw_path = "data/raw/energy_data.csv"
    if not os.path.exists(raw_path):
        save_raw_data(raw_path)
    else:
        print(f"[DataGen] Found existing {raw_path}, skipping generation.")

    # ── Step 2: Preprocess ───────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 2 │ Preprocessing ...")
    df_clean = load_and_clean(raw_path)
    save_processed(df_clean, "data/processed/cleaned_energy.csv")

    # ── Step 3: Feature Engineering ──────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 3 │ Engineering features ...")
    df_feat = engineer_features(df_clean)

    # ── Step 4: Model Training ───────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 4 │ Training model ...")
    model, X_test, y_test, y_pred = train_model(df_feat)

    # ── Step 5: Evaluation ───────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 5 │ Evaluating ...")
    metrics = evaluate_model(y_test, y_pred)

    # ── Step 6: Forecast ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 6 │ Forecasting next 48 hours ...")
    forecast_df = generate_forecast(model, df_feat, hours=48)
    forecast_df.to_csv("outputs/forecasts.csv")
    print("[Forecast] Saved → outputs/forecasts.csv")

    # ── Step 7: Visualize ────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 7 │ Generating plots ...")
    plot_all(y_test, y_pred, model, df_feat, forecast_df)

    # ── Step 8: Export JSON for HTML dashboard ───────────────────────────
    print("\n" + "─" * 60)
    print("STEP 8 │ Exporting dashboard data ...")
    export_dashboard_json(df_feat, y_test, y_pred, forecast_df, metrics)

    elapsed = time.time() - t0
    print("\n" + "═" * 60)
    print(f"✅  Pipeline complete in {elapsed:.1f}s")
    print(f"    RMSE  : {metrics['rmse']:.4f} kWh")
    print(f"    R²    : {metrics['r2']:.4f}")
    print(f"    MAPE  : {metrics['mape']:.2f}%")
    print("    Outputs saved to: outputs/  images/")
    print("    Open  dashboard/index.html  in your browser!")
    print("═" * 60)


def export_dashboard_json(df_feat, y_test, y_pred, forecast_df, metrics):
    """Export all data needed by the HTML dashboard."""
    os.makedirs("dashboard", exist_ok=True)

    # Historical (last 7 days hourly)
    hist = df_feat[TARGET].iloc[-168:]
    hist_data = [{"t": str(ts), "v": round(float(v), 4)} for ts, v in hist.items()]

    # Actual vs predicted (last 200 test points)
    n = min(200, len(y_test))
    avp = [{"a": round(float(a), 4), "p": round(float(p), 4)}
           for a, p in zip(y_test.values[:n], y_pred[:n])]

    # Forecast
    fcast = [{"t": str(ts), "v": round(float(v), 4)}
             for ts, v in forecast_df['energy_kwh'].items()]

    # Feature importance
    from src.features import FEATURE_COLS
    fi = [{"name": k, "score": round(float(v), 5)}
          for k, v in sorted(zip(FEATURE_COLS, [0]*len(FEATURE_COLS)), key=lambda x: x[1])]
    # Use real model — reload
    import joblib
    try:
        m = joblib.load("models/energy_model.pkl")
        fi = [{"name": k, "score": round(float(v), 5)}
              for k, v in sorted(zip(FEATURE_COLS, m.feature_importances_),
                                 key=lambda x: x[1])]
    except Exception:
        pass

    # Hourly averages (for heatmap data)
    df_feat2 = df_feat.copy()
    df_feat2['hour'] = df_feat2.index.hour
    df_feat2['dow']  = df_feat2.index.dayofweek
    hm = df_feat2.groupby(['dow', 'hour'])[TARGET].mean()
    heatmap = [{"dow": int(d), "hour": int(h), "v": round(float(v), 4)}
               for (d, h), v in hm.items()]

    payload = {
        "metrics": {
            "rmse":    round(metrics['rmse'],  4),
            "mae":     round(metrics['mae'],   4),
            "r2":      round(metrics['r2'],    4),
            "mape":    round(metrics['mape'],  2),
            "total_records": len(df_feat),
            "forecast_hours": len(forecast_df),
        },
        "history":     hist_data,
        "avp":         avp,
        "forecast":    fcast,
        "feature_importance": fi,
        "heatmap":     heatmap,
    }

    with open("dashboard/data.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("[Dashboard] Saved → dashboard/data.json")


if __name__ == "__main__":
    main()
