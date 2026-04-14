# src/model.py
# Model training, evaluation, and persistence

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.features import FEATURE_COLS, TARGET


def train_model(df: pd.DataFrame):
    """
    Chronological train/test split → train RandomForest → evaluate.
    Returns: (model, X_test, y_test, y_pred)
    """
    X = df[FEATURE_COLS]
    y = df[TARGET]

    # Chronological split — NEVER shuffle time-series data
    split_idx = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"[Model] Train samples : {len(X_train):,}")
    print(f"[Model] Test samples  : {len(X_test):,}")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=4,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    print("[Model] Training RandomForestRegressor ...")
    model.fit(X_train, y_train)
    print("[Model] Training complete.")

    y_pred = model.predict(X_test)
    y_pred = np.maximum(0, y_pred)  # energy cannot be negative

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/energy_model.pkl")
    print("[Model] Saved → models/energy_model.pkl")

    return model, X_test, y_test, np.array(y_pred)


def evaluate_model(y_test: pd.Series, y_pred: np.ndarray) -> dict:
    """Compute regression metrics and save to outputs/metrics.txt"""
    rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
    mae   = mean_absolute_error(y_test, y_pred)
    r2    = r2_score(y_test, y_pred)
    mape  = np.mean(np.abs((y_test.values - y_pred) / (y_test.values + 1e-9))) * 100

    metrics = {'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape}

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/metrics.txt", "w") as f:
        f.write("=== Model Evaluation Metrics ===\n")
        f.write(f"RMSE  : {rmse:.4f} kWh\n")
        f.write(f"MAE   : {mae:.4f} kWh\n")
        f.write(f"R²    : {r2:.4f}\n")
        f.write(f"MAPE  : {mape:.2f}%\n")

    print(f"[Eval] RMSE  = {rmse:.4f} kWh")
    print(f"[Eval] MAE   = {mae:.4f} kWh")
    print(f"[Eval] R²    = {r2:.4f}")
    print(f"[Eval] MAPE  = {mape:.2f}%")
    return metrics


def load_model(path: str = "models/energy_model.pkl"):
    return joblib.load(path)
