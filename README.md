# ⚡ AI-Powered Energy Consumption Forecasting System

![Python](https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-f7931e?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.1-150458?style=flat-square&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)
![R²](https://img.shields.io/badge/R²%20Score-0.9625-success?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

> A production-style ML system that forecasts residential electricity consumption using **Random Forest regression** with 21 engineered time-series features. Designed to simulate smart city energy management and climate tech applications.

---

## 📌 Overview

This project builds an end-to-end AI pipeline that:
- Ingests 3 years of synthetic hourly energy data (26,000+ records)
- Engineers 21 predictive features including lag values, rolling statistics, and cyclical time encodings
- Trains a Random Forest model achieving **R² = 0.9625**
- Generates 48-hour recursive forecasts
- Outputs professional dark-theme visualizations
- Serves an interactive browser dashboard

---

## 🔍 Problem Statement

Electricity companies waste millions annually due to inaccurate demand forecasting:
- **Over-production** → wasted fuel + CO₂ emissions
- **Under-production** → grid failures, blackouts

This project demonstrates how AI can predict hourly energy consumption from historical patterns, enabling utilities to optimize generation and reduce costs.

---

## 🏭 Industry Relevance

| Industry | Use Case |
|----------|----------|
| 🏙 Smart Cities | Dynamic load balancing, peak demand prediction |
| 🏭 Manufacturing | Schedule energy-heavy operations in off-peak hours |
| 🖥 Data Centers | Pre-scale cooling systems before demand spikes |
| ☀️ Renewable Energy | Match solar/wind output to forecasted demand |
| ⚡ Electricity Boards | Optimize generation capacity, reduce reserve costs |

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10 |
| Data Manipulation | Pandas 2.1, NumPy 1.26 |
| Machine Learning | Scikit-learn 1.3 (RandomForestRegressor) |
| Visualization | Matplotlib 3.7, Seaborn 0.12 |
| Model Persistence | Joblib 1.3 |
| Dashboard | HTML5 + Chart.js |

---

## 📊 Dataset

**Synthetic Household Energy Dataset** — generated to simulate UCI real-world data

- **Records**: 26,280 hourly readings
- **Period**: January 2021 – December 2023 (3 years)
- **Target**: `energy_kwh` — hourly kilowatt-hour consumption
- **Patterns**: Morning/evening peaks, weekend boosts, seasonal variation

> For real data: [UCI Household Power Consumption](https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption)

---

## 🏗 Architecture

```
Raw CSV Data (26K rows)
      ↓
Preprocessing (clean nulls, IQR clipping)
      ↓
Feature Engineering (21 features: lag, rolling, temporal, cyclical)
      ↓
Chronological Train/Test Split (80/20)
      ↓
RandomForestRegressor (300 trees, depth 18)
      ↓
Evaluation (RMSE · MAE · R² · MAPE)
      ↓
48-Hour Recursive Forecast
      ↓
Visualizations (5 dark-theme charts) + Browser Dashboard
```

---

## 📁 Project Structure

```
AI-Energy-Forecasting/
├── data/
│   ├── raw/energy_data.csv         ← synthetic dataset
│   └── processed/cleaned_energy.csv
├── notebooks/                       ← Jupyter EDA notebooks
├── src/
│   ├── data_generator.py            ← synthetic data creator
│   ├── preprocess.py                ← data cleaning
│   ├── features.py                  ← 21 feature engineering
│   ├── model.py                     ← RF training + eval
│   ├── forecast.py                  ← 48h recursive forecast
│   └── visualize.py                 ← 5 professional plots
├── models/energy_model.pkl          ← saved trained model
├── outputs/
│   ├── forecasts.csv                ← 48 predicted values
│   └── metrics.txt                  ← evaluation scores
├── images/                          ← 5 PNG charts (150 DPI)
├── dashboard/index.html             ← interactive browser UI
├── main.py                          ← single entry point
└── requirements.txt
```

---

## ⚙️ Installation & Running

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/ai-energy-consumption-forecasting
cd ai-energy-consumption-forecasting

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
# OR: venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python main.py

# 5. Open the dashboard
# Open dashboard/index.html in your browser
```

---

## 📈 Results

| Metric | Value | Meaning |
|--------|-------|---------|
| **R² Score** | **0.9625** | 96.25% variance explained |
| **RMSE** | 0.1525 kWh | Average error magnitude |
| **MAE** | 0.1216 kWh | Mean absolute error |
| **MAPE** | 12.90% | Mean absolute percentage error |
| **Records** | 25,586 | After preprocessing |
| **Forecast** | 48 hours | Recursive prediction horizon |

### Top Predictive Features
1. `hour` (34.6%) — time of day is most predictive
2. `lag_24h` (29.8%) — same hour yesterday
3. `hour_cos` (7.8%) — cyclical encoding
4. `hour_sin` (6.8%) — cyclical encoding
5. `lag_1h` (6.1%) — 1 hour ago

---

## 🖼 Screenshots

| Chart | Description |
|-------|-------------|
| `images/actual_vs_predicted.png` | Test set predictions overlaid on actual |
| `images/feature_importance.png` | Top 21 feature rankings |
| `images/forecast_48h.png` | 48-hour ahead forecast with confidence band |
| `images/residuals.png` | Error distribution + residual scatter |
| `images/heatmap.png` | Day × Hour consumption heatmap |

> **Interactive Dashboard**: Open `dashboard/index.html` for live charts

---

## 🎓 Learning Outcomes

- Time-series data preprocessing and feature engineering
- Lag features and rolling window statistics
- Cyclical encoding for temporal features (sin/cos)
- Chronological train/test splits for time-series
- Random Forest hyperparameter tuning
- Recursive multi-step forecasting
- Professional Python project structure
- Dark-theme data visualization

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built as a student portfolio project demonstrating industry-aligned ML engineering practices.*
