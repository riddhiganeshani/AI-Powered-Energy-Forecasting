# src/visualize.py
# All plotting functions — saves professional charts to images/

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np
import os

os.makedirs("images", exist_ok=True)

# ── Global style ─────────────────────────────────────────────────────────
PALETTE  = {'actual': '#4FC3F7', 'predicted': '#FF7043', 'forecast': '#66BB6A',
            'error': '#EF5350', 'grid': '#2a2a3e'}
BG_DARK  = '#0d1117'
BG_PANEL = '#161b22'
TEXT_CLR = '#e6edf3'
ACCENT   = '#58a6ff'

def _dark_fig(w=14, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    ax.title.set_color(TEXT_CLR)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.grid(color='#21262d', linewidth=0.6, linestyle='--')
    return fig, ax

def _dark_fig_multi(rows, cols, w=14, h=10):
    fig, axes = plt.subplots(rows, cols, figsize=(w, h))
    fig.patch.set_facecolor(BG_DARK)
    for ax in np.array(axes).flatten():
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_CLR, labelsize=9)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        ax.title.set_color(TEXT_CLR)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')
        ax.grid(color='#21262d', linewidth=0.6, linestyle='--')
    return fig, axes


# ── 1. Actual vs Predicted ────────────────────────────────────────────────
def plot_actual_vs_predicted(y_test: pd.Series, y_pred: np.ndarray):
    fig, ax = _dark_fig(14, 5)
    n = min(300, len(y_test))
    ax.plot(range(n), y_test.values[:n], color=PALETTE['actual'],
            linewidth=1.4, label='Actual', alpha=0.9)
    ax.plot(range(n), y_pred[:n], color=PALETTE['predicted'],
            linewidth=1.4, label='Predicted', linestyle='--', alpha=0.85)
    ax.fill_between(range(n), y_test.values[:n], y_pred[:n],
                    alpha=0.12, color=PALETTE['error'])
    ax.set_title('Actual vs Predicted Energy Consumption', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Hours (Test Set)')
    ax.set_ylabel('Energy (kWh)')
    ax.legend(facecolor=BG_PANEL, edgecolor='#30363d', labelcolor=TEXT_CLR, fontsize=9)
    plt.tight_layout()
    plt.savefig('images/actual_vs_predicted.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
    plt.close()
    print("[Viz] Saved images/actual_vs_predicted.png")


# ── 2. Feature Importance ─────────────────────────────────────────────────
def plot_feature_importance(model, feature_cols: list):
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    colors = ['#58a6ff' if v > importances.quantile(0.75) else '#388bfd'
              if v > importances.quantile(0.5) else '#1f6feb'
              for v in importances]

    fig, ax = _dark_fig(9, 8)
    bars = ax.barh(importances.index, importances.values, color=colors, height=0.65)
    ax.set_title('Feature Importance (Random Forest)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Importance Score')
    # Add value labels
    for bar, val in zip(bars, importances.values):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', ha='left', color=TEXT_CLR, fontsize=8)
    plt.tight_layout()
    plt.savefig('images/feature_importance.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
    plt.close()
    print("[Viz] Saved images/feature_importance.png")


# ── 3. 48-Hour Forecast ───────────────────────────────────────────────────
def plot_forecast(forecast_df: pd.DataFrame, df_hist: pd.DataFrame):
    fig, ax = _dark_fig(14, 5)
    hist_tail = df_hist['energy_kwh'].iloc[-96:]
    ax.plot(hist_tail.index, hist_tail.values,
            color=PALETTE['actual'], linewidth=1.5, label='Historical (Last 4 days)')
    ax.plot(forecast_df.index, forecast_df['energy_kwh'].values,
            color=PALETTE['forecast'], linewidth=2.0, linestyle='--', label='Forecast (48h)')
    ax.fill_between(forecast_df.index, forecast_df['energy_kwh'].values * 0.88,
                    forecast_df['energy_kwh'].values * 1.12,
                    alpha=0.18, color=PALETTE['forecast'], label='Confidence Band')
    ax.axvline(forecast_df.index[0], color='#ffa657', linestyle=':', linewidth=1.2, alpha=0.8)
    ax.text(forecast_df.index[0], ax.get_ylim()[1] * 0.95, '  Forecast →',
            color='#ffa657', fontsize=9)
    ax.set_title('48-Hour Energy Consumption Forecast', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Datetime')
    ax.set_ylabel('Energy (kWh)')
    ax.legend(facecolor=BG_PANEL, edgecolor='#30363d', labelcolor=TEXT_CLR, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
    plt.tight_layout()
    plt.savefig('images/forecast_48h.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
    plt.close()
    print("[Viz] Saved images/forecast_48h.png")


# ── 4. Residuals Analysis ─────────────────────────────────────────────────
def plot_residuals(y_test: pd.Series, y_pred: np.ndarray):
    residuals = y_test.values - y_pred
    fig, axes = _dark_fig_multi(1, 2, 12, 5)

    axes[0].hist(residuals, bins=60, color=PALETTE['actual'], edgecolor='none', alpha=0.85)
    axes[0].axvline(0, color=PALETTE['error'], linestyle='--', linewidth=1.2)
    axes[0].set_title('Residuals Distribution', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Error (kWh)')
    axes[0].set_ylabel('Frequency')

    axes[1].scatter(y_pred, residuals, alpha=0.2, color=PALETTE['predicted'],
                    s=5, rasterized=True)
    axes[1].axhline(0, color=PALETTE['error'], linestyle='--', linewidth=1.2)
    axes[1].set_title('Residuals vs Predicted', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Predicted (kWh)')
    axes[1].set_ylabel('Residual (kWh)')

    plt.tight_layout()
    plt.savefig('images/residuals.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
    plt.close()
    print("[Viz] Saved images/residuals.png")


# ── 5. Hourly Consumption Heatmap ─────────────────────────────────────────
def plot_heatmap(df: pd.DataFrame):
    pivot = df.copy()
    pivot['hour']       = pivot.index.hour
    pivot['day_of_week'] = pivot.index.day_name()
    days_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    table = pivot.groupby(['day_of_week', 'hour'])['energy_kwh'].mean().unstack()
    table = table.reindex(days_order)

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor(BG_DARK)
    sns.heatmap(table, ax=ax, cmap='YlOrRd', linewidths=0.3,
                linecolor='#0d1117', annot=False,
                cbar_kws={'label': 'Avg kWh', 'shrink': 0.8})
    ax.set_facecolor(BG_PANEL)
    ax.set_title('Average Hourly Consumption Heatmap (Day × Hour)', fontsize=13,
                 fontweight='bold', color=TEXT_CLR, pad=12)
    ax.set_xlabel('Hour of Day', color=TEXT_CLR)
    ax.set_ylabel('Day of Week', color=TEXT_CLR)
    ax.tick_params(colors=TEXT_CLR, labelsize=8)
    plt.tight_layout()
    plt.savefig('images/heatmap.png', dpi=150, bbox_inches='tight', facecolor=BG_DARK)
    plt.close()
    print("[Viz] Saved images/heatmap.png")


def plot_all(y_test, y_pred, model, df, forecast_df):
    from src.features import FEATURE_COLS
    plot_actual_vs_predicted(y_test, y_pred)
    plot_feature_importance(model, FEATURE_COLS)
    plot_forecast(forecast_df, df)
    plot_residuals(y_test, y_pred)
    plot_heatmap(df)
    print("[Viz] All 5 plots saved.")
