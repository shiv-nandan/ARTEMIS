"""
config.py — Central configuration for the financial forecasting project.
Edit this file to change tickers, date ranges, model parameters, etc.
"""

# ─── Data Settings ────────────────────────────────────────────────────────────

# Stock tickers to analyse (Yahoo Finance format)
STOCK_TICKERS = ["AAPL", "MSFT", "GOOGL", "RELIANCE.NS", "TCS.NS"]

# Commodity / forex symbols available via yfinance
GOLD_TICKER   = "GC=F"   # Gold Futures
SILVER_TICKER = "SI=F"   # Silver Futures
FOREX_PAIRS   = ["EURUSD=X", "GBPUSD=X", "USDINR=X"]

# Historical data window
from datetime import datetime
START_DATE = "2005-01-01"
END_DATE   = datetime.today().strftime('%Y-%m-%d')

# ─── Feature Engineering ──────────────────────────────────────────────────────

# RSI window length (days)
RSI_PERIOD = 14

# MACD parameters
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

# Bollinger Band window
BB_WINDOW = 20

# ATR (Average True Range) window
ATR_PERIOD = 14

# Stochastic Oscillator parameters
STOCH_K = 14
STOCH_D = 3

# CCI (Commodity Channel Index) window
CCI_WINDOW = 20

# ADX (Average Directional Index) window
ADX_PERIOD = 14

# Rolling windows for statistical features
ROLLING_WINDOWS = [5, 10, 20, 50]

# Number of PCA components to retain
PCA_COMPONENTS = 10

# ─── Market Regime Detection (HMM) ───────────────────────────────────────────

HMM_N_STATES    = 3   # bull / bear / high-volatility
HMM_N_ITER      = 100
HMM_COVARIANCE  = "full"

# ─── Prediction Target ────────────────────────────────────────────────────────

# How many trading days ahead to predict (10 days captures medium-term momentum and reduces transaction churn)
PREDICTION_HORIZON = 10

# Binary label: 1 if return > threshold, else 0
RETURN_THRESHOLD = 0.002

# ─── Model Parameters ─────────────────────────────────────────────────────────

RANDOM_STATE = 42
TEST_SIZE    = 0.2
BACKTEST_YEARS = 2
STRATEGY_VALIDATION_MONTHS = 12

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 8,
    "min_samples_split": 10,
    "random_state": RANDOM_STATE,
}

GRADIENT_BOOSTING_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.02,
    "max_depth": 5,
    "random_state": RANDOM_STATE,
}

LOGISTIC_REGRESSION_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
}

# ─── Sentiment Analysis ───────────────────────────────────────────────────────

TFIDF_MAX_FEATURES = 5000

# ─── Backtesting ──────────────────────────────────────────────────────────────

INITIAL_CAPITAL       = 100_000   # USD
TRANSACTION_COST_PCT  = 0.0005    # 0.05% realistic commission
RISK_FREE_RATE        = 0.04      # annualised
STRATEGY_TYPE         = "long_only" # "long_only" or "long_short"
LEVERAGE              = 2.0       # 2.0x leverage for high-conviction breakout signals

# Regime-specific confidence thresholds for ensemble signals
# Long: if ensemble_proba > threshold_long
# Short: if ensemble_proba < threshold_short
REGIME_THRESHOLDS = {
    "Bull":            {"long": 0.51, "short": 0.46}, 
    "Bear":            {"long": 0.53, "short": 0.47},
    "High-Volatility": {"long": 0.52, "short": 0.46},
}

import os

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR    = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
PLOTS_DIR       = os.path.join(RESULTS_DIR, "plots")
REPORTS_DIR     = os.path.join(RESULTS_DIR, "reports")
