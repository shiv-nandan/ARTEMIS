"""
utils/feature_engineering.py
-----------------------------
Computes technical indicators and cross-asset features from raw OHLCV data.
All functions take a DataFrame with at least [Open, High, Low, Close, Volume]
columns and return an enriched DataFrame.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Single-asset technical indicators
# ─────────────────────────────────────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, period: int = config.RSI_PERIOD) -> pd.DataFrame:
    """Relative Strength Index."""
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    df[f"RSI_{period}"] = 100 - (100 / (1 + rs))
    return df


def add_macd(
    df: pd.DataFrame,
    fast:   int = config.MACD_FAST,
    slow:   int = config.MACD_SLOW,
    signal: int = config.MACD_SIGNAL,
) -> pd.DataFrame:
    """MACD line, signal line, and histogram."""
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    df["MACD"]          = ema_fast - ema_slow
    df["MACD_Signal"]   = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"]     = df["MACD"] - df["MACD_Signal"]
    return df


def add_bollinger_bands(df: pd.DataFrame, window: int = config.BB_WINDOW) -> pd.DataFrame:
    """Bollinger Bands (upper, middle, lower), %B, and normalized band width."""
    mid   = df["Close"].rolling(window).mean()
    std   = df["Close"].rolling(window).std()
    df[f"BB_Upper_{window}"] = mid + 2 * std
    df[f"BB_Mid_{window}"]   = mid
    df[f"BB_Lower_{window}"] = mid - 2 * std
    df[f"BB_PctB_{window}"]  = (df["Close"] - (mid - 2 * std)) / (4 * std + 1e-9)
    df[f"BB_Width_{window}"] = (4 * std) / (mid + 1e-9)
    return df


def add_moving_averages(df: pd.DataFrame, windows: list = config.ROLLING_WINDOWS) -> pd.DataFrame:
    """Simple and exponential moving averages, plus stationary distance ratios."""
    for w in windows:
        df[f"SMA_{w}"] = df["Close"].rolling(w).mean()
        df[f"EMA_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()
        df[f"Dist_SMA_{w}"] = (df["Close"] - df[f"SMA_{w}"]) / (df[f"SMA_{w}"] + 1e-9)
        df[f"Dist_EMA_{w}"] = (df["Close"] - df[f"EMA_{w}"]) / (df[f"EMA_{w}"] + 1e-9)
    return df


def add_volatility(df: pd.DataFrame, windows: list = config.ROLLING_WINDOWS) -> pd.DataFrame:
    """Rolling historical volatility (annualised log-return std)."""
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    for w in windows:
        df[f"Volatility_{w}"] = log_ret.rolling(w).std() * np.sqrt(252)
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volume-derived features: OBV, OBV momentum, and volume ratio."""
    direction = np.sign(df["Close"].diff()).fillna(0)
    df["OBV"] = (df["Volume"] * direction).cumsum()
    df["OBV_ROC_10"] = df["OBV"].pct_change(10).fillna(0)
    df["Volume_Ratio_20"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1e-9)
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log returns, candle body size, and high-low range."""
    df["Log_Return"]  = np.log(df["Close"] / df["Close"].shift(1))
    df["Candle_Body"] = (df["Close"] - df["Open"]) / (df["Open"] + 1e-9)
    df["HL_Range"]    = (df["High"] - df["Low"])   / (df["Open"] + 1e-9)
    return df


def add_atr(df: pd.DataFrame, period: int = getattr(config, "ATR_PERIOD", 14)) -> pd.DataFrame:
    """Average True Range (ATR) and normalised ATR percentage."""
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df[f"ATR_{period}"] = tr.rolling(period).mean()
    df[f"ATR_Pct_{period}"] = df[f"ATR_{period}"] / (df["Close"] + 1e-9)
    return df


def add_stochastic(
    df: pd.DataFrame,
    k_period: int = getattr(config, "STOCH_K", 14),
    d_period: int = getattr(config, "STOCH_D", 3),
) -> pd.DataFrame:
    """Stochastic Oscillator (%K, %D)."""
    low_min = df["Low"].rolling(k_period).min()
    high_max = df["High"].rolling(k_period).max()
    df[f"Stoch_K_{k_period}"] = 100 * ((df["Close"] - low_min) / (high_max - low_min + 1e-9))
    df[f"Stoch_D_{d_period}"] = df[f"Stoch_K_{k_period}"].rolling(d_period).mean()
    return df


def add_williams_r(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Williams %R momentum indicator."""
    low_min = df["Low"].rolling(period).min()
    high_max = df["High"].rolling(period).max()
    df[f"Williams_R_{period}"] = -100 * ((high_max - df["Close"]) / (high_max - low_min + 1e-9))
    return df


def add_cci(df: pd.DataFrame, period: int = getattr(config, "CCI_WINDOW", 20)) -> pd.DataFrame:
    """Commodity Channel Index (CCI)."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma_tp = tp.rolling(period).mean()
    mad = (tp - sma_tp).abs().rolling(period).mean()
    df[f"CCI_{period}"] = (tp - sma_tp) / (0.015 * mad + 1e-9)
    return df


def add_roc(df: pd.DataFrame, periods: list = (10, 20)) -> pd.DataFrame:
    """Price Rate of Change (ROC)."""
    for p in periods:
        df[f"ROC_{p}"] = df["Close"].pct_change(p) * 100
    return df


def add_adx(df: pd.DataFrame, period: int = getattr(config, "ADX_PERIOD", 14)) -> pd.DataFrame:
    """Average Directional Index (ADX) and directional indicators (+DI, -DI)."""
    high_diff = df["High"].diff()
    low_diff = -df["Low"].diff()

    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0.0)
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0.0)

    if f"ATR_{period}" in df.columns:
        atr = df[f"ATR_{period}"]
    else:
        hl = df["High"] - df["Low"]
        hc = (df["High"] - df["Close"].shift(1)).abs()
        lc = (df["Low"] - df["Close"].shift(1)).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()

    plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(period).mean() / (atr + 1e-9))
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(period).mean() / (atr + 1e-9))

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df[f"Plus_DI_{period}"] = plus_di
    df[f"Minus_DI_{period}"] = minus_di
    df[f"ADX_{period}"] = dx.rolling(period).mean()
    return df


def build_all_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all single-asset indicator functions in sequence."""
    df = df.copy()
    df = add_price_features(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_moving_averages(df)
    df = add_volatility(df)
    df = add_volume_features(df)
    df = add_atr(df)
    df = add_stochastic(df)
    df = add_williams_r(df)
    df = add_cci(df)
    df = add_roc(df)
    df = add_adx(df)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Cross-asset features
# ─────────────────────────────────────────────────────────────────────────────

def add_cross_asset_features(
    stock_df:  pd.DataFrame,
    gold_df:   pd.DataFrame | None = None,
    forex_df:  pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge gold and forex close prices into the stock feature DataFrame,
    then compute rolling correlations and spread features.
    """
    df = stock_df.copy()

    if gold_df is not None and not gold_df.empty:
        df["Gold_Close"]      = gold_df["Close"].reindex(df.index)
        df["Gold_Log_Return"] = np.log(df["Gold_Close"] / df["Gold_Close"].shift(1))
        df["Stock_Gold_Corr_20"] = (
            df["Log_Return"].rolling(20).corr(df["Gold_Log_Return"])
        )

    if forex_df is not None and not forex_df.empty:
        df["Forex_Close"]      = forex_df["Close"].reindex(df.index)
        df["Forex_Log_Return"] = np.log(df["Forex_Close"] / df["Forex_Close"].shift(1))
        df["Stock_Forex_Corr_20"] = (
            df["Log_Return"].rolling(20).corr(df["Forex_Log_Return"])
        )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Target variable
# ─────────────────────────────────────────────────────────────────────────────

def add_target(
    df: pd.DataFrame,
    horizon:   int   = config.PREDICTION_HORIZON,
    threshold: float = config.RETURN_THRESHOLD,
) -> pd.DataFrame:
    """
    Binary target:
        1  →  future return  >  threshold  (price UP)
        0  →  future return  ≤  threshold  (price DOWN / flat)
    """
    future_close   = df["Close"].shift(-horizon)
    future_return  = (future_close - df["Close"]) / df["Close"]
    df["Target"]   = (future_return > threshold).astype(int)
    df["Future_Return"] = future_return  # kept for backtesting
    return df


# ─────────────────────────────────────────────────────────────────────────────
# VIX features
# ─────────────────────────────────────────────────────────────────────────────

def add_vix_features(
    df: pd.DataFrame,
    vix_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge VIX (CBOE Volatility Index) features into the stock DataFrame.
    Sources: data/external/vix/ (Kaggle) or yfinance ^VIX (fallback).
    New columns: VIX_Close, VIX_Change_5d, VIX_High_Fear (regime flag)
    """
    if vix_df is None or vix_df.empty:
        # Auto-load
        try:
            from utils.external_data import load_vix
            vix_df = load_vix()
        except Exception:
            return df

    if vix_df.empty:
        return df

    vix = vix_df.reindex(df.index, method="ffill")
    df["VIX_Close"]     = vix["VIX_Close"]
    df["VIX_Change_5d"] = vix["VIX_Close"].pct_change(5)
    df["VIX_High_Fear"] = (vix["VIX_Close"] > 25).astype(int)   # >25 = fear regime
    df["VIX_Spike"]     = (vix["VIX_Close"].pct_change() > 0.10).astype(int)  # >10% 1d spike
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Commodity features (Gold + Silver)
# ─────────────────────────────────────────────────────────────────────────────

def add_commodity_features(
    df: pd.DataFrame,
    gold_df:   pd.DataFrame | None = None,
    silver_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge Gold and Silver price features into the stock DataFrame.
    Sources: Kaggle CSVs or yfinance GC=F / SI=F fallback.
    New columns: Gold_Close, Silver_Close, Gold_Silver_Ratio, Gold_Momentum_20d
    """
    if gold_df is None:
        try:
            from utils.external_data import load_gold
            gold_df = load_gold()
        except Exception:
            gold_df = pd.DataFrame()

    if silver_df is None:
        try:
            from utils.external_data import load_silver
            silver_df = load_silver()
        except Exception:
            silver_df = pd.DataFrame()

    if not gold_df.empty:
        g = gold_df.reindex(df.index, method="ffill")
        g_col = "Gold_Close" if "Gold_Close" in g.columns else "Close"
        df["Gold_Close"]       = g[g_col]
        df["Gold_LogReturn"]   = np.log(df["Gold_Close"] / df["Gold_Close"].shift(1))
        df["Gold_Momentum_20"] = df["Gold_Close"].pct_change(20)
        df["Stock_Gold_Corr_20"] = (
            df["Log_Return"].rolling(20).corr(df["Gold_LogReturn"])
        )

    if not silver_df.empty:
        s = silver_df.reindex(df.index, method="ffill")
        s_col = "Silver_Close" if "Silver_Close" in s.columns else "Close"
        df["Silver_Close"]     = s[s_col]
        df["Silver_LogReturn"] = np.log(df["Silver_Close"] / df["Silver_Close"].shift(1))

    if not gold_df.empty and not silver_df.empty:
        df["Gold_Silver_Ratio"] = df["Gold_Close"] / df["Silver_Close"].replace(0, np.nan)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Forex features
# ─────────────────────────────────────────────────────────────────────────────

def add_forex_features(
    df: pd.DataFrame,
    eurusd_df: pd.DataFrame | None = None,
    usdinr_df: pd.DataFrame | None = None,
    gbpusd_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge EUR/USD and USD/INR features into the stock DataFrame.
    Sources: Kaggle hourly CSV resampled daily, or yfinance fallback.
    New columns: EURUSD, GBPUSD, USDINR and their 5-day changes
    """
    if eurusd_df is None:
        try:
            from utils.external_data import load_eurusd
            eurusd_df = load_eurusd()
        except Exception:
            eurusd_df = pd.DataFrame()

    if usdinr_df is None:
        try:
            from utils.external_data import load_usdinr
            usdinr_df = load_usdinr()
        except Exception:
            usdinr_df = pd.DataFrame()

    if gbpusd_df is None:
        try:
            from utils.external_data import _yf_close
            gbpusd_df = _yf_close("GBPUSD=X").rename(columns={"Close": "GBPUSD"})
        except Exception:
            gbpusd_df = pd.DataFrame()

    if not eurusd_df.empty:
        e = eurusd_df.reindex(df.index, method="ffill")
        e_col = "EURUSD" if "EURUSD" in e.columns else "Close"
        df["EURUSD"]          = e[e_col]
        df["EURUSD_Change_5d"] = df["EURUSD"].pct_change(5)

    if not usdinr_df.empty:
        u = usdinr_df.reindex(df.index, method="ffill")
        u_col = "USDINR" if "USDINR" in u.columns else "Close"
        df["USDINR"]          = u[u_col]
        df["USDINR_Change_5d"] = df["USDINR"].pct_change(5)

    if not gbpusd_df.empty:
        g = gbpusd_df.reindex(df.index, method="ffill")
        g_col = "GBPUSD" if "GBPUSD" in g.columns else "Close"
        df["GBPUSD"] = g[g_col]
        df["GBPUSD_Change_5d"] = df["GBPUSD"].pct_change(5)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# S&P 500 features
# ─────────────────────────────────────────────────────────────────────────────

def add_sp500_features(
    df: pd.DataFrame,
    sp500_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge S&P 500 features into the stock DataFrame.
    Sources: Kaggle CSVs or yfinance ^GSPC fallback.
    New columns: SP500_Close, SP500_Change_5d
    """
    if sp500_df is None:
        try:
            from utils.external_data import load_sp500
            sp500_df = load_sp500()
        except Exception:
            sp500_df = pd.DataFrame()

    if not sp500_df.empty:
        s = sp500_df.reindex(df.index, method="ffill")
        s_col = "SP500_Close" if "SP500_Close" in s.columns else "Close"
        if s_col in s.columns:
            df["SP500_Close"] = s[s_col]
            df["SP500_Change_5d"] = df["SP500_Close"].pct_change(5)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Sector & Peer ETF features (XLK, QQQ, SMH)
# ─────────────────────────────────────────────────────────────────────────────

def add_sector_features(
    df: pd.DataFrame,
    xlk_df: pd.DataFrame | None = None,
    qqq_df: pd.DataFrame | None = None,
    smh_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge Sector (XLK), Tech Index (QQQ), and Semiconductor (SMH) features.
    Computes relative momentum, beta, and cross-asset correlation.
    """
    if xlk_df is None:
        try:
            from utils.external_data import load_xlk
            xlk_df = load_xlk()
        except Exception:
            xlk_df = pd.DataFrame()

    if qqq_df is None:
        try:
            from utils.external_data import load_qqq
            qqq_df = load_qqq()
        except Exception:
            qqq_df = pd.DataFrame()

    if smh_df is None:
        try:
            from utils.external_data import load_smh
            smh_df = load_smh()
        except Exception:
            smh_df = pd.DataFrame()

    if not xlk_df.empty:
        x = xlk_df.reindex(df.index, method="ffill")
        x_col = "XLK_Close" if "XLK_Close" in x.columns else "Close"
        if x_col in x.columns:
            df["XLK_Close"] = x[x_col]
            df["XLK_Return_20"] = df["XLK_Close"].pct_change(20).fillna(0)
            stock_ret_20 = df["Close"].pct_change(20).fillna(0)
            df["Stock_XLK_RelStrength_20"] = stock_ret_20 - df["XLK_Return_20"]

    if not qqq_df.empty:
        q = qqq_df.reindex(df.index, method="ffill")
        q_col = "QQQ_Close" if "QQQ_Close" in q.columns else "Close"
        if q_col in q.columns:
            df["QQQ_Close"] = q[q_col]
            df["QQQ_Return_20"] = df["QQQ_Close"].pct_change(20).fillna(0)
            stock_ret_1d = df["Close"].pct_change().fillna(0)
            qqq_ret_1d = df["QQQ_Close"].pct_change().fillna(0)
            cov_60 = stock_ret_1d.rolling(60).cov(qqq_ret_1d)
            var_60 = qqq_ret_1d.rolling(60).var()
            df["Stock_QQQ_Beta_60"] = (cov_60 / (var_60 + 1e-9)).clip(-3.0, 3.0).fillna(1.0)

    if not smh_df.empty:
        s = smh_df.reindex(df.index, method="ffill")
        s_col = "SMH_Close" if "SMH_Close" in s.columns else "Close"
        if s_col in s.columns:
            df["SMH_Close"] = s[s_col]
            df["SMH_Return_20"] = df["SMH_Close"].pct_change(20).fillna(0)
            stock_ret_1d = df["Close"].pct_change().fillna(0)
            smh_ret_1d = df["SMH_Close"].pct_change().fillna(0)
            df["Stock_SMH_Corr_20"] = stock_ret_1d.rolling(20).corr(smh_ret_1d).fillna(0)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Macro Market features (DXY & Treasury Yield Curve)
# ─────────────────────────────────────────────────────────────────────────────

def add_macro_market_features(
    df: pd.DataFrame,
    dxy_df: pd.DataFrame | None = None,
    yield_curve_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge US Dollar Index (DXY) and Treasury Yield Curve (10Y - 3M Spread).
    Computes currency momentum and recession/regime yield curve inversion.
    """
    if dxy_df is None:
        try:
            from utils.external_data import load_dxy
            dxy_df = load_dxy()
        except Exception:
            dxy_df = pd.DataFrame()

    if yield_curve_df is None:
        try:
            from utils.external_data import load_yield_curve
            yield_curve_df = load_yield_curve()
        except Exception:
            yield_curve_df = pd.DataFrame()

    if not dxy_df.empty:
        d = dxy_df.reindex(df.index, method="ffill")
        d_col = "DXY_Close" if "DXY_Close" in d.columns else "Close"
        if d_col in d.columns:
            df["DXY_Close"] = d[d_col]
            df["DXY_Return_20"] = df["DXY_Close"].pct_change(20).fillna(0)
            dxy_sma_50 = df["DXY_Close"].rolling(50).mean()
            df["DXY_Dist_SMA50"] = (df["DXY_Close"] - dxy_sma_50) / (dxy_sma_50 + 1e-9)

    if not yield_curve_df.empty:
        y = yield_curve_df.reindex(df.index, method="ffill")
        if "TNX_Yield" in y.columns:
            df["TNX_Yield"] = y["TNX_Yield"].ffill()
        if "Yield_Spread_10Y_3M" in y.columns:
            df["Yield_Spread_10Y_3M"] = y["Yield_Spread_10Y_3M"].ffill()
            df["Yield_Inverted"] = (df["Yield_Spread_10Y_3M"] < 0).astype(int)
            df["Yield_Spread_Change_20"] = df["Yield_Spread_10Y_3M"].diff(20).fillna(0)


    return df


# ─────────────────────────────────────────────────────────────────────────────
# VIX Term Structure & Vol-of-Vol features
# ─────────────────────────────────────────────────────────────────────────────

def add_vix_term_features(
    df: pd.DataFrame,
    vix_term_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge CBOE 3-Month VIX and Volatility-of-VIX (VVIX).
    Computes VIX Term Structure Contango/Backwardation ratio and VVIX Momentum.
    """
    if vix_term_df is None:
        try:
            from utils.external_data import load_vix_term_structure
            vix_term_df = load_vix_term_structure()
        except Exception:
            vix_term_df = pd.DataFrame()

    if not vix_term_df.empty:
        v = vix_term_df.reindex(df.index, method="ffill")
        if "VIX3M_Close" in v.columns:
            df["VIX3M_Close"] = v["VIX3M_Close"].ffill().bfill()
        if "VVIX_Close" in v.columns:
            df["VVIX_Close"] = v["VVIX_Close"].ffill().bfill()

        vix_col = "VIX_Close" if "VIX_Close" in df.columns else None
        if vix_col and "VIX3M_Close" in df.columns:
            df["VIX_Term_Ratio"] = (df[vix_col] / df["VIX3M_Close"].replace(0, np.nan)).clip(0.4, 2.5).fillna(1.0)
        else:
            df["VIX_Term_Ratio"] = 1.0

        if "VVIX_Close" in df.columns:
            df["VVIX_Return_20"] = df["VVIX_Close"].pct_change(20).fillna(0.0).clip(-1.0, 2.0)
            vvix_sma = df["VVIX_Close"].rolling(20, min_periods=1).mean()
            df["VVIX_Ratio_SMA20"] = (df["VVIX_Close"] / vvix_sma.replace(0, np.nan)).clip(0.5, 2.0).fillna(1.0)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Earnings Calendar & Event Drift features
# ─────────────────────────────────────────────────────────────────────────────

def add_earnings_features(
    df: pd.DataFrame,
    ticker: str = "AAPL",
    earnings_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge historical quarterly earnings dates and EPS surprises.
    Computes:
      - Days_To_Earnings: normalized days to next earnings [0, 1]
      - Days_Since_Earnings: normalized days since previous earnings [0, 1]
      - In_Earnings_Window: binary indicator for +/- 3 trading sessions around earnings
      - Last_Earnings_Surprise: normalized EPS beat/miss percentage [-1, 1]
    """
    if earnings_df is None:
        try:
            from utils.external_data import load_earnings_calendar
            earnings_df = load_earnings_calendar(ticker=ticker)
        except Exception:
            earnings_df = pd.DataFrame()

    if not earnings_df.empty:
        try:
            ed = earnings_df.sort_index()
            ed_dates = pd.to_datetime(ed.index, utc=True).tz_convert(None).normalize().values
            surp_s = ed.get("Surprise(%)")
            if surp_s is None:
                surprises = np.zeros(len(ed_dates))
            else:
                surprises = pd.to_numeric(surp_s, errors="coerce").fillna(0.0).values
            trading_dates = pd.to_datetime(df.index, utc=True).tz_convert(None).normalize().values

            idx = np.searchsorted(ed_dates, trading_dates)
            days_to, days_since, last_surp = [], [], []
            for i, td in enumerate(trading_dates):
                nxt = idx[i]
                dto = (ed_dates[nxt] - td).astype("timedelta64[D]").astype(int) if nxt < len(ed_dates) else 90
                prv = nxt - 1 if (nxt > 0 and (nxt == len(ed_dates) or ed_dates[nxt] > td)) else (nxt if nxt < len(ed_dates) and ed_dates[nxt] == td else -1)
                if prv >= 0:
                    dsnc = (td - ed_dates[prv]).astype("timedelta64[D]").astype(int)
                    srp = surprises[prv]
                else:
                    dsnc = 90
                    srp = 0.0
                days_to.append(dto)
                days_since.append(dsnc)
                last_surp.append(srp)

            df["Days_To_Earnings"] = np.clip(np.array(days_to) / 90.0, 0.0, 1.0)
            df["Days_Since_Earnings"] = np.clip(np.array(days_since) / 90.0, 0.0, 1.0)
            df["In_Earnings_Window"] = ((np.array(days_to) <= 3) | (np.array(days_since) <= 3)).astype(float)
            df["Last_Earnings_Surprise"] = np.clip(np.array(last_surp) / 20.0, -1.0, 1.0)
        except Exception as e:
            log.warning("Could not compute earnings features for %s: %s", ticker, e)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# PCA dimensionality reduction
# ─────────────────────────────────────────────────────────────────────────────

def apply_pca(
    X: pd.DataFrame,
    n_components: int = config.PCA_COMPONENTS,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, PCA, StandardScaler]:
    """
    Standardise features then apply PCA.
    Returns (transformed DataFrame, fitted PCA, fitted scaler).
    """
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    cols = [f"PC{i+1}" for i in range(n_components)]
    return pd.DataFrame(X_pca, index=X.index, columns=cols), pca, scaler


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline helper
# ─────────────────────────────────────────────────────────────────────────────

def prepare_dataset(
    stock_df:  pd.DataFrame,
    gold_df:   pd.DataFrame | None = None,
    silver_df: pd.DataFrame | None = None,
    forex_df:  pd.DataFrame | None = None,   # legacy EUR/USD param
    vix_df:    pd.DataFrame | None = None,
    eurusd_df: pd.DataFrame | None = None,
    usdinr_df: pd.DataFrame | None = None,
    sp500_df:  pd.DataFrame | None = None,
    xlk_df:    pd.DataFrame | None = None,
    qqq_df:    pd.DataFrame | None = None,
    smh_df:    pd.DataFrame | None = None,
    dxy_df:    pd.DataFrame | None = None,
    yield_curve_df: pd.DataFrame | None = None,
    vix_term_df: pd.DataFrame | None = None,
    earnings_df: pd.DataFrame | None = None,
    ticker:    str = "AAPL",
    drop_na:   bool = True,
    use_external: bool = True,               # auto-load external if not supplied
    gbpusd_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Full feature engineering pipeline for a single stock.
    Returns a feature-rich DataFrame with a 'Target' column.
    Automatically loads external datasets (VIX, Gold, Silver, Forex, S&P 500, Sector ETFs, Macro, VIX Term Structure, Earnings)
    if use_external=True and the local CSVs / yfinance are available.
    """
    df = build_all_technical_features(stock_df)

    # Legacy cross-asset (EUR/USD used as forex_df)
    df = add_cross_asset_features(df, gold_df=gold_df, forex_df=forex_df if forex_df is not None else eurusd_df)

    if use_external:
        df = add_vix_features(df, vix_df=vix_df)
        df = add_commodity_features(df, gold_df=gold_df, silver_df=silver_df)
        df = add_forex_features(df, eurusd_df=eurusd_df if eurusd_df is not None else forex_df,
                                gbpusd_df=gbpusd_df, usdinr_df=usdinr_df)
        df = add_sp500_features(df, sp500_df=sp500_df)
        df = add_sector_features(df, xlk_df=xlk_df, qqq_df=qqq_df, smh_df=smh_df)
        df = add_macro_market_features(df, dxy_df=dxy_df, yield_curve_df=yield_curve_df)
        df = add_vix_term_features(df, vix_term_df=vix_term_df)
        df = add_earnings_features(df, ticker=ticker, earnings_df=earnings_df)

    df = add_target(df)


    if drop_na:
        df = df.dropna()

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import yfinance as yf
    raw = yf.download("AAPL", start="2020-01-01", end="2024-01-01",
                      progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    processed = prepare_dataset(raw)
    print("Feature columns:", list(processed.columns))
    print("Shape:", processed.shape)
    print(processed.tail(3))
