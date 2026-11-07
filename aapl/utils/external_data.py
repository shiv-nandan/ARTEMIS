"""
utils/external_data.py
-----------------------
Loads external financial data from local caches first, then Yahoo Finance (yfinance).

All functions return standard DataFrames compatible with the
feature engineering pipeline.
"""

from __future__ import annotations
import logging
import os
import numpy as np
import pandas as pd
import yfinance as yf
import config

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _yf_close(ticker: str, start: str = "1990-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """Download daily close from yfinance. Returns DataFrame with 'Close' col."""
    try:
        safe_name = ticker.replace("=", "_").replace(".", "_").replace("^", "_")
        cache_path = os.path.join(config.DATA_RAW_DIR, safe_name + ".csv")
        if not force_refresh and os.path.isfile(cache_path):
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            close_col = next((c for c in ("Close", "VIX_Close", "Gold_Close", "Silver_Close", "EURUSD", "USDINR", "SP500_Close", "XLK_Close", "QQQ_Close", "SMH_Close", "DXY_Close", "TNX_Yield", "IRX_Yield", "VIX3M_Close", "VVIX_Close") if c in cached.columns), None)
            if close_col:
                close = pd.to_numeric(cached[close_col], errors="coerce").dropna().to_frame("Close")
                close.index = pd.to_datetime(close.index, errors="coerce")
                close = close.loc[close.index >= pd.Timestamp(start)]
                if not close.empty:
                    return close
        raw = yf.download(ticker, start=start, progress=False, auto_adjust=True)
        if raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        return raw[["Close"]].dropna()
    except Exception as e:
        log.warning("yfinance %s failed: %s", ticker, e)
        return pd.DataFrame()


def _yf_ohlcv(ticker: str, start: str = "2000-01-01") -> pd.DataFrame:
    """Download full OHLCV from yfinance. Returns DataFrame with standard columns."""
    try:
        raw = yf.download(ticker, start=start, progress=False, auto_adjust=True)
        if raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
        return raw[cols].dropna()
    except Exception as e:
        log.warning("yfinance OHLCV %s failed: %s", ticker, e)
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# VIX
# ─────────────────────────────────────────────────────────────────────────────

def load_vix(start: str = "1990-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load VIX daily closing values from yfinance (^VIX).
    Returns DataFrame with column [VIX_Close].
    """
    raw = _yf_close("^VIX", start=start, force_refresh=force_refresh)
    if raw.empty:
        log.warning("VIX: no data returned from yfinance ^VIX")
        return pd.DataFrame()
    raw = raw.rename(columns={"Close": "VIX_Close"})
    log.info("VIX: %d rows from yfinance ^VIX (%s → %s)",
             len(raw), raw.index[0].date(), raw.index[-1].date())
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Gold
# ─────────────────────────────────────────────────────────────────────────────

def load_gold(start: str = "1978-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load daily Gold price from yfinance (GC=F, fallback GLD).
    Returns DataFrame with column [Gold_Close].
    """
    for ticker in ["GC=F", "GLD"]:
        raw = _yf_close(ticker, start=start, force_refresh=force_refresh)
        if not raw.empty:
            raw = raw.rename(columns={"Close": "Gold_Close"})
            log.info("Gold: %d rows from yfinance %s (%s → %s)",
                     len(raw), ticker, raw.index[0].date(), raw.index[-1].date())
            return raw
    log.warning("Gold: no data returned from yfinance")
    return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# Silver
# ─────────────────────────────────────────────────────────────────────────────

def load_silver(start: str = "1978-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load daily Silver price from yfinance (SI=F, fallback SLV).
    Returns DataFrame with column [Silver_Close].
    """
    for ticker in ["SI=F", "SLV"]:
        raw = _yf_close(ticker, start=start, force_refresh=force_refresh)
        if not raw.empty:
            raw = raw.rename(columns={"Close": "Silver_Close"})
            log.info("Silver: %d rows from yfinance %s (%s → %s)",
                     len(raw), ticker, raw.index[0].date(), raw.index[-1].date())
            return raw
    log.warning("Silver: no data returned from yfinance")
    return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# EUR/USD Forex
# ─────────────────────────────────────────────────────────────────────────────

def load_eurusd(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load EUR/USD exchange rate from yfinance (EURUSD=X).
    Returns DataFrame with column [EURUSD].
    """
    raw = _yf_close("EURUSD=X", start=start, force_refresh=force_refresh)
    if raw.empty:
        log.warning("EURUSD: no data returned from yfinance")
        return pd.DataFrame()
    raw = raw.rename(columns={"Close": "EURUSD"})
    log.info("EURUSD: %d rows from yfinance (%s → %s)",
             len(raw), raw.index[0].date(), raw.index[-1].date())
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# USD/INR
# ─────────────────────────────────────────────────────────────────────────────

def load_usdinr(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load USD/INR exchange rate from yfinance (INR=X or USDINR=X).
    Returns DataFrame with column [USDINR].
    """
    for ticker in ["INR=X", "USDINR=X"]:
        raw = _yf_close(ticker, start=start, force_refresh=force_refresh)
        if not raw.empty:
            raw = raw.rename(columns={"Close": "USDINR"})
            log.info("USDINR: %d rows from yfinance %s (%s → %s)",
                     len(raw), ticker, raw.index[0].date(), raw.index[-1].date())
            return raw
    log.warning("USDINR: no data returned from yfinance")
    return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# S&P 500 Index
# ─────────────────────────────────────────────────────────────────────────────

def load_sp500(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load S&P 500 index level from yfinance (^GSPC).
    Returns DataFrame with column [SP500_Close].
    """
    raw = _yf_close("^GSPC", start=start, force_refresh=force_refresh)
    if raw.empty:
        log.warning("S&P 500: no data returned from yfinance ^GSPC")
        return pd.DataFrame()
    raw = raw.rename(columns={"Close": "SP500_Close"})
    log.info("S&P 500: %d rows from yfinance ^GSPC (%s → %s)",
             len(raw), raw.index[0].date(), raw.index[-1].date())
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Sector & Peer ETFs (XLK, QQQ, SMH)
# ─────────────────────────────────────────────────────────────────────────────

def load_xlk(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """Technology Select Sector SPDR Fund (XLK). Returns DataFrame with [XLK_Close]."""
    raw = _yf_close("XLK", start=start, force_refresh=force_refresh)
    if raw.empty:
        log.warning("XLK: no data returned from yfinance")
        return pd.DataFrame()
    return raw.rename(columns={"Close": "XLK_Close"})


def load_qqq(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """Invesco QQQ Trust (Nasdaq 100 ETF). Returns DataFrame with [QQQ_Close]."""
    raw = _yf_close("QQQ", start=start, force_refresh=force_refresh)
    if raw.empty:
        log.warning("QQQ: no data returned from yfinance")
        return pd.DataFrame()
    return raw.rename(columns={"Close": "QQQ_Close"})


def load_smh(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """VanEck Semiconductor ETF (SMH). Returns DataFrame with [SMH_Close]."""
    raw = _yf_close("SMH", start=start, force_refresh=force_refresh)
    if raw.empty:
        log.warning("SMH: no data returned from yfinance")
        return pd.DataFrame()
    return raw.rename(columns={"Close": "SMH_Close"})


# ─────────────────────────────────────────────────────────────────────────────
# US Dollar Index & Treasury Yield Curve Spread
# ─────────────────────────────────────────────────────────────────────────────

def load_dxy(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """US Dollar Index (DX-Y.NYB, fallback UUP). Returns DataFrame with [DXY_Close]."""
    for sym in ["DX-Y.NYB", "UUP"]:
        raw = _yf_close(sym, start=start, force_refresh=force_refresh)
        if not raw.empty:
            return raw.rename(columns={"Close": "DXY_Close"})
    log.warning("DXY: no data returned from yfinance")
    return pd.DataFrame()


def load_yield_curve(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    10-Year Treasury Yield (^TNX) and 13-Week T-Bill Yield (^IRX).
    Returns DataFrame with [TNX_Yield, IRX_Yield, Yield_Spread_10Y_3M].
    """
    tnx = _yf_close("^TNX", start=start, force_refresh=force_refresh)
    irx = _yf_close("^IRX", start=start, force_refresh=force_refresh)
    if tnx.empty or irx.empty:
        log.warning("Yield curve: missing TNX or IRX data")
        return pd.DataFrame()
    df = pd.DataFrame(index=tnx.index)
    df["TNX_Yield"] = tnx["Close"]
    df["IRX_Yield"] = irx["Close"].reindex(tnx.index, method="ffill")
    df["Yield_Spread_10Y_3M"] = df["TNX_Yield"] - df["IRX_Yield"]
    return df


def load_vix_term_structure(start: str = "2000-01-01", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load CBOE 3-Month Volatility (^VIX3M) and Volatility of VIX (^VVIX).
    Returns DataFrame with columns [VIX3M_Close, VVIX_Close].
    """
    vix3m = _yf_close("^VIX3M", start=start, force_refresh=force_refresh)
    vvix = _yf_close("^VVIX", start=start, force_refresh=force_refresh)
    if vix3m.empty or vvix.empty:
        log.warning("VIX term structure: missing VIX3M or VVIX")
        return pd.DataFrame()
    df = pd.DataFrame(index=vix3m.index)
    df["VIX3M_Close"] = vix3m["Close"]
    df["VVIX_Close"] = vvix["Close"].reindex(vix3m.index).ffill()
    log.info("VIX Term Structure: %d rows (%s → %s)",
             len(df), df.index[0].date(), df.index[-1].date())
    return df


def load_earnings_calendar(ticker: str = "AAPL", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load historical earnings report dates and surprises for ticker.
    Returns DataFrame with [EPS Estimate, Reported EPS, Surprise(%)].
    """
    cache_path = os.path.join(config.DATA_RAW_DIR, f"{ticker}_earnings.csv")
    if not force_refresh and os.path.isfile(cache_path):
        try:
            cached = pd.read_csv(cache_path, index_col=0)
            cached.index = pd.to_datetime(cached.index, utc=True).tz_convert(None).normalize()
            log.info("Earnings (%s): %d records from cache", ticker, len(cached))
            return cached
        except Exception as e:
            log.warning("Could not read cached earnings for %s: %s", ticker, e)
    try:
        t = yf.Ticker(ticker)
        ed = t.get_earnings_dates(limit=100)
        if ed is not None and not ed.empty:
            ed.to_csv(cache_path)
            ed.index = pd.to_datetime(ed.index, utc=True).tz_convert(None).normalize()
            log.info("Earnings (%s): %d records fetched via yfinance", ticker, len(ed))
            return ed
    except Exception as e:
        log.warning("Failed to fetch earnings for %s: %s", ticker, e)
    return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# NSE India stocks
# ─────────────────────────────────────────────────────────────────────────────

def load_nifty_stock(symbol: str, start: str = "2000-01-01") -> pd.DataFrame:
    """
    Load a Nifty 50 / NSE stock OHLCV from yfinance ({symbol}.NS).
    Returns DataFrame with standard OHLCV columns.
    """
    yf_ticker = f"{symbol}.NS"
    df = _yf_ohlcv(yf_ticker, start=start)
    if df.empty:
        log.warning("%s: no data returned from yfinance", yf_ticker)
    else:
        log.info("%s: %d rows from yfinance (%s → %s)",
                 yf_ticker, len(df), df.index[0].date(), df.index[-1].date())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Load everything at once
# ─────────────────────────────────────────────────────────────────────────────

def load_all_external(start: str = "2000-01-01") -> dict:
    """Load all external datasets via yfinance. Returns dict of DataFrames."""
    return {
        "vix":            load_vix(start=start),
        "gold":           load_gold(start=start),
        "silver":         load_silver(start=start),
        "eurusd":         load_eurusd(start=start),
        "usdinr":         load_usdinr(start=start),
        "sp500":          load_sp500(start=start),
        "xlk":            load_xlk(start=start),
        "qqq":            load_qqq(start=start),
        "smh":            load_smh(start=start),
        "dxy":            load_dxy(start=start),
        "yield_curve":    load_yield_curve(start=start),
        "vix_term":       load_vix_term_structure(start=start),
        "earnings_aapl":  load_earnings_calendar("AAPL"),
    }



# ─────────────────────────────────────────────────────────────────────────────
# Dashboard data source status
# ─────────────────────────────────────────────────────────────────────────────

def data_source_status() -> list:
    """Returns list of dicts for the /api/data_sources dashboard endpoint."""
    return [
        {"name": "Yahoo Finance",    "type": "live",     "status": "active",
         "desc": "Real-time OHLCV — stocks, ETFs, indices, forex, commodities", "icon": "📡"},
        {"name": "VIX Fear Index",   "type": "yfinance", "status": "active",
         "desc": "CBOE VIX (yfinance ^VIX)",                                    "icon": "😨"},
        {"name": "Gold Prices",      "type": "yfinance", "status": "active",
         "desc": "Gold Futures GC=F (yfinance)",                                "icon": "🥇"},
        {"name": "Silver Prices",    "type": "yfinance", "status": "active",
         "desc": "Silver Futures SI=F (yfinance)",                              "icon": "🥈"},
        {"name": "EUR/USD Forex",    "type": "yfinance", "status": "active",
         "desc": "EUR/USD (yfinance EURUSD=X)",                                 "icon": "💱"},
        {"name": "USD/INR",          "type": "yfinance", "status": "active",
         "desc": "USD/INR exchange rate (yfinance INR=X)",                      "icon": "₹"},
        {"name": "Tech Sector (XLK)", "type": "yfinance", "status": "active",
         "desc": "Technology Select Sector SPDR ETF",                          "icon": "💻"},
        {"name": "Nasdaq 100 (QQQ)", "type": "yfinance", "status": "active",
         "desc": "Invesco QQQ Trust Benchmark",                                "icon": "📈"},
        {"name": "Semiconductors (SMH)","type": "yfinance", "status": "active",
         "desc": "VanEck Semiconductor Hardware ETF",                           "icon": "⚡"},
        {"name": "US Dollar Index",   "type": "yfinance", "status": "active",
         "desc": "DXY Currencies Index (DX-Y.NYB)",                             "icon": "💵"},
        {"name": "Treasury Yield Curve","type": "yfinance", "status": "active",
         "desc": "10Y-3M Spread (^TNX - ^IRX)",                                "icon": "📊"},
        {"name": "VIX Term & Vol-of-Vol","type": "yfinance", "status": "active",
         "desc": "3M VIX (^VIX3M) & Volatility-of-Vol (^VVIX)",                 "icon": "🌪️"},
        {"name": "Earnings Calendar", "type": "yfinance", "status": "active",
         "desc": "Quarterly Earnings Dates, Windows & EPS Surprise Drift",      "icon": "📅"},
        {"name": "NSE India Stocks", "type": "yfinance", "status": "active",
         "desc": "Nifty 50 OHLCV (yfinance .NS suffix)",                        "icon": "🇮🇳"},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s | %(message)s")
    print("\n── External Data Sources (yfinance only) ──────────────────")
    ext = load_all_external(start="2020-01-01")
    for name, df in ext.items():
        if df.empty:
            print(f"  [--] {name:10s}  no data")
        else:
            print(f"  [OK] {name:10s}  {len(df):6d} rows"
                  f"  [{df.index[0].date()} to {df.index[-1].date()}]"
                  f"  cols={list(df.columns)}")

    print("\n── Data Source Status ──────────────────────────────────────")
    for s in data_source_status():
        print(f"  [OK] {s['name']:22s} ({s['type']})  {s['desc']}")
    print()
