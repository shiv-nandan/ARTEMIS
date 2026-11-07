"""Download and cache the external datasets used by ARTEMIS."""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MACRO_DIR = ROOT / "data" / "macro"
SENTIMENT_DIR = ROOT / "data" / "sentiment"


def _save_frame(frame: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    result = frame.copy()
    if result.index.name is None:
        result.index.name = "Date"
    result.to_csv(path, index=True)
    return len(result)


def refresh_market_data() -> dict:
    """Cache VIX, gold, silver, major FX pairs and S&P 500 from Yahoo Finance."""
    from utils.external_data import (
        load_vix, load_gold, load_silver, load_eurusd, load_usdinr, load_sp500,
        load_xlk, load_qqq, load_smh, load_dxy, load_vix_term_structure,
        load_earnings_calendar, _yf_close,
    )

    frames = {
        "_VIX.csv": load_vix(force_refresh=True),
        "GC_F.csv": load_gold(force_refresh=True),
        "SI_F.csv": load_silver(force_refresh=True),
        "EURUSD_X.csv": load_eurusd(force_refresh=True),
        "GBPUSD_X.csv": _yf_close("GBPUSD=X", force_refresh=True),
        "USDINR_X.csv": load_usdinr(force_refresh=True),
        "_GSPC.csv": load_sp500(force_refresh=True),
        "XLK.csv": load_xlk(force_refresh=True),
        "QQQ.csv": load_qqq(force_refresh=True),
        "SMH.csv": load_smh(force_refresh=True),
        "DX_Y_NYB.csv": load_dxy(force_refresh=True),
        "_TNX.csv": _yf_close("^TNX", force_refresh=True),
        "_IRX.csv": _yf_close("^IRX", force_refresh=True),
        "_VIX3M.csv": _yf_close("^VIX3M", force_refresh=True),
        "_VVIX.csv": _yf_close("^VVIX", force_refresh=True),
    }
    # Also refresh AAPL earnings calendar
    load_earnings_calendar("AAPL", force_refresh=True)

    saved, failures = {}, []
    for filename, frame in frames.items():
        if frame is None or frame.empty:
            failures.append(filename)
        else:
            # These files share data/raw with download_ticker's cache. Keep
            # its expected column name even when feature loaders use semantic
            # names like Gold_Close or EURUSD in memory.
            close_column = "Close" if "Close" in frame.columns else frame.columns[0]
            cache_frame = frame[[close_column]].rename(columns={close_column: "Close"})
            saved[filename] = _save_frame(cache_frame, RAW_DIR / filename)
    return {"saved": saved, "failed": failures}


FRED_SERIES = {
    "FEDFUNDS": "Federal funds rate",
    "CPIAUCSL": "Consumer price index",
    "UNRATE": "Unemployment rate",
    "DGS10": "10-year Treasury yield",
    "INDPRO": "Industrial production index",
}
FRED_RELEASE_LAGS_DAYS = {
    "FEDFUNDS": 45,
    "CPIAUCSL": 45,
    "UNRATE": 45,
    "DGS10": 1,
    "INDPRO": 45,
}


def refresh_fred_data(api_key: str | None = None) -> dict:
    """Fetch common macro indicators through the official FRED observations API."""
    key = (api_key or os.environ.get("FRED_API_KEY", "")).strip()
    if not key:
        env_path = ROOT / ".env"
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                name, separator, value = line.partition("=")
                if separator and name.strip() == "FRED_API_KEY":
                    key = value.strip().strip("\"'")
                    break
    if not key:
        raise RuntimeError("Add FRED_API_KEY to the local .env file or server environment to refresh macroeconomic data.")

    MACRO_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for series_id, label in FRED_SERIES.items():
        params = urllib.parse.urlencode({
            "series_id": series_id, "api_key": key, "file_type": "json",
            "observation_start": "2000-01-01", "sort_order": "asc",
        })
        url = "https://api.stlouisfed.org/fred/series/observations?" + params
        req = urllib.request.Request(url, headers={"User-Agent": "ARTEMIS-Financial-Research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        observations = payload.get("observations", [])
        series = pd.DataFrame(observations, columns=["date", "value"])
        if series.empty:
            raise RuntimeError(f"FRED returned no observations for {series_id}.")
        series["date"] = pd.to_datetime(series["date"], errors="coerce")
        series[series_id] = pd.to_numeric(series["value"].replace(".", np.nan), errors="coerce")
        series = series.dropna(subset=["date"]).set_index("date")[[series_id]]
        series.index = series.index + pd.to_timedelta(FRED_RELEASE_LAGS_DAYS[series_id], unit="D")
        series.to_csv(MACRO_DIR / f"{series_id}.csv", index_label="Date")
        series = series.rename(columns={series_id: f"Macro_{series_id}"})
        frames.append(series)

    combined = pd.concat(frames, axis=1).sort_index()
    combined.to_csv(MACRO_DIR / "fred_macro.csv", index_label="Date")
    return {"series": list(FRED_SERIES), "rows": len(combined)}


def refresh_fear_greed() -> dict:
    """Cache the Alternative.me Crypto Fear & Greed history (a crypto proxy)."""
    url = "https://api.alternative.me/fng/?limit=0&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "ARTEMIS-Financial-Research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    rows = payload.get("data", [])
    if not rows:
        raise RuntimeError("Fear & Greed API returned no observations.")
    frame = pd.DataFrame(rows)
    frame["Date"] = pd.to_datetime(pd.to_numeric(frame["timestamp"], errors="coerce"), unit="s", errors="coerce")
    frame["Fear_Greed_Value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["Fear_Greed_Classification"] = frame["value_classification"].astype(str)
    frame = frame.dropna(subset=["Date", "Fear_Greed_Value"]).set_index("Date").sort_index()
    count = _save_frame(frame[["Fear_Greed_Value", "Fear_Greed_Classification"]], SENTIMENT_DIR / "fear_greed.csv")
    return {"rows": count, "scope": "Crypto market sentiment proxy"}


def load_macro_frame() -> pd.DataFrame:
    path = MACRO_DIR / "fred_macro.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame = frame.apply(pd.to_numeric, errors="coerce").sort_index().ffill()
    # Values are shifted to conservative approximate release dates in refresh_fred_data.
    return frame


def load_fear_greed_frame() -> pd.DataFrame:
    path = SENTIMENT_DIR / "fear_greed.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    values = pd.to_numeric(frame.get("Fear_Greed_Value"), errors="coerce")
    # The API is crypto-specific; lag one day before joining stock features.
    return pd.DataFrame({"Crypto_Fear_Greed": values}, index=frame.index).sort_index().shift(1).fillna(50.0)


def add_cached_context_features(features: pd.DataFrame) -> pd.DataFrame:
    """Join cached macro/sentiment series without dropping earlier market history."""
    result = features.copy()
    macro_df = load_macro_frame()
    if not macro_df.empty:
        m = macro_df.reindex(result.index, method="ffill")
        if "Macro_CPIAUCSL" in m.columns:
            m["Macro_CPI_YoY"] = m["Macro_CPIAUCSL"].pct_change(252) * 100
        if "Macro_INDPRO" in m.columns:
            m["Macro_INDPRO_YoY"] = m["Macro_INDPRO"].pct_change(252) * 100
        if "Macro_FEDFUNDS" in m.columns:
            m["Macro_FEDFUNDS_Change_20"] = m["Macro_FEDFUNDS"].diff(20)
        if "Macro_DGS10" in m.columns:
            m["Macro_DGS10_Change_20"] = m["Macro_DGS10"].diff(20)
        if "Macro_UNRATE" in m.columns:
            m["Macro_UNRATE_Change_252"] = m["Macro_UNRATE"].diff(252)
        result = result.join(m, how="left")

    fng_df = load_fear_greed_frame()
    if not fng_df.empty:
        fng = fng_df.reindex(result.index, method="ffill").fillna(50.0)
        result = result.join(fng, how="left")
    return result


def load_news_frame(
    ticker: str | None = None,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Load imported CSV headlines in chunks, filtering by ticker and date range."""
    news_dir = ROOT / "data" / "news"
    if not news_dir.is_dir():
        return pd.DataFrame()
    paths = sorted(news_dir.glob("*.csv"))
    if not paths:
        return pd.DataFrame()
    frames = []
    start_date = pd.Timestamp(start).tz_localize(None).normalize() if start is not None else None
    end_date = pd.Timestamp(end).tz_localize(None).normalize() if end is not None else None
    for path in paths:
        try:
            for frame in pd.read_csv(path, chunksize=50_000):
                frame.columns = [str(column).strip() for column in frame.columns]
                lower = {column.lower(): column for column in frame.columns}
                date_col = next((lower[c] for c in lower if c in {"date", "time", "datetime", "published_at"}), None)
                text_col = next((lower[c] for c in lower if c in {"headline", "article_title", "title", "text", "news", "summary", "content"}), None)
                ticker_col = next((lower[c] for c in lower if c in {"ticker", "stock_symbol", "symbol"}), None)
                if not date_col or not text_col:
                    continue
                dates = pd.to_datetime(frame[date_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
                mask = dates.notna()
                if start_date is not None:
                    mask &= dates >= start_date
                if end_date is not None:
                    mask &= dates <= end_date
                if ticker and ticker_col:
                    mask &= frame[ticker_col].astype(str).str.upper().eq(str(ticker).upper())
                selected = frame.loc[mask]
                if not selected.empty:
                    frames.append(pd.DataFrame({
                        "Date": dates.loc[mask].reset_index(drop=True),
                        "Headline": selected[text_col].astype(str).reset_index(drop=True),
                    }))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).dropna(subset=["Date", "Headline"])
