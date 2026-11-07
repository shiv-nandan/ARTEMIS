import os
import yfinance as yf
import pandas as pd
import numpy as np

def fetch_and_cache_vix_term():
    os.makedirs("data/raw", exist_ok=True)
    vix3m_path = "data/raw/_VIX3M.csv"
    vvix_path = "data/raw/_VVIX.csv"
    
    if not os.path.exists(vix3m_path):
        print("Fetching ^VIX3M...")
        vix3m = yf.download("^VIX3M", start="2000-01-01", progress=False, auto_adjust=True)
        if isinstance(vix3m.columns, pd.MultiIndex):
            vix3m.columns = vix3m.columns.get_level_values(0)
        vix3m.to_csv(vix3m_path)
        print("Saved", vix3m_path, len(vix3m))
    else:
        print("Cached", vix3m_path)
        
    if not os.path.exists(vvix_path):
        print("Fetching ^VVIX...")
        vvix = yf.download("^VVIX", start="2000-01-01", progress=False, auto_adjust=True)
        if isinstance(vvix.columns, pd.MultiIndex):
            vvix.columns = vvix.columns.get_level_values(0)
        vvix.to_csv(vvix_path)
        print("Saved", vvix_path, len(vvix))
    else:
        print("Cached", vvix_path)

def fetch_and_cache_earnings(ticker="AAPL"):
    earn_path = f"data/raw/{ticker}_earnings.csv"
    if not os.path.exists(earn_path):
        print(f"Fetching earnings for {ticker}...")
        t = yf.Ticker(ticker)
        ed = t.get_earnings_dates(limit=100)
        if ed is not None and not ed.empty:
            ed.to_csv(earn_path)
            print("Saved", earn_path, len(ed))
    else:
        print("Cached", earn_path)

if __name__ == "__main__":
    fetch_and_cache_vix_term()
    fetch_and_cache_earnings("AAPL")

    # Test loading and engineering
    df = pd.read_csv("data/raw/AAPL.csv", index_col=0, parse_dates=True)
    
    # 1. VIX Term Structure
    vix3m = pd.read_csv("data/raw/_VIX3M.csv", index_col=0, parse_dates=True)[["Close"]].rename(columns={"Close": "VIX3M_Close"})
    vvix = pd.read_csv("data/raw/_VVIX.csv", index_col=0, parse_dates=True)[["Close"]].rename(columns={"Close": "VVIX_Close"})
    vix = pd.read_csv("data/raw/_VIX.csv", index_col=0, parse_dates=True)[["Close"]].rename(columns={"Close": "VIX_Close"}) if os.path.exists("data/raw/_VIX.csv") else pd.DataFrame()
    
    merged = df.join(vix3m, how="left").join(vvix, how="left")
    if not vix.empty:
        merged = merged.join(vix, how="left")
    merged = merged.ffill().bfill()
    
    if "VIX_Close" in merged.columns and "VIX3M_Close" in merged.columns:
        merged["VIX_Term_Ratio"] = (merged["VIX_Close"] / merged["VIX3M_Close"].replace(0, np.nan)).clip(0.4, 2.5)
    else:
        merged["VIX_Term_Ratio"] = 1.0
        
    merged["VVIX_Return_20"] = merged["VVIX_Close"].pct_change(20).fillna(0.0).clip(-1.0, 2.0)
    merged["VVIX_Ratio_SMA20"] = (merged["VVIX_Close"] / merged["VVIX_Close"].rolling(20, min_periods=1).mean()).clip(0.5, 2.0)
    
    # 2. Earnings Calendar
    ed = pd.read_csv("data/raw/AAPL_earnings.csv", index_col=0).sort_index()
    ed_dates = pd.to_datetime(ed.index, utc=True).tz_convert(None).normalize().values
    surprises = pd.to_numeric(ed["Surprise(%)"], errors="coerce").fillna(0.0).values
    trading_dates = pd.to_datetime(merged.index, utc=True).tz_convert(None).normalize().values
    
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
        
    merged["Days_To_Earnings"] = np.clip(np.array(days_to) / 90.0, 0.0, 1.0)
    merged["Days_Since_Earnings"] = np.clip(np.array(days_since) / 90.0, 0.0, 1.0)
    merged["In_Earnings_Window"] = ((np.array(days_to) <= 3) | (np.array(days_since) <= 3)).astype(float)
    merged["Last_Earnings_Surprise"] = np.clip(np.array(last_surp) / 20.0, -1.0, 1.0)
    
    new_cols = ["VIX_Term_Ratio", "VVIX_Return_20", "VVIX_Ratio_SMA20", "Days_To_Earnings", "Days_Since_Earnings", "In_Earnings_Window", "Last_Earnings_Surprise"]
    print("New engineered features preview:")
    print(merged[new_cols].tail(5))
    print("NaNs check:", merged[new_cols].isna().sum().to_dict())

