"""
src/data/vix_loader.py

Fetches and caches daily CBOE VIX history for stress-regime slicing
(Normal: VIX < 20, Elevated: 20 <= VIX < 25, Stress: VIX >= 25).
Falls back to S&P 500 realized-volatility regime proxy if offline.
"""

import os
import ssl
import urllib.request
from typing import Dict

import numpy as np
import pandas as pd

CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
VIX_CACHE_PATH = "data/vix.csv"


def load_vix_series(vix_path: str = VIX_CACHE_PATH) -> pd.Series:
    """Loads daily VIX close prices indexed by YYYY-MM-DD using verified SSL."""
    if not os.path.exists(vix_path):
        ctx = ssl.create_default_context()
        req = urllib.request.Request(CBOE_VIX_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
            raw = resp.read()
        os.makedirs(os.path.dirname(vix_path) or ".", exist_ok=True)
        with open(vix_path, "wb") as f:
            f.write(raw)
        print(f"Downloaded CBOE VIX history -> {vix_path}")

    df = pd.read_csv(vix_path)
    date_col = next(c for c in df.columns if "DATE" in c.upper())
    close_col = next(c for c in df.columns if "CLOSE" in c.upper())
    df[date_col] = pd.to_datetime(df[date_col])
    series = df.set_index(date_col)[close_col].astype(float).sort_index()
    series.index = series.index.strftime("%Y-%m-%d")
    return series


def build_regime_masks(
    target_dates: np.ndarray,
    sp500_csv: str = "data/sp500.csv",
    stress_threshold: float = 20.0,
    allow_proxy_fallback: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Returns boolean masks over target_dates for Normal vs Stress regimes.
    Uses CBOE VIX (VIX >= stress_threshold); raises by default if VIX is unavailable
    unless allow_proxy_fallback=True is explicitly passed.
    """
    dates_str = [str(d) for d in target_dates]
    try:
        vix = load_vix_series()
        vals = np.array([vix.get(d, np.nan) for d in dates_str], dtype=float)
        if np.isnan(vals).any():
            vals = pd.Series(vals).ffill().bfill().values
        stress = vals >= stress_threshold
        print(f"VIX regime slicing (threshold >= {stress_threshold}): {stress.sum()}/{len(stress)} stress days")
        return {"normal": ~stress, "stress": stress, "vix": vals}
    except Exception as e:
        if not allow_proxy_fallback:
            raise RuntimeError(f"CBOE VIX data unavailable ({e}) and allow_proxy_fallback=False.") from e
        print(f"VIX unavailable ({e}); using 21-day realized market volatility proxy (top 25% stress).")
        df_px = pd.read_csv(sp500_csv)
        df_px["Date"] = pd.to_datetime(df_px["Date"]).dt.strftime("%Y-%m-%d")
        df_px = df_px.set_index("Date").sort_index()
        mkt_ret = np.log(df_px.mean(axis=1) / df_px.mean(axis=1).shift(1))
        rvol = mkt_ret.rolling(21).std() * np.sqrt(252) * 100.0
        vals = np.array([rvol.get(d, np.nan) for d in dates_str], dtype=float)
        vals = pd.Series(vals).ffill().bfill().values
        cutoff = np.nanpercentile(vals, 75)
        stress = vals >= cutoff
        return {"normal": ~stress, "stress": stress, "vix": vals}
