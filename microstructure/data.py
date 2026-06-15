"""Intraday OHLCV data: live (Yahoo Finance) with a synthetic offline fallback."""
from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_BARS_PER_DAY = {"1m": 390, "2m": 195, "5m": 78, "15m": 26, "30m": 13, "60m": 7, "90m": 5, "1h": 7, "1d": 1}


def periods_per_year(interval: str) -> int:
    return int(_BARS_PER_DAY.get(interval, 1) * 252)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: str(c).lower() for c in df.columns})
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    return df[keep].dropna()


def fetch_intraday(
    tickers: List[str], interval: str = "5m", period: str = "60d"
) -> Dict[str, pd.DataFrame]:
    """Return {ticker: OHLCV DataFrame}. Raises if nothing usable comes back."""
    import yfinance as yf

    raw = yf.download(
        tickers, period=period, interval=interval, group_by="ticker",
        auto_adjust=True, progress=False, threads=True,
    )
    out: Dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        for tk in tickers:
            if tk in raw.columns.get_level_values(0):
                df = _normalize(raw[tk])
                if len(df) > 50:
                    out[tk] = df
    else:  # single ticker
        df = _normalize(raw)
        if len(df) > 50:
            out[tickers[0]] = df
    if not out:
        raise RuntimeError("no usable intraday data returned")
    return out


def synthetic_ohlcv(n: int = 3000, seed: int = 0, start: float = 100.0) -> pd.DataFrame:
    """Reproducible synthetic intraday bars with mild momentum and volume spikes.

    Used for offline runs and tests. Momentum is injected so microstructure
    signals have *some* edge to detect; this is clearly labelled as synthetic.
    """
    rng = np.random.default_rng(seed)
    # AR(1) drift in returns -> short-horizon momentum
    eps = rng.normal(0, 0.0015, n)
    drift = np.zeros(n)
    for i in range(1, n):
        drift[i] = 0.25 * drift[i - 1] + eps[i]
    close = start * np.exp(np.cumsum(drift))
    open_ = np.concatenate([[start], close[:-1]])
    # intrabar high/low consistent with direction
    spread = np.abs(rng.normal(0, 0.0012, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    base_vol = rng.lognormal(mean=11, sigma=0.4, size=n)
    spikes = (rng.random(n) > 0.95) * rng.lognormal(mean=12, sigma=0.3, size=n)
    volume = (base_vol + spikes).astype(int)
    idx = pd.date_range("2026-01-01 09:30", periods=n, freq="5min")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )
