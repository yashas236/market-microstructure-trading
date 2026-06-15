"""Market-microstructure signals derived from intraday OHLCV bars.

True limit-order-book data (per-level bid/ask sizes) is not freely available, so
the order-book-imbalance and bid-ask-spread signals here are computed from
well-established OHLCV-based *estimators*. Each is documented with its source.
If genuine L1 quote sizes are available, :func:`order_flow_imbalance` consumes
them directly.

Columns expected on the input DataFrame: open, high, low, close, volume.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def close_location_value(df: pd.DataFrame) -> pd.Series:
    """Order-book-imbalance proxy in [-1, +1] (a.k.a. close location value).

        CLV = ((close - low) - (high - close)) / (high - low)

    +1 means the bar closed on its high (net buying pressure); -1 on its low
    (net selling pressure). This is the OHLCV proxy for signed order-flow
    imbalance when a true order book is unavailable.
    """
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    clv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng
    return clv.fillna(0.0).clip(-1, 1)


def order_flow_imbalance(bid_size: pd.Series, ask_size: pd.Series) -> pd.Series:
    """True L1 order-book imbalance from quote sizes, in [-1, +1].

        OFI = (bid_size - ask_size) / (bid_size + ask_size)

    Positive = more size resting on the bid (buy pressure). Use this when real
    quote data is available; otherwise use :func:`close_location_value`.
    """
    total = (bid_size + ask_size).replace(0, np.nan)
    return ((bid_size - ask_size) / total).fillna(0.0).clip(-1, 1)


def corwin_schultz_spread(df: pd.DataFrame) -> pd.Series:
    """Estimate the proportional bid-ask spread from high/low prices.

    Corwin & Schultz (2012, Journal of Finance), "A Simple Way to Estimate the
    Bid-Ask Spread from Daily High and Low Prices". Uses two consecutive bars'
    high-low ranges. Negative estimates are floored at zero, as in the paper.
    Returned as a proportional spread (e.g. 0.001 = 10 bps).
    """
    high, low = df["high"], df["low"]
    # single-bar log range squared
    beta = (np.log(high / low) ** 2)
    beta = beta + beta.shift(1)  # sum over two consecutive bars
    # two-bar high and low
    hi2 = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
    lo2 = pd.concat([low, low.shift(1)], axis=1).min(axis=1)
    gamma = np.log(hi2 / lo2) ** 2

    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return spread.clip(lower=0).fillna(0.0)


def relative_volume(volume: pd.Series, window: int = 20) -> pd.Series:
    """Volume relative to its trailing moving average (1.0 = average)."""
    ma = volume.rolling(window, min_periods=1).mean()
    return (volume / ma.replace(0, np.nan)).fillna(1.0)


def volume_zscore(volume: pd.Series, window: int = 20) -> pd.Series:
    """Standardized volume surprise over a trailing window."""
    m = volume.rolling(window, min_periods=2).mean()
    s = volume.rolling(window, min_periods=2).std()
    return ((volume - m) / s.replace(0, np.nan)).fillna(0.0)
