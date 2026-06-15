"""Offline tests for signals and the backtester.

    python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from microstructure import (
    backtest,
    microstructure_signal,
    close_location_value,
    corwin_schultz_spread,
    order_flow_imbalance,
)
from microstructure.data import synthetic_ohlcv


def _ramp(prices):
    return pd.Series(prices, index=pd.date_range("2026-01-01", periods=len(prices), freq="5min"))


def test_no_lookahead():
    """A signal at bar t must only affect returns from bar t+1 onward."""
    price = _ramp([100, 101, 102, 103])
    signal = pd.Series([1, 0, 0, 0], index=price.index)  # only bar 0 flags long
    res = backtest(price, signal, cost_bps=0)
    # position is shifted: no exposure on bar 0's return, exposure on bar 1.
    assert res.positions.iloc[0] == 0
    assert res.positions.iloc[1] == 1
    assert res.net_returns.iloc[0] == 0


def test_long_only_uptrend_profits():
    price = _ramp(np.linspace(100, 120, 50))
    signal = pd.Series(1, index=price.index)
    res = backtest(price, signal, cost_bps=0)
    assert res.metrics["total_return"] > 0
    assert res.metrics["n_trades"] == 1
    assert res.metrics["win_rate"] == 1.0


def test_costs_reduce_return():
    df = synthetic_ohlcv(n=1500, seed=1)
    sig = microstructure_signal(df)
    cheap = backtest(df["close"], sig, cost_bps=0).metrics["total_return"]
    pricey = backtest(df["close"], sig, cost_bps=20).metrics["total_return"]
    assert pricey < cheap


def test_max_drawdown_known():
    # equity 1 -> 1.2 -> 0.9 : peak 1.2, trough 0.9 => dd = 0.9/1.2 - 1 = -0.25
    price = _ramp([100, 120, 90])
    signal = pd.Series([1, 1, 1], index=price.index)
    res = backtest(price, signal, cost_bps=0)
    assert res.metrics["max_drawdown"] == pytest.approx(-0.25, abs=1e-9)


def test_trade_extraction_counts_sides():
    price = _ramp([100, 101, 102, 103, 104, 105])
    signal = pd.Series([1, 1, 0, -1, -1, 0], index=price.index)
    res = backtest(price, signal, cost_bps=0)
    sides = list(res.trades["side"])
    assert sides == ["long", "short"]
    assert res.metrics["n_trades"] == 2


def test_signal_in_valid_range():
    df = synthetic_ohlcv(n=1000, seed=2)
    sig = microstructure_signal(df)
    assert set(sig.unique()).issubset({-1, 0, 1})


def test_clv_bounds():
    df = synthetic_ohlcv(n=500, seed=3)
    clv = close_location_value(df)
    assert clv.between(-1, 1).all()


def test_corwin_schultz_nonnegative():
    df = synthetic_ohlcv(n=500, seed=4)
    spread = corwin_schultz_spread(df)
    assert (spread >= 0).all()
    assert np.isfinite(spread).all()


def test_order_flow_imbalance_directional():
    bid = pd.Series([100, 50, 0])
    ask = pd.Series([0, 50, 100])
    ofi = order_flow_imbalance(bid, ask)
    assert ofi.iloc[0] == pytest.approx(1.0)    # all bid
    assert ofi.iloc[1] == pytest.approx(0.0)    # balanced
    assert ofi.iloc[2] == pytest.approx(-1.0)   # all ask
