"""Vectorized backtester for intraday signals.

Design choices that keep results honest:

* **No look-ahead.** A signal computed from data up to bar *t* is acted on at
  bar *t+1* (positions are shifted forward one bar before they earn returns).
* **Transaction costs.** Every change in position pays ``cost_bps`` of notional
  turnover, so churn is penalized.
* **Round-trip trades.** Performance is also broken into discrete trades (a held
  position from entry to exit) so the win rate is a real per-trade statistic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity: pd.Series
    net_returns: pd.Series
    positions: pd.Series
    trades: pd.DataFrame
    metrics: dict

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"BacktestResult(total_return={m['total_return']:.2%}, "
            f"win_rate={m['win_rate']:.1%}, max_dd={m['max_drawdown']:.2%}, "
            f"trades={m['n_trades']})"
        )


def _extract_trades(positions: pd.Series, net_ret: pd.Series, price: pd.Series) -> pd.DataFrame:
    """Break the position series into round-trip trades with per-trade returns."""
    rows = []
    pos = positions.values
    idx = positions.index
    i, n = 0, len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        side = pos[i]
        start = i
        while i < n and pos[i] == side:
            i += 1
        seg = net_ret.iloc[start:i]
        trade_ret = float((1 + seg).prod() - 1)
        rows.append(
            dict(
                entry_time=idx[start],
                exit_time=idx[i - 1],
                side="long" if side > 0 else "short",
                bars_held=i - start,
                entry_price=float(price.iloc[start]),
                exit_price=float(price.iloc[i - 1]),
                return_pct=trade_ret,
            )
        )
    return pd.DataFrame(rows)


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def backtest(
    price: pd.Series,
    signal: pd.Series,
    cost_bps: float = 5.0,
    periods_per_year: int = 19656,  # 5-min bars: 78/day * 252
) -> BacktestResult:
    """Run a backtest of ``signal`` (-1/0/+1) on a ``price`` series.

    Parameters
    ----------
    cost_bps : one-way cost per unit turnover, in basis points.
    periods_per_year : bars per year, for annualizing the Sharpe ratio.
    """
    price = price.astype(float)
    signal = signal.reindex(price.index).fillna(0).clip(-1, 1)

    positions = signal.shift(1).fillna(0)          # act next bar -> no look-ahead
    bar_ret = price.pct_change().fillna(0)
    gross = positions * bar_ret
    turnover = positions.diff().abs().fillna(positions.abs())
    cost = turnover * (cost_bps / 1e4)
    net = gross - cost

    equity = (1 + net).cumprod()
    trades = _extract_trades(positions, net, price)

    wins = trades["return_pct"] > 0 if len(trades) else pd.Series([], dtype=bool)
    vol = net.std()
    metrics = {
        "total_return": float(equity.iloc[-1] - 1),
        "avg_trade_return": float(trades["return_pct"].mean()) if len(trades) else 0.0,
        "win_rate": float(wins.mean()) if len(trades) else 0.0,
        "n_trades": int(len(trades)),
        "max_drawdown": _max_drawdown(equity),
        "sharpe": float(net.mean() / vol * np.sqrt(periods_per_year)) if vol > 0 else 0.0,
        "exposure": float((positions != 0).mean()),
        "n_bars": int(len(price)),
    }
    return BacktestResult(equity=equity, net_returns=net, positions=positions, trades=trades, metrics=metrics)
