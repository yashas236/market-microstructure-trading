"""Scan the strategy across horizon x direction x cost — full transparency.

    python -m examples.config_scan

Reports GROSS and NET (after-cost) returns for every configuration so the
headline result is not cherry-picked. The takeaway: gross edges are small and
horizon-dependent (reversion at the 1-bar/5-minute scale from the bid-ask
bounce; momentum at 15 minutes), and transaction costs decide what survives.
Treat these as IN-SAMPLE over a single 60-day window.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
OUT = os.path.join(_ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

import numpy as np
import pandas as pd

from microstructure import backtest, microstructure_signal
from microstructure.data import fetch_intraday, synthetic_ohlcv, periods_per_year

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN"]
CONFIGS = [("5m", "60d"), ("15m", "60d"), ("1h", "730d")]


def scan_live():
    rows = []
    for interval, period in CONFIGS:
        try:
            data = fetch_intraday(TICKERS, interval=interval, period=period)
        except Exception as e:
            print(f"[!] {interval}: fetch failed ({type(e).__name__}); skipping.")
            continue
        ppy = periods_per_year(interval)
        for direction in ("momentum", "reversion"):
            for cost in (0.0, 2.0):
                g, n, w, t, dd = [], [], [], [], []
                for tk, df in data.items():
                    sig = microstructure_signal(df, direction=direction)
                    r0 = backtest(df["close"], sig, cost_bps=0, periods_per_year=ppy)
                    r = backtest(df["close"], sig, cost_bps=cost, periods_per_year=ppy)
                    g.append(r0.metrics["total_return"]); n.append(r.metrics["total_return"])
                    w.append(r.metrics["win_rate"]); t.append(r.metrics["n_trades"])
                    dd.append(r.metrics["max_drawdown"])
                rows.append(dict(interval=interval, direction=direction, cost_bps=cost,
                                 gross=np.mean(g), net=np.mean(n), win_rate=np.mean(w),
                                 trades=np.mean(t), max_dd=np.mean(dd)))
    return pd.DataFrame(rows)


def scan_offline():
    print("[!] No live data; scanning direction x cost on synthetic 5m data only.\n")
    data = {f"SYN{i+1}": synthetic_ohlcv(n=3000, seed=i) for i in range(4)}
    ppy = periods_per_year("5m")
    rows = []
    for direction in ("momentum", "reversion"):
        for cost in (0.0, 2.0):
            g, n, w = [], [], []
            for df in data.values():
                sig = microstructure_signal(df, direction=direction)
                g.append(backtest(df["close"], sig, 0, ppy).metrics["total_return"])
                res = backtest(df["close"], sig, cost, ppy)
                n.append(res.metrics["total_return"]); w.append(res.metrics["win_rate"])
            rows.append(dict(interval="5m(syn)", direction=direction, cost_bps=cost,
                             gross=np.mean(g), net=np.mean(n), win_rate=np.mean(w),
                             trades=float("nan"), max_dd=float("nan")))
    return pd.DataFrame(rows)


def main():
    df = scan_live()
    if df.empty:
        df = scan_offline()
    show = df.copy()
    for c in ("gross", "net", "win_rate", "max_dd"):
        show[c] = (show[c] * 100).round(2)
    print(show.to_string(index=False))
    path = os.path.join(OUT, "config_scan.csv")
    df.round(5).to_csv(path, index=False)
    print("\nwrote", os.path.relpath(path, _ROOT))


if __name__ == "__main__":
    main()
