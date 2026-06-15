"""Backtest the microstructure strategy on four stocks.

    python -m examples.run_backtest
    python -m examples.run_backtest AAPL MSFT NVDA AMZN

Pulls 5-minute intraday bars from Yahoo Finance (last 60 days); if that fails
it falls back to reproducible synthetic data so the demo always runs. Prints a
per-stock + portfolio metrics table and saves an equity-curve chart, a
signal-detail panel, and a metrics CSV to outputs/.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
OUT = os.path.join(_ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from microstructure import backtest, microstructure_signal
from microstructure.data import fetch_intraday, synthetic_ohlcv, periods_per_year

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN"]
# Headline configuration. The config scan (examples/config_scan.py) shows why:
# at the 15-minute horizon the imbalance signal carries a small *momentum* edge
# that survives realistic costs, whereas 5-minute trading is cost-dominated.
INTERVAL, PERIOD, COST_BPS, DIRECTION = "15m", "60d", 2.0, "momentum"


def load(tickers):
    try:
        data = fetch_intraday(tickers, interval=INTERVAL, period=PERIOD)
        print(f"Using live {INTERVAL} data ({PERIOD}) for {list(data)}.\n")
        return data, periods_per_year(INTERVAL), False
    except Exception as e:
        print(f"[!] Live fetch failed ({type(e).__name__}); using synthetic data.\n")
        data = {f"SYN{i+1}": synthetic_ohlcv(n=3000, seed=i) for i in range(len(tickers))}
        return data, periods_per_year("5m"), True


def main(tickers):
    data, ppy, synthetic = load(tickers)

    results, rows = {}, []
    for tk, df in data.items():
        sig = microstructure_signal(df, direction=DIRECTION)
        res = backtest(df["close"], sig, cost_bps=COST_BPS, periods_per_year=ppy)
        results[tk] = (df, sig, res)
        rows.append({"ticker": tk, **res.metrics})

    # equal-weight portfolio across the per-stock net-return streams
    net = pd.DataFrame({tk: results[tk][2].net_returns for tk in results}).fillna(0)
    port_ret = net.mean(axis=1)
    port_equity = (1 + port_ret).cumprod()
    port_dd = float((port_equity / port_equity.cummax() - 1).min())
    rows.append({
        "ticker": "PORTFOLIO", "total_return": float(port_equity.iloc[-1] - 1),
        "win_rate": float("nan"), "avg_trade_return": float("nan"),
        "n_trades": int(sum(results[tk][2].metrics["n_trades"] for tk in results)),
        "max_drawdown": port_dd,
        "sharpe": float(port_ret.mean() / port_ret.std() * (ppy ** 0.5)) if port_ret.std() > 0 else 0.0,
        "exposure": float("nan"), "n_bars": len(port_equity),
    })

    table = pd.DataFrame(rows).set_index("ticker")
    pd.set_option("display.width", 160)
    print("=== Backtest metrics ({} {}, {} signal, cost = {:.0f} bps/turn) ===".format(
        INTERVAL, PERIOD, DIRECTION, COST_BPS))
    print(table[["total_return", "win_rate", "avg_trade_return", "n_trades",
                 "max_drawdown", "sharpe", "exposure"]].to_string(
        formatters={
            "total_return": "{:.2%}".format, "win_rate": "{:.1%}".format,
            "avg_trade_return": "{:.3%}".format, "max_drawdown": "{:.2%}".format,
            "sharpe": "{:.2f}".format, "exposure": "{:.1%}".format,
        }))

    csv_path = os.path.join(OUT, "backtest_metrics.csv")
    table.to_csv(csv_path)
    print("\nwrote", os.path.relpath(csv_path, _ROOT))

    _plot_equity(results, port_equity)
    _plot_signal_detail(*next(iter(results.items())))
    if synthetic:
        print("\n[note] Figures use SYNTHETIC data (no live feed). Re-run online for real quotes.")


def _plot_equity(results, port_equity):
    fig, ax = plt.subplots(figsize=(10, 5))
    for tk, (_, _, res) in results.items():
        ax.plot(res.equity.values, lw=1.1, alpha=0.8, label=tk)
    ax.plot(port_equity.values, lw=2.4, color="black", label="PORTFOLIO (eq-wt)")
    ax.axhline(1.0, color="grey", lw=0.6)
    ax.set_title("Strategy equity curves (growth of 1)")
    ax.set_xlabel("bar")
    ax.set_ylabel("equity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "equity_curves.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(p, _ROOT))


def _plot_signal_detail(ticker, bundle):
    df, sig, res = bundle
    window = slice(0, min(600, len(df)))  # first chunk for readability
    d = df.iloc[window]
    s = sig.iloc[window]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True, height_ratios=[3, 1, 1])
    ax[0].plot(d.index, d["close"], color="navy", lw=1)
    longs = d.index[s == 1]
    shorts = d.index[s == -1]
    ax[0].scatter(longs, d.loc[longs, "close"], marker="^", color="green", s=22, label="long")
    ax[0].scatter(shorts, d.loc[shorts, "close"], marker="v", color="red", s=22, label="short")
    ax[0].set_title(f"{ticker}: price with microstructure signals")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)

    from microstructure.signals import close_location_value, volume_zscore
    ax[1].plot(d.index, close_location_value(d), color="purple", lw=0.9)
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].set_ylabel("OBI proxy")
    ax[1].grid(alpha=0.25)
    ax[2].plot(d.index, volume_zscore(d["volume"]), color="darkorange", lw=0.9)
    ax[2].axhline(0, color="grey", lw=0.5)
    ax[2].set_ylabel("volume z")
    ax[2].grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "signal_detail.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(p, _ROOT))


if __name__ == "__main__":
    tickers = sys.argv[1:] or DEFAULT_TICKERS
    main(tickers)
