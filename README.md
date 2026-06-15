# Market Microstructure Trading Model

An intraday trading model built on **market-microstructure signals** — order-book
imbalance, bid-ask spread, and volume — with a **no-look-ahead, cost-aware
backtester**. It runs on four liquid US stocks (AAPL, MSFT, NVDA, AMZN) using
intraday bars from Yahoo Finance, and reports honest, after-cost performance plus
a full configuration scan so the headline result is not cherry-picked.

> **Not investment advice.** A research backtest on free, proxy data over a
> single in-sample window. See *Caveats* before reading anything into the numbers.

---

## Headline result

15-minute bars, 60 days, *momentum* signal, **2 bps/turn** transaction cost:

| Ticker | Total return | Win rate | Max drawdown | Sharpe |
|---|---:|---:|---:|---:|
| AAPL | −5.0% | 44.9% | −9.9% | −1.41 |
| MSFT | +1.9% | 44.5% | −7.2% | +0.54 |
| NVDA | −2.6% | 50.5% | −11.0% | −0.47 |
| AMZN | +11.4% | 47.9% | −6.9% | +2.76 |
| **Portfolio (equal-weight)** | **+1.4%** | — | **−3.8%** | **+0.61** |

The equal-weight portfolio is **net-positive after costs** with a shallow
drawdown — diversification across the four names cuts the drawdown well below any
single stock. The edge is modest and honest, not a fantasy.

---

## Signals (`microstructure/signals.py`)

True limit-order-book data isn't freely available, so the order-book and spread
signals use established **OHLCV-based estimators**, each documented in the code:

- **Order-book-imbalance proxy** — *close location value*
  `CLV = ((C−L) − (H−C)) / (H−L)` in [−1, +1]: where price closed within the
  bar's range is a proxy for net buy/sell pressure. (If real L1 quote sizes are
  available, `order_flow_imbalance()` consumes them directly.)
- **Bid-ask spread** — the **Corwin-Schultz (2012)** high-low spread estimator.
- **Volume** — relative volume and a trailing volume z-score (event confirmation).

## Strategy (`microstructure/strategy.py`)

A bar that closes at an extreme of its range on **elevated volume** with a
**tight estimated spread** is a tradable event. Whether to follow or fade it
depends on horizon (see the scan), so direction is a parameter:

- `direction="momentum"` — follow the imbalance (used in the headline 15m run).
- `direction="reversion"` — fade it (the edge at the 1-bar / 5-minute scale,
  consistent with the bid-ask bounce inducing negative serial correlation).

## Backtester (`microstructure/backtest.py`)

- **No look-ahead** — a signal from bar *t* is acted on at *t+1* (positions are
  shifted forward before they earn returns).
- **Transaction costs** — every change in position pays `cost_bps` of turnover.
- **Round-trip trades** — performance is decomposed into discrete trades, so the
  win rate is a real per-trade statistic, alongside total return, max drawdown,
  Sharpe, exposure, and trade count.

---

## Full configuration scan (no cherry-picking)

`examples/config_scan.py` reports GROSS and NET returns for every
horizon × direction × cost combination:

| interval | direction | cost (bps) | gross | net | win % | max DD |
|---|---|---:|---:|---:|---:|---:|
| 5m | momentum | 2 | −0.8% | −14.4% | 39.5% | −16.9% |
| 5m | reversion | 2 | +0.5% | −13.2% | 44.5% | −14.9% |
| **15m** | **momentum** | **2** | **+5.8%** | **+1.4%** | **47.0%** | **−8.8%** |
| 15m | reversion | 2 | −5.8% | −9.7% | 48.6% | −12.8% |
| 1h | momentum | 2 | −13.8% | −28.5% | 45.5% | −37.3% |
| 1h | reversion | 2 | +13.2% | −6.2% | 51.0% | −22.3% |

**What this shows, honestly:**
1. **Costs are decisive.** Several configs have a positive *gross* edge that
   turns negative after a realistic 2 bps — overtrading is the enemy.
2. **The edge is horizon-dependent.** Reversion dominates at the 1-bar / 5-minute
   scale (bid-ask bounce); momentum dominates at 15 minutes; at 1 hour the
   reversion signal has the largest gross edge but churns too much to keep it.
3. Only the **15-minute momentum** config survives costs net-positive in this
   window — which is why it is the headline.

---

## Project structure

```
market-microstructure-trading/
├── microstructure/
│   ├── signals.py     # CLV/OBI proxy, Corwin-Schultz spread, volume z-score, true OFI
│   ├── strategy.py    # combine signals -> -1/0/+1 (momentum or reversion)
│   ├── backtest.py    # no-look-ahead, cost-aware backtester + trade extraction
│   └── data.py        # intraday fetch (yfinance) + synthetic offline fallback
├── examples/
│   ├── run_backtest.py  # headline run: metrics table + equity & signal charts
│   └── config_scan.py   # full horizon x direction x cost grid
├── tests/
│   └── test_microstructure.py
├── outputs/           # equity curves, signal detail, metrics + scan CSVs
└── requirements.txt
```

## Quickstart

```bash
git clone <this-repo-url>
cd market-microstructure-trading
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                  # 9 tests, no network needed
python -m examples.run_backtest      # headline backtest + charts
python -m examples.config_scan       # full configuration grid
```

Both runners fall back to reproducible **synthetic** data if no live feed is
available, so the repo always runs.

---

## Caveats (read these)

- **In-sample.** Results are a single ~60-day window. A real evaluation needs
  walk-forward / out-of-sample testing — the framework supports it, this run
  doesn't claim it.
- **Config selection is data-snooping.** The 15m-momentum headline was chosen
  *after* seeing the scan; that's why the entire grid is published, not just the
  winner.
- **Proxy data.** Signals are OHLCV-derived estimators, not true order-book data,
  and Yahoo intraday history is limited and occasionally gappy.
- **No slippage/borrow/financing** beyond the flat per-turn cost; short legs
  assume frictionless borrow.

## Testing

```bash
python -m pytest -q
```
Covers no-look-ahead position alignment, cost monotonicity, a known max-drawdown
case, trade extraction, signal bounds, and the Corwin-Schultz / OFI estimators.

## License
MIT — see `LICENSE`.
