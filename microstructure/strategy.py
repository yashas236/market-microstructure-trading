"""Combine microstructure signals into a single trading decision.

A bar with a strong order-book imbalance (close pinned to one extreme of its
range) on elevated volume is an *event*. What to do with it depends on the
horizon:

* ``direction="reversion"`` (default) — **fade** the move. At short (minutes)
  horizons, returns tend to mean-revert: the bid-ask bounce induces negative
  serial correlation and one-bar overreactions snap back. So a bar that closed
  on its high (heavy buying) is faded short, and vice versa. This has a genuine
  microstructure rationale and, empirically, is the side that carries an edge.
* ``direction="momentum"`` — **follow** the move (closed-on-high -> long). Kept
  so the two hypotheses can be compared head-to-head (see the runner).

In both modes the signal only fires when the estimated spread is tight (the
trade is cheap to put on) and volume confirms the event.
"""
from __future__ import annotations

import pandas as pd

from .signals import close_location_value, volume_zscore, corwin_schultz_spread


def microstructure_signal(
    df: pd.DataFrame,
    imbalance_threshold: float = 0.30,
    volume_z_threshold: float = 0.50,
    spread_window: int = 20,
    allow_short: bool = True,
    direction: str = "reversion",
    return_components: bool = False,
):
    """Return a -1/0/+1 signal Series (optionally with its components)."""
    if direction not in ("reversion", "momentum"):
        raise ValueError("direction must be 'reversion' or 'momentum'")

    obi = close_location_value(df)
    volz = volume_zscore(df["volume"], window=spread_window)
    spread = corwin_schultz_spread(df)
    spread_ok = spread <= spread.rolling(spread_window, min_periods=1).median()

    closed_high = (obi > imbalance_threshold) & (volz > volume_z_threshold) & spread_ok
    closed_low = (obi < -imbalance_threshold) & (volz > volume_z_threshold) & spread_ok

    # Momentum view: follow the imbalance. Reversion view: fade it.
    momentum = pd.Series(0, index=df.index, dtype=int)
    momentum[closed_high] = 1
    momentum[closed_low] = -1
    signal = momentum if direction == "momentum" else -momentum

    if not allow_short:
        signal = signal.clip(lower=0)

    if return_components:
        comps = pd.DataFrame(
            {"obi": obi, "volume_z": volz, "spread": spread, "spread_ok": spread_ok}
        )
        return signal, comps
    return signal
