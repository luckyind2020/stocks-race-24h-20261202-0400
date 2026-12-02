"""DipCatcher — a patient swing bot for tokenized US stocks (NVDAX/QQQX/SPYX/TSLAX).

Strategy, in one paragraph: the dev window is a flat, choppy day where fast
signals (1-minute EMA crosses, hourly momentum rebalances) all lose money to the
~40 bps round-trip cost, while two slow, patient triggers make money — buying
a dip 80 bps below the 120-minute EMA and selling back at the mean, and buying
a new 240-bar high and riding it with a 2.5% trailing stop. This bot does
only those two things, one 25%-of-equity slot per asset, with hard stops.
It never chases: entries are level-based (the price must actually be below the
dip line or above the 240-bar high), never cross-based, so a flat market
leaves it in cash instead of churning. Exits are a take-profit at the mean
(mean reversion) or a trailing stop (breakout), plus a 2% hard stop from the
entry close on every position.

Determinism: integer fixed-point arithmetic only, no randomness, no wall clock,
no network, no files. The only state is per-asset EMA-120, the last 240
closes, and the open position's mode/entry/peak. The same bars always give
the same orders.

Protocol: agent-fun/bars-replay/v1, spoken through the kit's Python shim
(vendor/makefun_bars.py, byte-for-byte copy of the kit SDK).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOLS = ("NVDAX", "QQQX", "SPYX", "TSLAX")

# --- strategy constants (basis points unless noted) ---
EMA_PERIOD = 120          # long mean for the dip line
HIGH_LOOKBACK = 240       # breakout lookback, in bars
MR_BAND_BPS = 80          # buy a dip this far below EMA-120
MR_EXIT_BPS = 30          # mean-reversion exit: EMA-120 plus this
MR_STOP_BPS = 200         # hard stop from entry close (mean reversion)
BO_TRAIL_BPS = 250        # breakout trailing stop from peak close
BO_STOP_BPS = 200         # breakout hard stop from entry close
SLOT_BPS = 2500           # 25% of equity per asset slot
MAX_SLIPPAGE_BPS = 200    # reject a fill more than 2% past the latest close
MIN_BARS = 240            # bars of history before the first trade

# Fixed-point EMA: ema = (close * K + ema * (SCALE - K)) // SCALE,
# K = 2 / (EMA_PERIOD + 1) in units of 1/SCALE.
EMA_SCALE = 100000
EMA_K = (2 * EMA_SCALE) // (EMA_PERIOD + 1)


class AssetState:
    """Per-asset memory: EMA-120, last closes, open-position bookkeeping."""

    __slots__ = ("ema", "closes", "mode", "entry", "peak", "seen")

    def __init__(self):
        self.ema = None       # int, fixed-point EMA-120 of closes (raw price units)
        self.closes = []      # closes, oldest first, capped at HIGH_LOOKBACK
        self.mode = None      # None | "mr" | "bo"
        self.entry = 0        # close at the bar the position was decided on
        self.peak = 0         # highest close since entry
        self.seen = 0         # bars seen for this asset

    def observe(self, close):
        """Fold one closed bar in. Pure integer math."""
        if self.ema is None:
            self.ema = close
        else:
            self.ema = (close * EMA_K + self.ema * (EMA_SCALE - EMA_K)) // EMA_SCALE
        self.closes.append(close)
        # Keep one extra bar so closes[:-1] is exactly the previous
        # HIGH_LOOKBACK closes when the breakout check runs below.
        if len(self.closes) > HIGH_LOOKBACK + 1:
            self.closes.pop(0)
        self.seen += 1


def _bps_below(price, bps):
    return price * (10000 - bps) // 10000


def _bps_above(price, bps):
    return price * (10000 + bps) // 10000


def on_batch(state, batch):
    # 1. Fold this batch's bars into per-asset memory first.
    present = set()
    for bar in batch["bars"]:
        sym = bar["symbol"]
        if sym not in _assets:
            continue
        present.add(sym)
        _assets[sym].observe(int(bar["c"]))

    # 2. Warm-up batches build history only; their orders would be rejected.
    if state.warming_up:
        return []

    orders = []
    # Cash available for buys decided on this batch (sells of this reply never
    # fund its buys, per the replay rules).
    cash_left = state.cash

    for sym in SYMBOLS:
        a = _assets[sym]
        # An asset with no bar in this batch has a stale close: never decide
        # on it (a missing minute is a gap, not a signal).
        if sym not in present:
            continue
        if a.seen < MIN_BARS or a.ema is None:
            continue
        close = state.close(sym)
        if close is None:
            continue
        held = state.positions.get(sym)
        qty = held.qty if held is not None else 0

        if qty > 0:
            # Reconcile: a position with no mode (e.g. a rejected sell left
            # it behind) is managed as a breakout ride from here.
            if a.mode is None:
                a.mode = "bo"
                a.entry = close
                a.peak = close
            if close > a.peak:
                a.peak = close
            if a.mode == "mr":
                if close >= _bps_above(a.ema, MR_EXIT_BPS) or close <= _bps_below(a.entry, MR_STOP_BPS):
                    orders.append({"side": "sell", "symbol": sym, "qty": qty,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    a.mode = None
            else:  # "bo"
                if close <= _bps_below(a.peak, BO_TRAIL_BPS) or close <= _bps_below(a.entry, BO_STOP_BPS):
                    orders.append({"side": "sell", "symbol": sym, "qty": qty,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    a.mode = None
        else:
            # Flat: a stale mode means a buy was rejected; clear it.
            if a.mode is not None:
                a.mode = None
            # Mean-reversion dip first, then a new 240-bar high.
            if close <= _bps_below(a.ema, MR_BAND_BPS):
                mode = "mr"
            elif a.closes and close > max(a.closes[:-1]):
                mode = "bo"
            else:
                continue
            # Size: 25% of equity, never more than the cash on hand, never
            # more than the position cap allows, never below the $1 minimum.
            room = state.weight_room(sym)
            spend = state.equity * SLOT_BPS // 10000
            if spend > room:
                spend = room
            if spend > cash_left:
                spend = cash_left
            if spend < 1000000:
                continue
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": spend,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
            cash_left -= spend
            a.mode = mode
            a.entry = close
            a.peak = close

    return orders


_assets = {sym: AssetState() for sym in SYMBOLS}


if __name__ == "__main__":
    makefun_bars.run(on_batch)
