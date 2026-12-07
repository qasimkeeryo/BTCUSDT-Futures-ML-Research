"""Tests for signal mapping and backtest accounting."""

from __future__ import annotations

import numpy as np

from btc_futures.backtest.signals import probs_to_signals
from btc_futures.backtest.simulator import simulate_from_signals


def test_probs_to_signals_thresholds():
    probs = np.array([0.2, 0.5, 0.8])
    sig = probs_to_signals(probs, long_threshold=0.6, short_threshold=0.4)
    assert list(sig) == ["SHORT", "NO_TRADE", "LONG"]


def test_simulate_hold_does_not_double_fee():
    # Always long: one open fee at start, then hold
    signals = np.array(["LONG", "LONG", "LONG", "LONG"], dtype=object)
    opens = np.array([100.0, 100.0, 100.0, 100.0])
    closes = np.array([101.0, 102.0, 103.0, 104.0])
    stats = simulate_from_signals(signals, opens, closes, fee_rate=0.001, slippage=0.0)
    assert stats["n_trades"] == 1
    assert stats["exposure"] > 0
