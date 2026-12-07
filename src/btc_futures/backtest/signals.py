"""Map calibrated probabilities to LONG / SHORT / NO_TRADE."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.config import DEFAULT_LONG_THRESHOLD, DEFAULT_SHORT_THRESHOLD


def probs_to_signals(
    probs: np.ndarray | pd.Series,
    long_threshold: float = DEFAULT_LONG_THRESHOLD,
    short_threshold: float = DEFAULT_SHORT_THRESHOLD,
) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    signals = np.full(len(probs), "NO_TRADE", dtype=object)
    signals[probs >= long_threshold] = "LONG"
    signals[probs <= short_threshold] = "SHORT"
    return signals


def choose_thresholds_on_validation(
    probs: np.ndarray,
    y_true: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    candidates: list[tuple[float, float]] | None = None,
    fee_rate: float = 0.0005,
    slippage: float = 0.0001,
) -> tuple[float, float, dict]:
    """Pick long/short thresholds on validation using net mean return proxy."""
    from btc_futures.backtest.simulator import simulate_from_signals

    candidates = candidates or [
        (0.55, 0.45),
        (0.60, 0.40),
        (0.65, 0.35),
        (0.70, 0.30),
    ]
    best = candidates[0]
    best_score = -np.inf
    report = {}
    for lo, sh in candidates:
        # naming: long_threshold, short_threshold
        sig = probs_to_signals(probs, long_threshold=lo, short_threshold=sh)
        stats = simulate_from_signals(sig, opens, closes, fee_rate=fee_rate, slippage=slippage)
        score = stats["net_cumulative_return"]
        report[f"{lo}/{sh}"] = stats
        if score > best_score:
            best_score = score
            best = (lo, sh)
    return best[0], best[1], report
