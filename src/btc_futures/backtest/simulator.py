"""Cost-aware historical backtest for hourly LONG/SHORT/NO_TRADE signals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from btc_futures.config import FEE_RATE_MAIN, SLIPPAGE_MAIN


def _position_from_signal(signal: str) -> int:
    if signal == "LONG":
        return 1
    if signal == "SHORT":
        return -1
    return 0


def simulate_from_signals(
    signals: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    fee_rate: float = FEE_RATE_MAIN,
    slippage: float = SLIPPAGE_MAIN,
    notional: float = 1.0,
) -> dict[str, Any]:
    """
    Signal after candle t close enters near start of t+1 and exits near end of t+1.

    Gross return for LONG: (close_{t+1}/open_{t+1} - 1)
    Fees charged when position changes (including flat <-> active).
    Slippage applied on each position change as extra cost.
    """
    signals = np.asarray(signals)
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    n = len(signals)
    # Position held during candle i is based on signal from previous candle (i-1).
    # For row alignment: we evaluate using next-candle open/close, so length n-1 trades.
    positions = np.array([_position_from_signal(s) for s in signals], dtype=int)

    rets = []
    trade_flags = []
    equity = [1.0]
    prev_pos = 0
    n_trades = 0

    # Use signal at t to trade candle t+1 prices: align by shifting prices
    for i in range(n - 1):
        pos = positions[i]
        # next candle prices
        o = opens[i + 1]
        c = closes[i + 1]
        if o <= 0 or not np.isfinite(o) or not np.isfinite(c):
            gross = 0.0
        else:
            gross = pos * (c / o - 1.0)

        cost = 0.0
        if pos != prev_pos:
            # pay fee+slippage on closing old and opening new (simplified: one turn when changing)
            legs = 0
            if prev_pos != 0:
                legs += 1
            if pos != 0:
                legs += 1
            cost = legs * (fee_rate + slippage)
            if pos != 0:
                n_trades += 1
        net = gross - cost
        rets.append(net)
        trade_flags.append(pos != 0)
        equity.append(equity[-1] * (1.0 + net * notional))
        prev_pos = pos

    rets = np.asarray(rets, dtype=float)
    equity = np.asarray(equity, dtype=float)
    traded = np.asarray(trade_flags, dtype=bool)

    # Daily returns for Sharpe (aggregate hourly to daily)
    # Without timestamps here, approximate using blocks of 24
    if len(rets) >= 24:
        n_days = len(rets) // 24
        daily = rets[: n_days * 24].reshape(n_days, 24).sum(axis=1)
        sharpe = float(daily.mean() / daily.std(ddof=1) * np.sqrt(365)) if daily.std(ddof=1) > 0 else 0.0
    else:
        sharpe = float("nan")

    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    win_rate = float((rets[traded] > 0).mean()) if traded.any() else float("nan")

    return {
        "net_cumulative_return": float(equity[-1] - 1.0),
        "mean_return_per_period": float(rets.mean()) if len(rets) else 0.0,
        "mean_return_per_trade": float(rets[traded].mean()) if traded.any() else 0.0,
        "win_rate": win_rate,
        "n_trades": int(n_trades),
        "exposure": float(traded.mean()) if len(traded) else 0.0,
        "max_drawdown": float(dd.min()) if len(dd) else 0.0,
        "sharpe_daily_ann": sharpe,
        "equity_curve": equity.tolist(),
        "period_returns": rets.tolist(),
    }


def run_backtest(
    df: pd.DataFrame,
    probs: np.ndarray,
    long_threshold: float,
    short_threshold: float,
    fee_rate: float = FEE_RATE_MAIN,
    slippage: float = SLIPPAGE_MAIN,
) -> dict[str, Any]:
    from btc_futures.backtest.signals import probs_to_signals

    signals = probs_to_signals(probs, long_threshold=long_threshold, short_threshold=short_threshold)
    out = simulate_from_signals(
        signals,
        df["open"].to_numpy(),
        df["close"].to_numpy(),
        fee_rate=fee_rate,
        slippage=slippage,
    )
    out["signals"] = signals.tolist()
    out["long_threshold"] = long_threshold
    out["short_threshold"] = short_threshold
    out["fee_rate"] = fee_rate
    out["slippage"] = slippage
    return out


def baseline_backtests(df: pd.DataFrame, trade_freq: float, fee_rate: float, slippage: float, seed: int = 42) -> dict[str, Any]:
    n = len(df)
    always_long = np.array(["LONG"] * n, dtype=object)
    momentum = np.where(df["close"].to_numpy() > df["open"].to_numpy(), "LONG", "SHORT")
    rng = np.random.default_rng(seed)
    random_signals = np.full(n, "NO_TRADE", dtype=object)
    active = rng.random(n) < trade_freq
    dirs = rng.choice(["LONG", "SHORT"], size=n)
    random_signals[active] = dirs[active]

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    return {
        "always_long": simulate_from_signals(always_long, opens, closes, fee_rate, slippage),
        "momentum": simulate_from_signals(momentum, opens, closes, fee_rate, slippage),
        "random_freq_matched": simulate_from_signals(random_signals, opens, closes, fee_rate, slippage),
    }
