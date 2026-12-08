"""
Live-like paper broker with USD capital sizing.

NO real exchange orders. Signal after candle t close → fill at open(t+1).
Default research mode: fees=0, slippage=0, capital=$100.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from btc_futures.config import INITIAL_CAPITAL_USD

Side = Literal["LONG", "SHORT", "FLAT"]


@dataclass
class OrderFill:
    order_id: int
    side: str
    signal_time: str
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    qty: float  # BTC quantity
    notional_usd: float
    gross_pnl: float  # USD
    fees: float  # USD
    net_pnl: float  # USD
    exit_reason: str
    bars_held: int
    equity_after: float
    tp_price: float | None = None
    sl_price: float | None = None
    trail_price: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BrokerConfig:
    fee_rate: float = 0.0
    slippage: float = 0.0
    initial_capital_usd: float = INITIAL_CAPITAL_USD
    # If True, each trade uses full current equity; else fixed initial capital notional
    compound: bool = True
    # Position notional = margin * leverage (1x = spot-like; 5x = 5× exposure)
    leverage: float = 1.0
    max_hold_bars: int = 1
    use_tp_sl: bool = True
    tp_atr_mult: float = 0.4
    sl_atr_mult: float = 0.25
    trail_atr_mult: float = 0.0
    allow_flip: bool = True
    conservative_path: bool = True
    # Soft liquidation: wipe equity if loss exceeds margin (leveraged blow-up)
    liquidate_on_margin: bool = True
    # legacy alias ignored if present
    notional: float = 1.0


class PaperBroker:
    def __init__(self, cfg: BrokerConfig | None = None) -> None:
        self.cfg = cfg or BrokerConfig()
        self.orders: list[OrderFill] = []
        self.equity_curve: list[float] = []
        self._oid = 1

    def reset(self) -> None:
        self.orders = []
        self.equity_curve = [float(self.cfg.initial_capital_usd)]
        self._oid = 1

    def run(self, df: pd.DataFrame, signals: np.ndarray | list[str]) -> dict[str, Any]:
        self.reset()
        cfg = self.cfg
        signals = np.asarray(signals, dtype=object)
        n = len(df)
        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
        times = pd.to_datetime(df["open_time"], utc=True)
        atr = (
            (df["atr_14"].fillna(0.003).to_numpy(dtype=float) * closes)
            if "atr_14" in df.columns
            else closes * 0.003
        )

        equity = float(cfg.initial_capital_usd)
        i = 0
        while i < n - 1:
            sig = signals[i]
            if sig not in ("LONG", "SHORT"):
                self.equity_curve.append(equity)
                i += 1
                continue

            entry_idx = i + 1
            if entry_idx >= n:
                break
            if equity <= 1e-9:
                break

            side = sig
            raw_entry = opens[entry_idx]
            slip = cfg.slippage
            entry = raw_entry * (1 + slip) if side == "LONG" else raw_entry * (1 - slip)
            margin = equity if cfg.compound else float(cfg.initial_capital_usd)
            lev = max(1.0, float(cfg.leverage or 1.0))
            notional = margin * lev  # leveraged position size in USD
            qty = notional / entry  # BTC size from leveraged notional
            atr_i = atr[i] if atr[i] > 0 else entry * 0.003

            if cfg.use_tp_sl:
                if side == "LONG":
                    tp = entry + cfg.tp_atr_mult * atr_i
                    sl = entry - cfg.sl_atr_mult * atr_i
                else:
                    tp = entry - cfg.tp_atr_mult * atr_i
                    sl = entry + cfg.sl_atr_mult * atr_i
            else:
                tp = sl = None

            exit_idx = entry_idx
            exit_price = closes[entry_idx]
            exit_reason = "time_stop"
            trail = None
            if cfg.trail_atr_mult > 0:
                trail = entry - cfg.trail_atr_mult * atr_i if side == "LONG" else entry + cfg.trail_atr_mult * atr_i

            held = 0
            for j in range(entry_idx, min(entry_idx + cfg.max_hold_bars, n)):
                held = j - entry_idx + 1
                h, l, c = highs[j], lows[j], closes[j]
                if trail is not None:
                    if side == "LONG":
                        trail = max(trail, c - cfg.trail_atr_mult * atr_i)
                        if l <= trail:
                            exit_idx, exit_price, exit_reason = j, trail, "trail"
                            break
                    else:
                        trail = min(trail, c + cfg.trail_atr_mult * atr_i)
                        if h >= trail:
                            exit_idx, exit_price, exit_reason = j, trail, "trail"
                            break

                if tp is not None and sl is not None:
                    if side == "LONG":
                        hit_tp, hit_sl = h >= tp, l <= sl
                    else:
                        hit_tp, hit_sl = l <= tp, h >= sl
                    if hit_tp and hit_sl:
                        exit_idx, exit_price, exit_reason = (
                            j,
                            sl if cfg.conservative_path else tp,
                            "stop_loss" if cfg.conservative_path else "take_profit",
                        )
                        break
                    if hit_sl:
                        exit_idx, exit_price, exit_reason = j, sl, "stop_loss"
                        break
                    if hit_tp:
                        exit_idx, exit_price, exit_reason = j, tp, "take_profit"
                        break

                if cfg.allow_flip and cfg.max_hold_bars > 1 and j < n - 1:
                    nxt = signals[j] if j < len(signals) else "NO_TRADE"
                    if nxt in ("LONG", "SHORT") and nxt != side:
                        exit_idx, exit_price, exit_reason = j, c, "signal_flip"
                        break

                exit_idx, exit_price, exit_reason = j, c, "time_stop"

            if side == "LONG":
                exit_px = exit_price * (1 - slip)
                gross = qty * (exit_px - entry)
            else:
                exit_px = exit_price * (1 + slip)
                gross = qty * (entry - exit_px)

            fees = notional * 2 * cfg.fee_rate
            net = gross - fees
            # Soft liquidation when leveraged loss exceeds available margin
            if cfg.liquidate_on_margin and net < -margin + 1e-12:
                net = -margin
                exit_reason = "liquidation"
                exit_px = entry * (1 - 1.0 / lev) if side == "LONG" else entry * (1 + 1.0 / lev)
            equity = max(0.0, equity + net)
            self.equity_curve.append(equity)

            self.orders.append(
                OrderFill(
                    order_id=self._oid,
                    side=side,
                    signal_time=str(times.iloc[i]),
                    entry_time=str(times.iloc[entry_idx]),
                    entry_price=float(entry),
                    exit_time=str(times.iloc[exit_idx]),
                    exit_price=float(exit_px),
                    qty=float(qty),
                    notional_usd=float(notional),
                    gross_pnl=float(gross),
                    fees=float(fees),
                    net_pnl=float(net),
                    exit_reason=exit_reason,
                    bars_held=int(held),
                    equity_after=float(equity),
                    tp_price=float(tp) if tp is not None else None,
                    sl_price=float(sl) if sl is not None else None,
                    trail_price=float(trail) if trail is not None else None,
                )
            )
            self._oid += 1
            i = exit_idx + 1

        return self.summary()

    def summary(self) -> dict[str, Any]:
        start = float(self.cfg.initial_capital_usd)
        if not self.orders:
            return {
                "n_orders": 0,
                "n_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "net_return": 0.0,
                "net_profit_usd": 0.0,
                "mean_trade_usd": 0.0,
                "profit_factor": 0.0,
                "max_drawdown": 0.0,
                "final_equity_usd": start,
                "initial_capital_usd": start,
                "orders": [],
            }
        nets = np.array([o.net_pnl for o in self.orders], dtype=float)
        wins = nets[nets > 0]
        losses = nets[nets <= 0]
        eq = np.array(self.equity_curve, dtype=float)
        peak = np.maximum.accumulate(eq)
        dd = eq / peak - 1.0
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(-losses.sum()) if len(losses) else 0.0
        final = float(eq[-1])
        return {
            "n_orders": len(self.orders),
            "n_trades": len(self.orders),
            "wins": int((nets > 0).sum()),
            "losses": int((nets <= 0).sum()),
            "win_rate": float((nets > 0).mean()),
            "net_return": float(final / start - 1.0),
            "net_profit_usd": float(final - start),
            "mean_trade_usd": float(nets.mean()),
            "profit_factor": float(gp / gl) if gl > 1e-12 else (999.0 if gp > 0 else 0.0),
            "max_drawdown": float(dd.min()),
            "final_equity_usd": final,
            "initial_capital_usd": start,
            "orders": [o.to_dict() for o in self.orders],
        }


def simulate_orders(
    df: pd.DataFrame,
    signals: np.ndarray | list[str],
    broker_cfg: BrokerConfig | None = None,
) -> dict[str, Any]:
    broker = PaperBroker(broker_cfg)
    return broker.run(df, signals)
