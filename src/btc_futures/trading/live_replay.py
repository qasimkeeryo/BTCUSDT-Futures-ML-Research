"""
Bar-by-bar live candle replay for the dashboard.

User picks equity, leverage, timeframe, and a [start, end] window.
Candles advance over time; the frozen multi-TF (or fallback) strategy
emits paper trades until the period ends.

NO real exchange orders.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from btc_futures.config import FEATURE_COLUMNS, MODELS_DIR, TIMEFRAMES
from btc_futures.data.store import CandleStore
from btc_futures.features.engineering import build_features
from btc_futures.features.ict import build_ict_features
from btc_futures.trading.paper_broker import BrokerConfig, OrderFill
from btc_futures.trading.profit_optimizer import ProfitConfig, build_signals_for_config
from btc_futures.trading.strategies import signals_momentum


@dataclass
class OpenPosition:
    side: str
    signal_idx: int
    entry_idx: int
    entry_price: float
    qty: float
    notional_usd: float
    margin_usd: float
    tp: float | None
    sl: float | None
    trail: float | None
    order_id: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ReplayFrame:
    """Snapshot after processing one candle."""

    bar_idx: int
    open_time: str
    open: float
    high: float
    low: float
    close: float
    signal: str
    equity: float
    unrealized_pnl: float
    open_position: dict | None
    new_trades: list[dict] = field(default_factory=list)
    opened_trades: list[dict] = field(default_factory=list)
    done: bool = False
    progress: float = 0.0  # 0..1 within selected period


@dataclass
class ReplaySession:
    """Stateful walker over a prepared candle window."""

    df: pd.DataFrame
    signals: np.ndarray
    cfg: BrokerConfig
    interval: str
    strategy_name: str
    period_start_idx: int
    period_end_idx: int

    equity: float = 0.0
    bar_idx: int = 0
    order_id: int = 1
    position: OpenPosition | None = None
    closed: list[OrderFill] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    price_curve: list[dict] = field(default_factory=list)
    _pending_signal: str | None = None
    _pending_signal_idx: int | None = None

    def __post_init__(self) -> None:
        self.equity = float(self.cfg.initial_capital_usd)
        self.bar_idx = int(self.period_start_idx)
        self.equity_curve = [self.equity]
        self.closed = []
        self.position = None
        self.order_id = 1
        self._pending_signal = None
        self._pending_signal_idx = None

    @property
    def n_bars(self) -> int:
        return int(self.period_end_idx - self.period_start_idx + 1)

    def _atr(self, i: int) -> float:
        close = float(self.df["close"].iloc[i])
        if "atr_14" in self.df.columns and pd.notna(self.df["atr_14"].iloc[i]):
            return float(self.df["atr_14"].iloc[i]) * close
        return close * 0.003

    def _mark_unrealized(self, i: int) -> float:
        if self.position is None:
            return 0.0
        px = float(self.df["close"].iloc[i])
        pos = self.position
        if pos.side == "LONG":
            return pos.qty * (px - pos.entry_price)
        return pos.qty * (pos.entry_price - px)

    def _open_from_pending(self, entry_idx: int) -> None:
        assert self._pending_signal in ("LONG", "SHORT")
        assert self._pending_signal_idx is not None
        if self.equity <= 1e-9:
            self._pending_signal = None
            self._pending_signal_idx = None
            return

        side = self._pending_signal
        slip = self.cfg.slippage
        raw = float(self.df["open"].iloc[entry_idx])
        entry = raw * (1 + slip) if side == "LONG" else raw * (1 - slip)
        margin = self.equity if self.cfg.compound else float(self.cfg.initial_capital_usd)
        lev = max(1.0, float(self.cfg.leverage or 1.0))
        notional = margin * lev
        qty = notional / entry
        atr_i = self._atr(self._pending_signal_idx)

        tp = sl = trail = None
        if self.cfg.use_tp_sl:
            if side == "LONG":
                tp = entry + self.cfg.tp_atr_mult * atr_i
                sl = entry - self.cfg.sl_atr_mult * atr_i
            else:
                tp = entry - self.cfg.tp_atr_mult * atr_i
                sl = entry + self.cfg.sl_atr_mult * atr_i
        if self.cfg.trail_atr_mult > 0:
            trail = (
                entry - self.cfg.trail_atr_mult * atr_i
                if side == "LONG"
                else entry + self.cfg.trail_atr_mult * atr_i
            )

        self.position = OpenPosition(
            side=side,
            signal_idx=self._pending_signal_idx,
            entry_idx=entry_idx,
            entry_price=float(entry),
            qty=float(qty),
            notional_usd=float(notional),
            margin_usd=float(margin),
            tp=tp,
            sl=sl,
            trail=trail,
            order_id=self.order_id,
        )
        self.order_id += 1
        self._pending_signal = None
        self._pending_signal_idx = None

    def _close_position(self, exit_idx: int, exit_price: float, reason: str) -> OrderFill:
        assert self.position is not None
        pos = self.position
        slip = self.cfg.slippage
        lev = max(1.0, float(self.cfg.leverage or 1.0))
        if pos.side == "LONG":
            exit_px = exit_price * (1 - slip)
            gross = pos.qty * (exit_px - pos.entry_price)
        else:
            exit_px = exit_price * (1 + slip)
            gross = pos.qty * (pos.entry_price - exit_px)
        fees = pos.notional_usd * 2 * self.cfg.fee_rate
        net = gross - fees
        if self.cfg.liquidate_on_margin and net < -pos.margin_usd + 1e-12:
            net = -pos.margin_usd
            reason = "liquidation"
            exit_px = (
                pos.entry_price * (1 - 1.0 / lev)
                if pos.side == "LONG"
                else pos.entry_price * (1 + 1.0 / lev)
            )
        self.equity = max(0.0, self.equity + net)
        fill = OrderFill(
            order_id=pos.order_id,
            side=pos.side,
            signal_time=str(self.df["open_time"].iloc[pos.signal_idx]),
            entry_time=str(self.df["open_time"].iloc[pos.entry_idx]),
            entry_price=float(pos.entry_price),
            exit_time=str(self.df["open_time"].iloc[exit_idx]),
            exit_price=float(exit_px),
            qty=float(pos.qty),
            notional_usd=float(pos.notional_usd),
            gross_pnl=float(gross),
            fees=float(fees),
            net_pnl=float(net),
            exit_reason=reason,
            bars_held=int(exit_idx - pos.entry_idx + 1),
            equity_after=float(self.equity),
            tp_price=float(pos.tp) if pos.tp is not None else None,
            sl_price=float(pos.sl) if pos.sl is not None else None,
            trail_price=float(pos.trail) if pos.trail is not None else None,
        )
        self.closed.append(fill)
        self.position = None
        return fill

    def _manage_open(self, i: int) -> OrderFill | None:
        if self.position is None:
            return None
        pos = self.position
        h = float(self.df["high"].iloc[i])
        l = float(self.df["low"].iloc[i])
        c = float(self.df["close"].iloc[i])
        atr_i = self._atr(pos.signal_idx)
        held = i - pos.entry_idx + 1

        if pos.trail is not None and self.cfg.trail_atr_mult > 0:
            if pos.side == "LONG":
                pos.trail = max(pos.trail, c - self.cfg.trail_atr_mult * atr_i)
                if l <= pos.trail:
                    return self._close_position(i, pos.trail, "trail")
            else:
                pos.trail = min(pos.trail, c + self.cfg.trail_atr_mult * atr_i)
                if h >= pos.trail:
                    return self._close_position(i, pos.trail, "trail")

        if pos.tp is not None and pos.sl is not None:
            if pos.side == "LONG":
                hit_tp, hit_sl = h >= pos.tp, l <= pos.sl
            else:
                hit_tp, hit_sl = l <= pos.tp, h >= pos.sl
            if hit_tp and hit_sl:
                px = pos.sl if self.cfg.conservative_path else pos.tp
                reason = "stop_loss" if self.cfg.conservative_path else "take_profit"
                return self._close_position(i, px, reason)
            if hit_sl:
                return self._close_position(i, pos.sl, "stop_loss")
            if hit_tp:
                return self._close_position(i, pos.tp, "take_profit")

        sig = self.signals[i] if i < len(self.signals) else "NO_TRADE"
        if (
            self.cfg.allow_flip
            and self.cfg.max_hold_bars > 1
            and sig in ("LONG", "SHORT")
            and sig != pos.side
        ):
            return self._close_position(i, c, "signal_flip")

        if held >= self.cfg.max_hold_bars:
            return self._close_position(i, c, "time_stop")
        return None

    def step(self) -> ReplayFrame:
        """Advance exactly one candle inside the selected period."""
        i = self.bar_idx
        end = self.period_end_idx
        if i > end:
            return ReplayFrame(
                bar_idx=i,
                open_time=str(self.df["open_time"].iloc[min(i, len(self.df) - 1)]),
                open=float(self.df["open"].iloc[min(i, len(self.df) - 1)]),
                high=float(self.df["high"].iloc[min(i, len(self.df) - 1)]),
                low=float(self.df["low"].iloc[min(i, len(self.df) - 1)]),
                close=float(self.df["close"].iloc[min(i, len(self.df) - 1)]),
                signal="NO_TRADE",
                equity=self.equity,
                unrealized_pnl=0.0,
                open_position=None,
                done=True,
                progress=1.0,
            )

        new_trades: list[dict] = []
        opened_trades: list[dict] = []

        # Fill pending signal at this bar's open
        if self._pending_signal is not None and self.position is None:
            self._open_from_pending(i)
            if self.position is not None:
                opened_trades.append(
                    {
                        **self.position.to_dict(),
                        "entry_time": str(self.df["open_time"].iloc[self.position.entry_idx]),
                        "signal_time": str(self.df["open_time"].iloc[self.position.signal_idx]),
                    }
                )

        # Manage open position on this bar's path
        closed = self._manage_open(i)
        if closed is not None:
            new_trades.append(closed.to_dict())

        # Queue new signal at this close (fills next open) if flat
        sig = str(self.signals[i]) if i < len(self.signals) else "NO_TRADE"
        if self.position is None and self._pending_signal is None and sig in ("LONG", "SHORT"):
            if i < end:  # need a next bar to fill
                self._pending_signal = sig
                self._pending_signal_idx = i

        self.equity_curve.append(self.equity + self._mark_unrealized(i))
        row = {
            "open_time": self.df["open_time"].iloc[i],
            "open": float(self.df["open"].iloc[i]),
            "high": float(self.df["high"].iloc[i]),
            "low": float(self.df["low"].iloc[i]),
            "close": float(self.df["close"].iloc[i]),
            "equity": float(self.equity_curve[-1]),
        }
        self.price_curve.append(row)

        progress = (i - self.period_start_idx + 1) / max(1, self.n_bars)
        done = i >= end
        frame = ReplayFrame(
            bar_idx=i,
            open_time=str(self.df["open_time"].iloc[i]),
            open=float(self.df["open"].iloc[i]),
            high=float(self.df["high"].iloc[i]),
            low=float(self.df["low"].iloc[i]),
            close=float(self.df["close"].iloc[i]),
            signal=sig,
            equity=float(self.equity),
            unrealized_pnl=float(self._mark_unrealized(i)),
            open_position=(
                {
                    **self.position.to_dict(),
                    "entry_time": str(self.df["open_time"].iloc[self.position.entry_idx]),
                    "signal_time": str(self.df["open_time"].iloc[self.position.signal_idx]),
                }
                if self.position
                else None
            ),
            new_trades=new_trades,
            opened_trades=opened_trades,
            done=done,
            progress=float(min(1.0, progress)),
        )
        self.bar_idx = i + 1
        return frame

    def step_n(self, n: int) -> list[ReplayFrame]:
        out = []
        for _ in range(max(1, n)):
            fr = self.step()
            out.append(fr)
            if fr.done:
                break
        return out

    def summary(self) -> dict[str, Any]:
        start = float(self.cfg.initial_capital_usd)
        nets = np.array([o.net_pnl for o in self.closed], dtype=float) if self.closed else np.array([])
        wins = nets[nets > 0] if len(nets) else np.array([])
        losses = nets[nets <= 0] if len(nets) else np.array([])
        eq = np.array(self.equity_curve, dtype=float)
        peak = np.maximum.accumulate(eq) if len(eq) else np.array([start])
        dd = eq / peak - 1.0 if len(eq) else np.array([0.0])
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(-losses.sum()) if len(losses) else 0.0
        final = float(self.equity)
        return {
            "interval": self.interval,
            "strategy": self.strategy_name,
            "initial_capital_usd": start,
            "leverage": float(self.cfg.leverage),
            "n_trades": len(self.closed),
            "wins": int((nets > 0).sum()) if len(nets) else 0,
            "losses": int((nets <= 0).sum()) if len(nets) else 0,
            "win_rate": float((nets > 0).mean()) if len(nets) else 0.0,
            "net_profit_usd": float(final - start),
            "final_equity_usd": final,
            "max_drawdown": float(dd.min()) if len(dd) else 0.0,
            "profit_factor": float(gp / gl) if gl > 1e-12 else (999.0 if gp > 0 else 0.0),
            "progress": float(min(1.0, (self.bar_idx - self.period_start_idx) / max(1, self.n_bars))),
            "done": self.bar_idx > self.period_end_idx,
        }


def _prep_x(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns]
    x = df[use].astype(float).replace([np.inf, -np.inf], np.nan)
    for c in cols:
        if c not in x.columns:
            x[c] = 0.0
    x = x[cols]
    return x.fillna(x.median(numeric_only=True)).fillna(0.0)


def _load_strategy(interval: str, models_dir: Path) -> tuple[ProfitConfig, Any | None, list[str]]:
    """Load multitf freeze if present; else 1h profit_best; else momentum fallback."""
    mt = models_dir / "multitf" / interval
    if (mt / "meta.json").exists():
        meta = json.loads((mt / "meta.json").read_text(encoding="utf-8"))
        cfg = ProfitConfig(**meta["profit_config"])
        model = None
        cols: list[str] = []
        if (mt / "model.joblib").exists() and cfg.family in ("ml", "ml_ict"):
            bundle = joblib.load(mt / "model.joblib")
            model = bundle.get("model")
            cols = list(bundle.get("feature_columns") or [])
        return cfg, model, cols

    if interval == "1h" and (models_dir / "profit_best_meta.json").exists():
        meta = json.loads((models_dir / "profit_best_meta.json").read_text(encoding="utf-8"))
        cfg = ProfitConfig(**meta["profit_config"])
        model = None
        cols = []
        if (models_dir / "profit_best_model.joblib").exists() and cfg.family in ("ml", "ml_ict"):
            bundle = joblib.load(models_dir / "profit_best_model.joblib")
            model = bundle.get("model") if isinstance(bundle, dict) else bundle
            cols = list(bundle.get("feature_columns") or FEATURE_COLUMNS) if isinstance(bundle, dict) else list(FEATURE_COLUMNS)
        return cfg, model, cols

    # Safe default
    cfg = ProfitConfig(
        name="fallback_momentum",
        family="momentum",
        params={"lookback": 3, "thresh": 0.001, "avoid_macro": False, "hour_filter": "all", "side_mode": "both"},
        broker={
            "fee_rate": 0.0,
            "slippage": 0.0,
            "max_hold_bars": 3,
            "use_tp_sl": True,
            "tp_atr_mult": 0.5,
            "sl_atr_mult": 0.3,
            "trail_atr_mult": 0.15,
            "allow_flip": True,
            "conservative_path": True,
        },
    )
    return cfg, None, []


def prepare_replay(
    store: CandleStore,
    *,
    interval: str,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
    equity_usd: float = 100.0,
    leverage: float | None = None,
    fee_rate: float = 0.0,
    warmup_bars: int = 300,
    models_dir: Path | None = None,
) -> ReplaySession:
    if interval not in TIMEFRAMES:
        raise ValueError(f"interval must be one of {TIMEFRAMES}")

    models_dir = Path(models_dir or MODELS_DIR)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
    if end_ts <= start_ts:
        raise ValueError("end must be after start")

    candles = store.load_candles(interval=interval)
    if candles.empty:
        raise ValueError(f"No candles for {interval}. Run scripts/download_multitf.py first.")

    # Warmup before start so indicators / ML context exist
    freq_map = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h"}
    warm_delta = pd.Timedelta(freq_map.get(interval, "1h")) * warmup_bars
    load_from = start_ts - warm_delta
    window = candles[(candles["open_time"] >= load_from) & (candles["open_time"] <= end_ts)].copy()
    if len(window) < warmup_bars // 2:
        window = candles[candles["open_time"] <= end_ts].tail(warmup_bars + 500).copy()

    feat = build_features(window)
    feat = build_ict_features(feat)
    feat = feat.reset_index(drop=True)

    from btc_futures.config import LIVE_LEVERAGE, LIVE_LIQUIDATE_ON_MARGIN

    cfg, model, cols = _load_strategy(interval, models_dir)
    broker = dict(cfg.broker)
    broker["initial_capital_usd"] = float(equity_usd)
    lev = LIVE_LEVERAGE if leverage is None else float(leverage)
    broker["leverage"] = float(max(1.0, lev))
    broker["fee_rate"] = float(fee_rate)
    broker["slippage"] = float(broker.get("slippage", 0.0))
    # No soft liquidation cap; SL/trail handle exits
    broker["liquidate_on_margin"] = bool(LIVE_LIQUIDATE_ON_MARGIN)
    broker["compound"] = True
    broker_cfg = BrokerConfig(**{k: v for k, v in broker.items() if k in BrokerConfig.__dataclass_fields__})

    probs = np.full(len(feat), 0.5, dtype=float)
    if cfg.family in ("ml", "ml_ict") and model is not None:
        use_cols = cols or [c for c in FEATURE_COLUMNS if c in feat.columns]
        x = _prep_x(feat, use_cols)
        try:
            probs = model.predict_proba(x)[:, 1]
        except Exception:
            probs = np.full(len(feat), 0.5, dtype=float)

    # Macro column may be missing on short TF frames — disable avoid if absent
    if "hours_to_next_macro" not in feat.columns and "macro_event_proximity" not in feat.columns:
        cfg.params = dict(cfg.params)
        cfg.params["avoid_macro"] = False

    try:
        signals = build_signals_for_config(feat, probs, cfg)
    except Exception:
        signals = signals_momentum(feat, lookback=3, thresh=0.001)

    times = pd.to_datetime(feat["open_time"], utc=True)
    period_mask = (times >= start_ts) & (times <= end_ts)
    if not period_mask.any():
        raise ValueError(
            f"No {interval} candles between {start_ts} and {end_ts}. "
            f"Available: {times.min()} -> {times.max()}"
        )
    idxs = np.where(period_mask.to_numpy())[0]
    period_start_idx = int(idxs[0])
    period_end_idx = int(idxs[-1])

    return ReplaySession(
        df=feat,
        signals=np.asarray(signals, dtype=object),
        cfg=broker_cfg,
        interval=interval,
        strategy_name=cfg.name,
        period_start_idx=period_start_idx,
        period_end_idx=period_end_idx,
    )


def available_range(store: CandleStore, interval: str) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    candles = store.load_candles(interval=interval)
    if candles.empty:
        return None, None
    return pd.Timestamp(candles["open_time"].min()), pd.Timestamp(candles["open_time"].max())
