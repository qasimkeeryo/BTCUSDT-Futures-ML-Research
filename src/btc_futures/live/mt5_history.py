"""
Pull OHLC history and trading-cost samples from a live MetaTrader 5 terminal.

Used to align paper research with Exness BTCUSDm (or other broker symbols).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from btc_futures.config import LOGS_DIR, ensure_directories
from btc_futures.data.store import CandleStore
from btc_futures.live.mt5_broker import MT5Broker, MT5Config

logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover
    mt5 = None  # type: ignore

INTERVAL_TO_MT5 = {
    "1m": getattr(mt5, "TIMEFRAME_M1", 1) if mt5 else 1,
    "5m": getattr(mt5, "TIMEFRAME_M5", 5) if mt5 else 5,
    "15m": getattr(mt5, "TIMEFRAME_M15", 15) if mt5 else 15,
    "30m": getattr(mt5, "TIMEFRAME_M30", 30) if mt5 else 30,
    "1h": getattr(mt5, "TIMEFRAME_H1", 16385) if mt5 else 16385,
    "4h": getattr(mt5, "TIMEFRAME_H4", 16388) if mt5 else 16388,
}

COSTS_PATH = LOGS_DIR / "exness_btc_costs.json"


def rates_to_candles(
    rates: Any,
    *,
    symbol: str,
    interval: str,
) -> pd.DataFrame:
    """Convert MT5 copy_rates_* ndarray to CandleStore-ready frame."""
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    # MT5 time is seconds since epoch (broker/server); treat as UTC for storage.
    open_time = pd.to_datetime(df["time"], unit="s", utc=True)
    sec = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}.get(interval, 3600)
    close_time = open_time + pd.Timedelta(seconds=sec) - pd.Timedelta(milliseconds=1)
    out = pd.DataFrame(
        {
            "symbol": symbol,
            "interval": interval,
            "open_time": open_time,
            "close_time": close_time,
            "open": df["open"].astype(float),
            "high": df["high"].astype(float),
            "low": df["low"].astype(float),
            "close": df["close"].astype(float),
            "volume": df["tick_volume"].astype(float) if "tick_volume" in df.columns else 0.0,
            "quote_volume": None,
            "n_trades": df["real_volume"].astype(float) if "real_volume" in df.columns else None,
            "taker_buy_base": None,
            "taker_buy_quote": None,
        }
    )
    # Drop the still-forming candle (last bar may be incomplete)
    if len(out) > 1:
        out = out.iloc[:-1].copy()
    return out.reset_index(drop=True)


def fetch_mt5_candles(
    *,
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime | None = None,
    broker: MT5Broker | None = None,
) -> pd.DataFrame:
    """Download closed OHLC bars from MT5 for [start, end]."""
    if mt5 is None:
        raise ImportError("MetaTrader5 package not installed")
    if interval not in INTERVAL_TO_MT5:
        raise ValueError(f"Unsupported interval {interval}")

    own = broker is None
    broker = broker or MT5Broker(MT5Config.from_env())
    if own or not getattr(broker, "_connected", False):
        broker.connect()

    tf = INTERVAL_TO_MT5[interval]
    end = end or datetime.now(timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    # MT5 copy_rates_range uses naive datetime in terminal TZ; pass UTC-ish naive
    start_naive = start.astimezone(timezone.utc).replace(tzinfo=None)
    end_naive = end.astimezone(timezone.utc).replace(tzinfo=None)

    mt5.symbol_select(symbol, True)
    chunks: list[pd.DataFrame] = []
    # Page in ~50k bar windows if needed (MT5 often caps ~100k)
    cursor = start_naive
    max_bars = 50000
    while cursor < end_naive:
        rates = mt5.copy_rates_range(symbol, tf, cursor, end_naive)
        if rates is None or len(rates) == 0:
            # Fallback: copy_rates_from
            rates = mt5.copy_rates_from(symbol, tf, cursor, max_bars)
            if rates is None or len(rates) == 0:
                logger.warning("No MT5 rates for %s %s from %s: %s", symbol, interval, cursor, mt5.last_error())
                break
        part = rates_to_candles(rates, symbol=symbol, interval=interval)
        if part.empty:
            break
        chunks.append(part)
        last = pd.Timestamp(part["open_time"].iloc[-1]).to_pydatetime()
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        nxt = (last + timedelta(seconds=1)).astimezone(timezone.utc).replace(tzinfo=None)
        if nxt <= cursor:
            break
        cursor = nxt
        if len(rates) < max_bars // 2:
            break

    if own:
        broker.shutdown()

    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    out = out.drop_duplicates(subset=["symbol", "interval", "open_time"]).sort_values("open_time")
    return out.reset_index(drop=True)


def sample_exness_costs(
    *,
    symbol: str,
    broker: MT5Broker | None = None,
    tick_samples: int = 30,
    deal_lookback_days: int = 30,
) -> dict[str, Any]:
    """
    Estimate round-trip trading costs from the connected MT5 account/symbol.

    Returns fee_rate (fraction of notional per side), slippage (half-spread fraction),
    and diagnostic spread stats.
    """
    if mt5 is None:
        raise ImportError("MetaTrader5 package not installed")

    own = broker is None
    broker = broker or MT5Broker(MT5Config.from_env())
    if own or not getattr(broker, "_connected", False):
        info = broker.connect()
    else:
        info = broker.account_info()

    mt5.symbol_select(symbol, True)
    si = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if si is None or tick is None:
        raise RuntimeError(f"Cannot read symbol/tick for {symbol}: {mt5.last_error()}")

    point = float(si.point or 0.01)
    spreads: list[float] = []
    mid = float((tick.ask + tick.bid) / 2.0) or float(tick.ask or tick.bid or 1.0)
    spreads.append(abs(float(tick.ask) - float(tick.bid)))

    # Sample recent M1 bars' spread field when present
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, max(5, tick_samples))
    names = getattr(getattr(rates, "dtype", None), "names", None) or ()
    if rates is not None and len(rates) > 0 and "spread" in names:
        for row in rates:
            sp = float(row["spread"]) * point
            if sp > 0:
                spreads.append(sp)

    avg_spread = float(sum(spreads) / len(spreads)) if spreads else mid * 0.0002
    half_spread = avg_spread / 2.0
    slippage = half_spread / mid if mid > 0 else 0.0001

    # Commission from recent deals (USD per deal → fraction of notional)
    commission_total = 0.0
    notional_total = 0.0
    deal_n = 0
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=deal_lookback_days)
    deals = mt5.history_deals_get(start, end)
    if deals:
        for d in deals:
            if str(getattr(d, "symbol", "")) != symbol:
                continue
            vol = float(getattr(d, "volume", 0) or 0)
            px = float(getattr(d, "price", 0) or 0)
            comm = abs(float(getattr(d, "commission", 0) or 0))
            swap = abs(float(getattr(d, "swap", 0) or 0))
            # Ignore pure balance ops
            if vol <= 0 or px <= 0:
                continue
            notional = vol * px * float(si.trade_contract_size or 1.0)
            if notional <= 0:
                continue
            commission_total += comm
            # swap is financing — not modeled as fee_rate; noted separately
            notional_total += notional
            deal_n += 1
            _ = swap

    fee_rate = (commission_total / notional_total) if notional_total > 0 else 0.0
    # Exness Standard is often commission-free (spread-only)
    if fee_rate < 1e-8:
        fee_rate = 0.0

    costs = {
        "symbol": symbol,
        "server": info.get("server"),
        "login": info.get("login"),
        "sampled_at": datetime.now(timezone.utc).isoformat(),
        "mid_price": mid,
        "avg_spread": avg_spread,
        "avg_spread_bps": (avg_spread / mid) * 10_000 if mid else None,
        "half_spread": half_spread,
        "slippage": float(slippage),  # per-side fractional (half-spread / mid)
        "fee_rate": float(fee_rate),  # per-side fraction of notional
        "deal_samples": deal_n,
        "commission_total_usd": commission_total,
        "notional_sampled_usd": notional_total,
        "trade_contract_size": float(si.trade_contract_size or 1.0),
        "point": point,
        "digits": int(si.digits),
        "notes": (
            "slippage ≈ half bid-ask as fraction of mid; "
            "fee_rate from history commissions (0 if spread-only account)."
        ),
    }

    ensure_directories()
    COSTS_PATH.write_text(json.dumps(costs, indent=2, default=str), encoding="utf-8")
    logger.info(
        "Exness costs %s spread=%.2f (%.2f bps) slippage=%.6f fee_rate=%.6f → %s",
        symbol,
        avg_spread,
        costs["avg_spread_bps"] or 0,
        slippage,
        fee_rate,
        COSTS_PATH,
    )

    if own:
        broker.shutdown()
    return costs


def load_exness_costs(path: Path | None = None) -> dict[str, Any]:
    p = Path(path or COSTS_PATH)
    if not p.exists():
        return {
            "symbol": "BTCUSDm",
            "slippage": 0.00015,
            "fee_rate": 0.0,
            "avg_spread_bps": 3.0,
            "notes": "defaults — run download_mt5_candles.py to sample",
        }
    return json.loads(p.read_text(encoding="utf-8"))


def download_and_store(
    *,
    symbol: str = "BTCUSDm",
    interval: str = "1h",
    years: float = 4.0,
    store: CandleStore | None = None,
    sample_costs: bool = True,
) -> dict[str, Any]:
    """Fetch MT5 candles into SQLite and optionally sample costs."""
    ensure_directories()
    store = store or CandleStore()
    broker = MT5Broker(MT5Config.from_env())
    account = broker.connect()
    # Prefer configured symbol if set
    cfg_sym = broker.cfg.symbol or symbol
    symbol = cfg_sym if cfg_sym else symbol

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=int(years * 365.25))
    candles = fetch_mt5_candles(
        symbol=symbol,
        interval=interval,
        start=start,
        end=end,
        broker=broker,
    )
    n = store.upsert_candles(candles) if not candles.empty else 0
    costs = sample_exness_costs(symbol=symbol, broker=broker) if sample_costs else load_exness_costs()
    broker.shutdown()
    return {
        "ok": n > 0,
        "symbol": symbol,
        "interval": interval,
        "upserted": n,
        "rows": len(candles),
        "start": str(candles["open_time"].iloc[0]) if len(candles) else None,
        "end": str(candles["open_time"].iloc[-1]) if len(candles) else None,
        "account": {"login": account.get("login"), "server": account.get("server")},
        "costs": costs,
    }
