"""Binance USD-M Futures REST helpers for multi-timeframe closed candles."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from btc_futures.config import FUTURES_REST_BASE, INTERVAL, KLINE_COLUMNS, SYMBOL

logger = logging.getLogger(__name__)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "btc-futures-research/0.1"})

INTERVAL_DELTA = {
    "1m": pd.Timedelta(minutes=1),
    "3m": pd.Timedelta(minutes=3),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "2h": pd.Timedelta(hours=2),
    "4h": pd.Timedelta(hours=4),
    "6h": pd.Timedelta(hours=6),
    "12h": pd.Timedelta(hours=12),
    "1d": pd.Timedelta(days=1),
}


def interval_timedelta(interval: str) -> pd.Timedelta:
    return INTERVAL_DELTA.get(interval, pd.Timedelta(hours=1))


def _to_ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _klines_to_frame(raw: list[list], interval: str = INTERVAL) -> pd.DataFrame:
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "n_trades",
        "taker_buy_base",
        "taker_buy_quote",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop(columns=["ignore"], errors="ignore")
    df["symbol"] = SYMBOL
    df["interval"] = interval
    return df


def fetch_klines_page(
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 1500,
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    retries: int = 4,
) -> pd.DataFrame:
    params: dict = {"symbol": symbol, "interval": interval, "limit": min(limit, 1500)}
    if start is not None:
        params["startTime"] = _to_ms(start)
    if end is not None:
        params["endTime"] = _to_ms(end)
    url = f"{FUTURES_REST_BASE}/fapi/v1/klines"
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                return pd.DataFrame()
            return _klines_to_frame(data, interval=interval)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
    if last_exc:
        raise last_exc
    return pd.DataFrame()


def fetch_closed_klines(
    start: datetime,
    end: datetime | None = None,
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    only_closed: bool = True,
) -> pd.DataFrame:
    """Fetch klines between start and end for any supported interval."""
    end = end or datetime.now(timezone.utc)
    delta = interval_timedelta(interval)
    frames: list[pd.DataFrame] = []
    cursor = start
    while cursor < end:
        page = fetch_klines_page(start=cursor, end=end, symbol=symbol, interval=interval)
        if page.empty:
            break
        page["interval"] = interval
        frames.append(page)
        last_open = page["open_time"].max()
        next_cursor = last_open + delta
        if next_cursor <= cursor:
            break
        cursor = next_cursor.to_pydatetime()
        time.sleep(0.15)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time")
    if only_closed:
        now = datetime.now(timezone.utc)
        df = df[df["open_time"] + delta <= pd.Timestamp(now)]
    return df.reset_index(drop=True)


def smoke_test_rest(symbol: str = SYMBOL, interval: str = INTERVAL) -> dict:
    url = f"{FUTURES_REST_BASE}/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": 3}
    resp = SESSION.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    df = _klines_to_frame(data, interval=interval)
    delta = interval_timedelta(interval)
    now = datetime.now(timezone.utc)
    closed = df[df["open_time"] + delta <= pd.Timestamp(now)]
    result = {
        "ok": True,
        "status_code": resp.status_code,
        "n_returned": len(df),
        "n_closed": len(closed),
        "latest_open_time": str(df["open_time"].max()) if len(df) else None,
        "endpoint": url,
        "interval": interval,
    }
    logger.info("REST smoke test OK: %s", result)
    return result
