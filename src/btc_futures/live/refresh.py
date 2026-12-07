"""Refresh all market/context data up to the current UTC time."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from btc_futures.config import HISTORY_START, load_dotenv
from btc_futures.data.macro import (
    build_econ_event_calendar,
    download_all_fred,
    download_dxy,
    download_fear_greed,
)
from btc_futures.data.rest_client import fetch_closed_klines
from btc_futures.data.store import CandleStore
from btc_futures.data.validate import validate_candles

logger = logging.getLogger(__name__)


def refresh_all_data(
    store: CandleStore | None = None,
    lookback_days: int = 14,
    refresh_context: bool = True,
) -> dict[str, Any]:
    """
    Pull newly closed hourly candles and refresh DXY / Fear&Greed / FRED / calendar.

    Safe to call on every app start. Deduplicates by primary keys in SQLite.
    """
    load_dotenv()
    store = store or CandleStore()
    now = datetime.now(timezone.utc)
    summary: dict[str, Any] = {"refreshed_at": now.isoformat(), "ok": True}

    # Determine candle backfill start from last stored candle (or lookback)
    existing = store.load_candles()
    if existing.empty:
        start = now - timedelta(days=lookback_days)
        summary["candle_mode"] = "lookback_only"
    else:
        last = pd.Timestamp(existing["open_time"].max()).to_pydatetime()
        start = last - timedelta(hours=2)  # overlap for safety
        summary["candle_mode"] = "incremental"
        summary["last_stored_open"] = str(last)

    try:
        fresh = fetch_closed_klines(start=start, end=now, only_closed=True)
        if fresh.empty:
            summary["candles_upserted"] = 0
        else:
            clean, report = validate_candles(fresh)
            n = store.upsert_candles(clean)
            store.log_quality(report.to_dict())
            summary["candles_upserted"] = n
            summary["candle_validation"] = {
                "n_in": report.n_rows_in,
                "n_out": report.n_rows_out,
                "missing_hours": len(report.missing_hours),
            }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Candle refresh failed")
        summary["candles_error"] = str(exc)
        summary["ok"] = False

    if refresh_context:
        try:
            dxy = download_dxy(start=HISTORY_START, end=now)
            summary["dxy_upserted"] = store.upsert_dxy(dxy)
        except Exception as exc:  # noqa: BLE001
            summary["dxy_error"] = str(exc)

        try:
            fng = download_fear_greed()
            summary["fear_greed_upserted"] = store.upsert_fear_greed(fng)
        except Exception as exc:  # noqa: BLE001
            summary["fear_greed_error"] = str(exc)

        try:
            fred = download_all_fred()
            n_fred = 0
            for sid, frame in fred.items():
                n_fred += store.upsert_macro_series(sid, frame)
            summary["fred_upserted"] = n_fred
            summary["fred_available"] = {k: (not v.empty) for k, v in fred.items()}
        except Exception as exc:  # noqa: BLE001
            summary["fred_error"] = str(exc)

        try:
            events = build_econ_event_calendar(start=HISTORY_START, end=now + timedelta(days=60))
            summary["econ_events_upserted"] = store.upsert_econ_events(events)
        except Exception as exc:  # noqa: BLE001
            summary["econ_events_error"] = str(exc)

    latest = store.load_candles()
    if not latest.empty:
        summary["latest_candle_open"] = str(latest["open_time"].max())
        summary["latest_close"] = float(latest.iloc[-1]["close"])
        summary["n_candles"] = int(len(latest))

    store.log_run("refresh_all_data", summary)
    logger.info("Data refresh summary: %s", summary)
    return summary
