"""Download multi-timeframe BTCUSDT candles into SQLite (1m/5m/15m/30m/1h/4h)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import (
    HISTORY_START,
    LOGS_DIR,
    TF_HISTORY_DAYS,
    TIMEFRAMES,
    ensure_directories,
    load_dotenv,
)
from btc_futures.data.download import download_historical_klines
from btc_futures.data.rest_client import fetch_closed_klines
from btc_futures.data.store import CandleStore
from btc_futures.data.validate import validate_candles


def _window_start(interval: str, now: datetime) -> datetime:
    days = TF_HISTORY_DAYS.get(interval, 90)
    if not days:
        return HISTORY_START
    return now - timedelta(days=days)


def ingest_interval(store: CandleStore, interval: str, prefer_archive: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    start = _window_start(interval, now)
    log = logging.getLogger("download_multitf")
    log.info("Fetching %s from %s -> %s", interval, start, now)

    df = None
    source = "rest"
    # Prefer archive for >=15m; REST for 1m/5m (faster incremental) and as fallback
    if prefer_archive and interval in ("15m", "30m", "1h", "4h"):
        try:
            df = download_historical_klines(start=start, end=now, interval=interval, verify=True)
            source = "archive"
        except Exception as exc:  # noqa: BLE001
            log.warning("Archive failed for %s (%s); falling back to REST", interval, exc)

    if df is None or df.empty:
        df = fetch_closed_klines(start=start, end=now, interval=interval, only_closed=True)
        source = "rest"

    if df.empty:
        return {"interval": interval, "rows": 0, "source": source, "ok": False}

    df["interval"] = interval
    clean, report = validate_candles(df)
    n = store.upsert_candles(clean)
    return {
        "interval": interval,
        "rows": n,
        "source": source,
        "ok": True,
        "start": str(clean["open_time"].min()),
        "end": str(clean["open_time"].max()),
        "missing_hours_or_bars": len(report.missing_hours),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", nargs="*", default=list(TIMEFRAMES))
    args = parser.parse_args()

    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = CandleStore()
    results = []
    for iv in args.intervals:
        try:
            results.append(ingest_interval(store, iv))
        except Exception as exc:  # noqa: BLE001
            logging.exception("Failed %s", iv)
            results.append({"interval": iv, "ok": False, "error": str(exc)})

    path = LOGS_DIR / "multitf_download.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
