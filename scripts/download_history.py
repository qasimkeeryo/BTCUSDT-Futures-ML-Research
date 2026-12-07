"""Download historical BTCUSDT 1h futures candles into SQLite."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import HISTORY_END, HISTORY_START, LOGS_DIR, ensure_directories
from btc_futures.data.download import download_historical_klines
from btc_futures.data.rest_client import smoke_test_rest
from btc_futures.data.store import CandleStore
from btc_futures.data.validate import validate_candles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-rest-smoke", action="store_true")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 checksum verification")
    args = parser.parse_args()

    ensure_directories()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "download_history.log", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("download_history")

    if not args.skip_rest_smoke:
        smoke = smoke_test_rest()
        logger.info("REST smoke test: %s", smoke)

    logger.info("Downloading archive klines %s -> %s", HISTORY_START, HISTORY_END)
    raw = download_historical_klines(start=HISTORY_START, end=HISTORY_END, verify=not args.no_verify)
    clean, report = validate_candles(raw, drop_invalid=True)

    store = CandleStore()
    n = store.upsert_candles(clean)
    store.log_quality(report.to_dict())
    store.log_run(
        "download_history",
        {
            "n_upserted": n,
            "start": str(HISTORY_START),
            "end": str(HISTORY_END),
            "validation": report.to_dict(),
        },
    )

    report_path = LOGS_DIR / "validation_report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    logger.info("Stored %s candles in %s", n, store.db_path)
    logger.info("Missing hours: %s", len(report.missing_hours))
    logger.info("Wrote validation report to %s", report_path)


if __name__ == "__main__":
    main()
