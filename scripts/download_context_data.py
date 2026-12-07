"""Download DXY, FRED macro, Fear & Greed, and econ event calendar into SQLite."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import FRED_SERIES, LOGS_DIR, ensure_directories, load_dotenv
from btc_futures.data.macro import download_all_context
from btc_futures.data.store import CandleStore


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fred-api-key", default=None, help="Or set env FRED_API_KEY / .env")
    args = parser.parse_args()

    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("download_context")

    ctx = download_all_context(api_key=args.fred_api_key)
    store = CandleStore()

    n_dxy = store.upsert_dxy(ctx["dxy"])
    n_fng = store.upsert_fear_greed(ctx["fear_greed"])
    n_ev = store.upsert_econ_events(ctx["econ_events"])
    n_fred = 0
    for series_id, frame in ctx["fred"].items():
        n_fred += store.upsert_macro_series(series_id, frame)

    summary = {
        "dxy_rows": n_dxy,
        "fear_greed_rows": n_fng,
        "econ_events": n_ev,
        "fred_rows": n_fred,
        "fred_available": ctx["fred_available"],
        "fred_aliases": FRED_SERIES,
    }
    store.log_run("download_context_data", summary)
    path = LOGS_DIR / "context_download.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Context download summary: %s", summary)


if __name__ == "__main__":
    main()
