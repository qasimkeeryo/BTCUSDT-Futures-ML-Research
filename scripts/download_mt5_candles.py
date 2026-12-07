"""Download Exness/MT5 OHLC into CandleStore and sample spread/commission costs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import ensure_directories, load_dotenv  # noqa: E402
from btc_futures.live.mt5_history import download_and_store  # noqa: E402


def main() -> None:
    load_dotenv()
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Download MT5 candles + Exness costs")
    p.add_argument("--symbol", default="BTCUSDm")
    p.add_argument("--interval", default="1h")
    p.add_argument("--years", type=float, default=4.0)
    p.add_argument("--no-costs", action="store_true")
    args = p.parse_args()
    result = download_and_store(
        symbol=args.symbol,
        interval=args.interval,
        years=args.years,
        sample_costs=not args.no_costs,
    )
    print(json.dumps(result, indent=2, default=str))
    if not result.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
