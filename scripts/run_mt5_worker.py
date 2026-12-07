"""
Background MT5 worker used by the Streamlit Start/Stop buttons.

Forced to the frozen multi-TF **1h** strategy by default.
Stopped via logs/mt5_bot.stop (do not launch unless Start is pressed).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", default=os.getenv("MT5_BOT_INTERVAL", "1h"))
    parser.add_argument("--poll", type=float, default=float(os.getenv("MT5_BOT_POLL", "20")))
    parser.add_argument("--live", action="store_true", help="Send demo orders")
    parser.add_argument("--dry-run", action="store_true", help="Signals only")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(ROOT / "logs" / "mt5_bot_worker.log", encoding="utf-8"),
        ],
    )

    from btc_futures.config import load_dotenv
    from btc_futures.live.mt5_broker import MT5Config
    from btc_futures.live.mt5_trader import run_mt5_loop

    load_dotenv()
    live = bool(args.live) and not bool(args.dry_run)
    if live:
        os.environ["MT5_LIVE"] = "1"
        os.environ["MT5_ENABLE_TRADING"] = "1"

    cfg = MT5Config.from_env()
    if live:
        cfg.dry_run = False
        cfg.enable_trading = True
    else:
        cfg.dry_run = True
        cfg.enable_trading = False

    # Dashboard 1h paper strategy bridge — keep interval on 1h unless overridden
    interval = args.interval or "1h"
    logging.getLogger(__name__).info(
        "Worker start interval=%s live=%s dry_run=%s symbol=%s",
        interval,
        live,
        cfg.dry_run,
        cfg.symbol,
    )
    run_mt5_loop(interval=interval, poll_seconds=args.poll, cfg=cfg)


if __name__ == "__main__":
    main()
