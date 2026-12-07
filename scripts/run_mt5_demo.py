"""
Connect to MetaTrader 5 and trade the frozen strategy on a DEMO account.

Setup
-----
1. Install / open MetaTrader 5 and log into your **demo** account once in the terminal.
2. Copy `.env.example` → `.env` and fill:

     MT5_LOGIN=12345678
     MT5_PASSWORD=your_demo_password
     MT5_SERVER=YourBroker-Demo
     MT5_SYMBOL=BTCUSD
     MT5_LEVERAGE=1

3. Dry-run first (no orders):

     python scripts/run_mt5_demo.py --interval 1h

4. Send real **demo** orders:

     set MT5_LIVE=1
     set MT5_ENABLE_TRADING=1
     python scripts/run_mt5_demo.py --interval 1h --live

Safety: refuses REAL accounts unless MT5_ALLOW_REAL=1. Educational use only.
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
    parser.add_argument("--interval", default="1h", choices=["1m", "5m", "15m", "30m", "1h", "4h"])
    parser.add_argument("--poll", type=float, default=15.0, help="Seconds between polls")
    parser.add_argument("--max-iters", type=int, default=None, help="Stop after N polls (test)")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable demo order sends (also requires MT5_LIVE=1 and MT5_ENABLE_TRADING=1)",
    )
    parser.add_argument("--symbol", default=None, help="Override MT5 symbol (e.g. BTCUSD)")
    parser.add_argument("--leverage", type=float, default=None, help="Override sizing leverage")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    from btc_futures.config import load_dotenv
    from btc_futures.live.mt5_broker import MT5Config
    from btc_futures.live.mt5_trader import run_mt5_loop

    load_dotenv()
    if args.live:
        os.environ["MT5_LIVE"] = "1"
        os.environ["MT5_ENABLE_TRADING"] = "1"

    cfg = MT5Config.from_env()
    if args.symbol:
        cfg.symbol = args.symbol
    if args.leverage is not None:
        cfg.leverage = float(args.leverage)
    if args.live:
        cfg.dry_run = False
        cfg.enable_trading = True

    print("=" * 60)
    print("MT5 DEMO TRADER")
    print(f"  interval     : {args.interval}")
    print(f"  symbol       : {cfg.symbol}")
    print(f"  leverage     : {cfg.leverage}x (sizing)")
    print(f"  dry_run      : {cfg.dry_run}")
    print(f"  enable_trade : {cfg.enable_trading}")
    print(f"  allow_real   : {cfg.allow_real}")
    print("=" * 60)
    if cfg.dry_run or not cfg.enable_trading:
        print("MODE: DRY RUN — signals only, no orders sent.")
        print("To trade demo money: add --live  (and keep a DEMO account).")
    else:
        print("MODE: LIVE DEMO ORDERS — ensure this is a DEMO account with ~$100.")
        print("Ctrl+C to stop. Positions use magic number", cfg.magic)

    run_mt5_loop(
        interval=args.interval,
        poll_seconds=args.poll,
        max_iters=args.max_iters,
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
