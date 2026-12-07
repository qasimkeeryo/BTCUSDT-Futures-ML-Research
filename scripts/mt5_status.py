"""Quick MT5 connection / account / symbol check (no orders)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from btc_futures.config import load_dotenv
    from btc_futures.live.mt5_broker import MT5Broker, MT5Config

    load_dotenv()
    cfg = MT5Config.from_env()
    cfg.dry_run = True
    cfg.enable_trading = False
    broker = MT5Broker(cfg)
    try:
        account = broker.connect()
        symbol = broker.symbol_info()
        positions = broker.positions()
        vol = broker.volume_for_equity()
        print(
            json.dumps(
                {
                    "account": account,
                    "symbol": symbol,
                    "bot_positions": positions,
                    "suggested_volume": vol,
                    "config": {
                        "symbol": cfg.symbol,
                        "leverage": cfg.leverage,
                        "dry_run": cfg.dry_run,
                        "enable_trading": cfg.enable_trading,
                        "allow_real": cfg.allow_real,
                    },
                },
                indent=2,
            )
        )
    finally:
        broker.shutdown()


if __name__ == "__main__":
    main()
