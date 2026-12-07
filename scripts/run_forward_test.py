"""Run one hourly forward-test cycle (prediction log + outcome backfill)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import LOGS_DIR, ensure_directories
from btc_futures.live.forward_test import run_forward_cycle


def main() -> None:
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_forward_cycle()
    path = LOGS_DIR / "forward_last.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
