"""Detached entry: start frozen 1h MT5 demo bot (called by start_mt5_bot_detached.ps1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.live.mt5_controller import is_running, read_status, start_bot  # noqa: E402


def main() -> None:
    if is_running():
        print(json.dumps(read_status(), indent=2, default=str))
        return
    print(
        json.dumps(
            start_bot(interval="1h", poll_seconds=20.0, live_demo=True, leverage="100"),
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
