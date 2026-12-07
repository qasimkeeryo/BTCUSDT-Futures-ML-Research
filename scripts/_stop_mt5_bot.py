"""Detached entry: stop MT5 bot (called by stop_mt5_bot.ps1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.live.mt5_controller import stop_bot  # noqa: E402


def main() -> None:
    print(json.dumps(stop_bot(flatten=False), indent=2, default=str))


if __name__ == "__main__":
    main()
