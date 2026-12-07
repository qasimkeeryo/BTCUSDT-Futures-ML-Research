"""Refresh all data to now, then launch the Streamlit dashboard."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
APP = ROOT / "src" / "btc_futures" / "dashboard" / "app.py"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from btc_futures.config import load_dotenv
    from btc_futures.live.refresh import refresh_all_data

    load_dotenv()
    print("Refreshing data to current time before launch...")
    summary = refresh_all_data(refresh_context=True)
    print(
        f"Refresh done: candles+={summary.get('candles_upserted')} "
        f"latest={summary.get('latest_candle_open')} close={summary.get('latest_close')}"
    )
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP)]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
