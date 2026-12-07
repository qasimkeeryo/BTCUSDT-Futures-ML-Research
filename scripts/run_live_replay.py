"""Launch the Streamlit app focused on Live Replay (equity / leverage / TF / period)."""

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
    print("Refreshing data before Live Replay launch...")
    try:
        summary = refresh_all_data(refresh_context=True)
        print(
            f"Refresh done: candles+={summary.get('candles_upserted')} "
            f"latest={summary.get('latest_candle_open')} close={summary.get('latest_close')}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Refresh warning (continuing): {exc}")

    print("Opening dashboard → use the **Live Replay** tab.")
    print("Set equity, leverage, timeframe, period → Start live replay.")
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true"]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
