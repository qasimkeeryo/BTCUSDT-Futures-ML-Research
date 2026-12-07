"""Refresh data, then print frozen max-profit paper-trading forecast."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import MODELS_DIR, ensure_directories, load_dotenv
from btc_futures.data.store import CandleStore
from btc_futures.live.refresh import refresh_all_data


def main() -> None:
    load_dotenv()
    ensure_directories()
    store = CandleStore()
    print("Refreshing data to current time (paper-trading feed)...")
    summary = refresh_all_data(store=store, refresh_context=True)
    print(f"latest candle={summary.get('latest_candle_open')} close={summary.get('latest_close')}")

    if (MODELS_DIR / "profit_best_meta.json").exists():
        from btc_futures.trading.predict import predict_profit_latest

        result = predict_profit_latest(store=store)
        print(result["card"].format_text())
        test = result["meta"].get("test") or {}
        print(
            f"\n[PAPER] Frozen max-profit TEST net={test.get('net_return'):.4f} "
            f"wr={test.get('win_rate'):.3f} trades={test.get('n_trades')} "
            f"dd={test.get('max_drawdown'):.4f}"
        )
        print("NOTE: Simulated fills only — no real exchange orders.")
        return

    # Fallbacks
    if (MODELS_DIR / "scalp_best_meta.json").exists():
        from btc_futures.scalping.predict import predict_scalp_latest

        result = predict_scalp_latest(store=store)
        print(result["card"].format_text())
        return

    raise SystemExit("No frozen strategy found. Run scripts/optimize_profit.py first.")


if __name__ == "__main__":
    main()
