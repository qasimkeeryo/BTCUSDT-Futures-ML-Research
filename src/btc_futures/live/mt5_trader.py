"""
MT5 demo trading loop: poll new closed candles → strategy signal → sync positions.

Default is DRY RUN. Real demo orders require:
  MT5_LIVE=1
  MT5_ENABLE_TRADING=1
  a DEMO account (unless MT5_ALLOW_REAL=1)
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from btc_futures.config import LOGS_DIR, ensure_directories, load_dotenv
from btc_futures.data.store import CandleStore
from btc_futures.live.mt5_broker import MT5Broker, MT5Config
from btc_futures.live.mt5_controller import read_status, stop_requested, STATUS_PATH
from btc_futures.live.mt5_signals import latest_signal
from btc_futures.live.refresh import refresh_all_data

logger = logging.getLogger(__name__)


def _append_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _heartbeat(extra: dict[str, Any] | None = None) -> None:
    try:
        st = read_status()
        st["running"] = True
        st["heartbeat_at"] = datetime.now(timezone.utc).isoformat()
        if extra:
            st.update(extra)
        STATUS_PATH.write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass


def run_mt5_loop(
    *,
    interval: str = "1h",
    poll_seconds: float = 15.0,
    max_iters: int | None = None,
    refresh_feed: bool = True,
    cfg: MT5Config | None = None,
) -> None:
    load_dotenv()
    ensure_directories()
    cfg = cfg or MT5Config.from_env()
    store = CandleStore()
    broker = MT5Broker(cfg)
    log_path = LOGS_DIR / "mt5_trades.jsonl"

    account = broker.connect()
    logger.info(
        "MT5 loop start interval=%s dry_run=%s enable=%s equity=%.2f %s",
        interval,
        cfg.dry_run,
        cfg.enable_trading,
        account.get("equity"),
        "DEMO" if account.get("is_demo") else "REAL",
    )
    _heartbeat(
        {
            "account": {
                "login": account.get("login"),
                "server": account.get("server"),
                "equity": account.get("equity"),
                "balance": account.get("balance"),
                "is_demo": account.get("is_demo"),
            },
            "interval": interval,
            "dry_run": cfg.dry_run,
            "message": "Connected — polling for closed candles.",
        }
    )

    last_candle: str | None = None
    primed = False  # skip acting on the already-closed candle present at Start
    # Trailing-stop state (paper live_replay uses trail_atr_mult; MT5 must update SL live)
    trail_state: dict[str, Any] | None = None
    it = 0
    try:
        while True:
            if stop_requested():
                logger.info("Stop file detected — exiting MT5 loop")
                break
            it += 1
            if refresh_feed:
                try:
                    if interval == "1h":
                        refresh_all_data(store=store, refresh_context=False)
                    else:
                        from datetime import timedelta

                        from btc_futures.data.rest_client import fetch_closed_klines
                        from btc_futures.data.validate import validate_candles

                        now = datetime.now(timezone.utc)
                        fresh = fetch_closed_klines(
                            start=now - timedelta(days=3),
                            end=now,
                            interval=interval,
                            only_closed=True,
                        )
                        if not fresh.empty:
                            fresh["interval"] = interval
                            clean, _ = validate_candles(fresh)
                            store.upsert_candles(clean)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("feed refresh: %s", exc)

            try:
                sig = latest_signal(interval=interval, store=store)
            except Exception as exc:  # noqa: BLE001
                logger.exception("signal failed: %s", exc)
                time.sleep(poll_seconds)
                continue

            candle_t = sig["candle_open_time"]
            side = sig["signal"]
            now = datetime.now(timezone.utc).isoformat()
            broker_meta = sig.get("broker") or {}
            max_hold = int(broker_meta.get("max_hold_bars") or 1)

            # Prime on the candle already closed at Start — wait for the *next* close
            if not primed:
                last_candle = candle_t
                primed = True
                logger.info(
                    "Primed on candle %s signal=%s — waiting for next %s close before trading",
                    candle_t,
                    side,
                    interval,
                )
                _heartbeat(
                    {
                        "last_signal": side,
                        "last_candle": candle_t,
                        "max_hold_bars": max_hold,
                        "message": (
                            f"Started — waiting for next closed {interval} candle "
                            f"(current={candle_t}, signal={side})"
                        ),
                    }
                )
                if max_iters is not None and it >= max_iters:
                    break
                time.sleep(poll_seconds)
                continue

            trail_mult = float(broker_meta.get("trail_atr_mult") or 0.0)
            atr = float(sig.get("atr") or 0.0)

            # Only act once per newly closed candle
            if candle_t != last_candle:
                desired = side if side in ("LONG", "SHORT") else "FLAT"
                # Paper freeze uses max_hold_bars=1 → flatten/reopen each new bar
                force_reopen = max_hold <= 1 and desired in ("LONG", "SHORT")
                logger.info(
                    "New candle %s signal=%s close=%.2f strategy=%s max_hold=%s force_reopen=%s",
                    candle_t,
                    side,
                    sig["close"],
                    sig["strategy"],
                    max_hold,
                    force_reopen,
                )
                trail_state = None
                try:
                    result = broker.sync_side(
                        desired,
                        sl=sig.get("sl"),
                        tp=sig.get("tp"),
                        force_reopen=force_reopen,
                    )
                    # Arm trailing stop state after a fresh open/reopen
                    if (
                        desired in ("LONG", "SHORT")
                        and trail_mult > 0
                        and atr > 0
                        and result.get("action") in {"open", "reopen"}
                    ):
                        entry = float(sig["close"])
                        trail_lvl = (
                            entry - trail_mult * atr
                            if desired == "LONG"
                            else entry + trail_mult * atr
                        )
                        trail_state = {
                            "side": desired,
                            "atr": atr,
                            "trail_mult": trail_mult,
                            "trail": trail_lvl,
                            "tp": sig.get("tp"),
                        }
                except Exception as exc:  # noqa: BLE001
                    result = {"ok": False, "error": str(exc)}
                    logger.exception("MT5 sync failed")

                row = {
                    "ts": now,
                    "candle_open_time": candle_t,
                    "interval": interval,
                    "signal": side,
                    "prob_up": sig.get("prob_up"),
                    "close": sig.get("close"),
                    "tp": sig.get("tp"),
                    "sl": sig.get("sl"),
                    "strategy": sig.get("strategy"),
                    "max_hold_bars": max_hold,
                    "account": broker.account_info(),
                    "positions": broker.positions(),
                    "result": result,
                    "dry_run": cfg.dry_run,
                }
                _append_log(log_path, row)
                last_candle = candle_t
                _heartbeat(
                    {
                        "last_signal": side,
                        "last_candle": candle_t,
                        "last_result": result,
                        "max_hold_bars": max_hold,
                        "account": row.get("account"),
                        "positions": row.get("positions"),
                        "message": f"Acted on {candle_t}: {side}",
                    }
                )
            else:
                # Same candle: manage trailing SL like paper live_replay (trail exits)
                trail_msg = f"Waiting for next {interval} candle (signal={side})"
                if trail_state and trail_mult > 0:
                    try:
                        positions = broker.positions()
                        same = [p for p in positions if p["side"] == trail_state["side"]]
                        if not same:
                            trail_state = None
                        else:
                            px = float(sig["close"])
                            atr_i = float(trail_state["atr"])
                            mult = float(trail_state["trail_mult"])
                            if trail_state["side"] == "LONG":
                                new_trail = max(float(trail_state["trail"]), px - mult * atr_i)
                                # Only ratchet SL up
                                if new_trail > float(same[0].get("sl") or 0):
                                    mod = broker.modify_sltp(
                                        same[0]["ticket"],
                                        sl=new_trail,
                                        tp=trail_state.get("tp"),
                                    )
                                    trail_state["trail"] = new_trail
                                    trail_msg = f"Trail LONG SL->{new_trail:.2f} ({mod.get('ok')})"
                                    _append_log(
                                        log_path,
                                        {
                                            "ts": now,
                                            "action": "trail_update",
                                            "side": "LONG",
                                            "sl": new_trail,
                                            "close": px,
                                            "result": mod,
                                        },
                                    )
                            else:
                                cur_sl = float(same[0].get("sl") or 0) or 1e18
                                new_trail = min(float(trail_state["trail"]), px + mult * atr_i)
                                if new_trail < cur_sl:
                                    mod = broker.modify_sltp(
                                        same[0]["ticket"],
                                        sl=new_trail,
                                        tp=trail_state.get("tp"),
                                    )
                                    trail_state["trail"] = new_trail
                                    trail_msg = f"Trail SHORT SL->{new_trail:.2f} ({mod.get('ok')})"
                                    _append_log(
                                        log_path,
                                        {
                                            "ts": now,
                                            "action": "trail_update",
                                            "side": "SHORT",
                                            "sl": new_trail,
                                            "close": px,
                                            "result": mod,
                                        },
                                    )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("trail update failed: %s", exc)

                logger.debug("Waiting for next %s candle (last=%s signal=%s)", interval, candle_t, side)
                _heartbeat(
                    {
                        "last_signal": side,
                        "last_candle": candle_t,
                        "max_hold_bars": max_hold,
                        "trail": trail_state,
                        "message": trail_msg,
                    }
                )

            if max_iters is not None and it >= max_iters:
                logger.info("Reached max_iters=%s — stopping", max_iters)
                break
            time.sleep(poll_seconds)
    finally:
        broker.shutdown()
        try:
            st = read_status()
            st["running"] = False
            st["message"] = "Bot stopped."
            st["stopped_at"] = datetime.now(timezone.utc).isoformat()
            STATUS_PATH.write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
        except Exception:
            pass
        logger.info("MT5 loop stopped")
