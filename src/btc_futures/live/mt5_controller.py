"""
Start / stop the MT5 demo bot as a background process (Streamlit-friendly).

Does NOT auto-start. Status files live under logs/.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from btc_futures.config import LOGS_DIR, PROJECT_ROOT, ensure_directories, load_dotenv

PID_PATH = LOGS_DIR / "mt5_bot.pid"
STOP_PATH = LOGS_DIR / "mt5_bot.stop"
STATUS_PATH = LOGS_DIR / "mt5_bot_status.json"
AUTOSTART_FLAG = LOGS_DIR / "mt5_bot_autostart.flag"
WORKER = PROJECT_ROOT / "scripts" / "run_mt5_worker.py"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(payload: dict[str, Any]) -> None:
    ensure_directories()
    payload = dict(payload)
    payload["updated_at"] = _now()
    STATUS_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_status() -> dict[str, Any]:
    if STATUS_PATH.exists():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"running": False, "message": "Bot has not been started."}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            # 0 signal / OpenProcess check via tasklist is heavy; use os.kill(pid, 0) not on Windows.
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return False
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def is_running() -> bool:
    if not PID_PATH.exists():
        return False
    try:
        pid = int(PID_PATH.read_text(encoding="utf-8").strip())
    except Exception:
        return False
    alive = _pid_alive(pid)
    if not alive:
        PID_PATH.unlink(missing_ok=True)
        st = read_status()
        if st.get("running"):
            st["running"] = False
            st["message"] = "Process exited."
            _write_status(st)
    return alive


def start_bot(
    *,
    interval: str = "1h",
    poll_seconds: float = 20.0,
    live_demo: bool = True,
    leverage: str = "1",
) -> dict[str, Any]:
    """
    Launch the worker subprocess. live_demo=True sends demo orders
    (MT5_LIVE + MT5_ENABLE_TRADING). Does nothing if already running.
    """
    load_dotenv()
    ensure_directories()
    if is_running():
        st = read_status()
        st["message"] = "Already running."
        return st

    STOP_PATH.unlink(missing_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    if live_demo:
        env["MT5_LIVE"] = "1"
        env["MT5_ENABLE_TRADING"] = "1"
    else:
        env["MT5_LIVE"] = "0"
        env["MT5_ENABLE_TRADING"] = "0"
    env["MT5_LEVERAGE"] = str(leverage)
    env["MT5_BOT_INTERVAL"] = interval
    env["MT5_BOT_POLL"] = str(poll_seconds)

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

    proc = subprocess.Popen(
        [
            sys.executable,
            str(WORKER),
            "--interval",
            interval,
            "--poll",
            str(poll_seconds),
            "--live" if live_demo else "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=(LOGS_DIR / "mt5_bot_stdout.log").open("a", encoding="utf-8"),
        stderr=(LOGS_DIR / "mt5_bot_stderr.log").open("a", encoding="utf-8"),
        creationflags=creationflags,
    )
    PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    # Mark that a supervised start occurred (dashboard/status consumers may read this flag)
    AUTOSTART_FLAG.write_text(_now(), encoding="utf-8")
    status = {
        "running": True,
        "pid": proc.pid,
        "interval": interval,
        "poll_seconds": poll_seconds,
        "live_demo": live_demo,
        "leverage": leverage,
        "strategy": "multitf_1h_frozen",
        "autostart_armed": True,
        "message": "Bot started. Waiting for next closed 1h candle to trade.",
        "started_at": _now(),
    }
    _write_status(status)
    return status


def stop_bot(*, flatten: bool = False) -> dict[str, Any]:
    """Request stop via stop-file; escalate to terminate if needed."""
    ensure_directories()
    STOP_PATH.write_text(_now(), encoding="utf-8")
    st = read_status()
    st["stop_requested"] = True
    st["message"] = "Stop requested…"
    _write_status(st)

    if not PID_PATH.exists():
        st["running"] = False
        st["message"] = "Bot was not running."
        _write_status(st)
        return st

    try:
        pid = int(PID_PATH.read_text(encoding="utf-8").strip())
    except Exception:
        pid = -1

    # Give the loop a moment to exit cleanly
    for _ in range(20):
        if not _pid_alive(pid):
            break
        time.sleep(0.25)

    if _pid_alive(pid):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], check=False, capture_output=True)
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
        time.sleep(0.5)

    PID_PATH.unlink(missing_ok=True)
    STOP_PATH.unlink(missing_ok=True)
    AUTOSTART_FLAG.unlink(missing_ok=True)

    if flatten:
        try:
            from btc_futures.live.mt5_broker import MT5Broker, MT5Config

            load_dotenv()
            cfg = MT5Config.from_env()
            cfg.dry_run = False
            cfg.enable_trading = True
            broker = MT5Broker(cfg)
            broker.connect()
            closed = broker.close_all()
            broker.shutdown()
            st["flattened"] = closed
        except Exception as exc:  # noqa: BLE001
            st["flatten_error"] = str(exc)

    st["running"] = False
    st["pid"] = None
    st["message"] = "Bot stopped."
    st["stopped_at"] = _now()
    _write_status(st)
    return st


def stop_requested() -> bool:
    return STOP_PATH.exists()
