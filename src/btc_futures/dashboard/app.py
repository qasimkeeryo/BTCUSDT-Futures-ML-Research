"""Streamlit dashboard: monitor + live candle replay paper trading."""

from __future__ import annotations

import sys
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import (
    DB_PATH,
    INITIAL_CAPITAL_USD,
    LIVE_LEVERAGE,
    MODELS_DIR,
    TIMEFRAMES,
    load_dotenv,
)
from btc_futures.dashboard.charting import build_broker_chart
from btc_futures.dashboard.timefmt import (
    combine_12h,
    format_pst,
    pst_wall_to_utc,
    split_12h,
    to_pst,
    utc_to_pst_parts,
)
from btc_futures.data.store import CandleStore
from btc_futures.live.refresh import refresh_all_data
from btc_futures.trading.live_replay import available_range, prepare_replay


def _auto_refresh(store: CandleStore) -> dict:
    if "data_refreshed" not in st.session_state:
        with st.spinner("Refreshing market & context data to current time..."):
            summary = refresh_all_data(store=store, refresh_context=True)
        st.session_state["data_refreshed"] = summary
    return st.session_state["data_refreshed"]


def _init_replay_state() -> None:
    defaults = {
        "replay_playing": False,
        "replay_session": None,
        "replay_trades": [],
        "replay_opens": [],
        "replay_frames_seen": 0,
        "replay_last_frame": None,
        "replay_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _fmt_trade_times(trades: list[dict]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    tdf = pd.DataFrame(trades).copy()
    for col in ("entry_time", "exit_time", "signal_time"):
        if col in tdf.columns:
            tdf[col] = tdf[col].map(lambda x: format_pst(x) if pd.notna(x) else x)
    return tdf


def _render_monitor(store: CandleStore) -> None:
    candles = store.load_candles()
    forecasts = store.load_advanced_forecasts(limit=50)
    dxy = store.load_dxy()
    fng = store.load_fear_greed()
    events = store.load_econ_events()

    if candles.empty:
        st.warning("No candles available after refresh.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candles", f"{len(candles):,}")
    c2.metric("Latest close", f"{candles.iloc[-1]['close']:,.2f}")
    c3.metric("Latest candle (PST)", format_pst(candles.iloc[-1]["open_time"]))
    c4.metric("Fear&Greed rows", f"{len(fng):,}")

    st.subheader("Price (14 days)")
    st.line_chart(candles.tail(24 * 14).set_index("open_time")["close"])

    st.subheader("Max-profit paper-trading forecast (simulated live orders)")
    st.caption("All fills are simulated on historical/live feeds. No real exchange orders.")
    profit_meta = MODELS_DIR / "profit_best_meta.json"
    scalp_meta = MODELS_DIR / "scalp_best_meta.json"
    if profit_meta.exists():
        try:
            from btc_futures.trading.predict import predict_profit_latest

            result = predict_profit_latest(store=store)
            card = result["card"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Bias", card.bias)
            m2.metric("Conviction", f"{card.conviction:.1f}")
            m3.metric("Pred close 1h", f"{card.pred_close_1h:,.2f}")
            m4.metric("Pred ret %", f"{card.pred_ret_1h_pct:+.3f}")
            st.write(card.format_text())
            st.json(result["meta"].get("test") or result["meta"].get("validation"))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Profit prediction failed: {exc}")
    elif scalp_meta.exists():
        try:
            from btc_futures.scalping.predict import predict_scalp_latest

            result = predict_scalp_latest(store=store)
            card = result["card"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Bias", card.bias)
            m2.metric("Conviction", f"{card.conviction:.1f}")
            m3.metric("Pred close 1h", f"{card.pred_close_1h:,.2f}")
            m4.metric("Pred ret %", f"{card.pred_ret_1h_pct:+.3f}")
            st.write(card.format_text())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scalp prediction failed: {exc}")
    else:
        st.info("Run: python scripts/optimize_profit.py")

    left, right = st.columns(2)
    with left:
        st.subheader("DXY")
        if not dxy.empty:
            st.line_chart(dxy.set_index("date")["close"].tail(180))
    with right:
        st.subheader("Fear & Greed")
        if not fng.empty:
            st.line_chart(fng.set_index("date")["value"].tail(180))

    st.subheader("Upcoming macro events")
    if not events.empty:
        now = pd.Timestamp.utcnow()
        st.dataframe(events[events["event_time"] >= now].head(12), use_container_width=True)

    st.subheader("Recent forecast log")
    if not forecasts.empty:
        st.dataframe(forecasts.head(30), use_container_width=True)


def _render_live_replay(store: CandleStore) -> None:
    _init_replay_state()
    st.subheader("Live candle replay (paper trading)")
    st.caption(
        "All clocks use **Pakistan Standard Time (PST, UTC+5)** in **12-hour AM/PM** format. "
        "Candles advance live; entries/exits paint on the broker chart. No real exchange orders."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        equity = st.number_input(
            "Equity (USD)",
            min_value=10.0,
            max_value=1_000_000.0,
            value=float(INITIAL_CAPITAL_USD),
            step=10.0,
            key="cfg_equity",
        )
    with c2:
        leverage = st.number_input(
            "Leverage (x)",
            min_value=1.0,
            max_value=125.0,
            value=float(LIVE_LEVERAGE),
            step=1.0,
            key="cfg_leverage",
            help="Shared with MT5 demo (same frozen 1h rules: trail, TP/SL, max_hold=1).",
        )
    with c3:
        interval = st.selectbox("Timeframe", list(TIMEFRAMES), index=list(TIMEFRAMES).index("1h"), key="cfg_tf")
    with c4:
        fee_bps = st.number_input("Fee per side (bps)", min_value=0.0, max_value=20.0, value=0.0, step=0.5, key="cfg_fee")

    amin, amax = available_range(store, interval)
    if amin is None or amax is None:
        st.warning(f"No {interval} candles in DB. Run: python scripts/download_multitf.py")
        return

    amin_pst, amax_pst = to_pst(amin), to_pst(amax)
    st.info(
        f"Available {interval} data (**PST**): **{format_pst(amin_pst)}** → **{format_pst(amax_pst)}**"
    )

    # Defaults for period pickers in Pakistan Standard Time
    default_end_date, default_end_time = utc_to_pst_parts(amax)
    start_default_ts = max(amin_pst, amax_pst - timedelta(days=7))
    default_start_date, default_start_time = utc_to_pst_parts(start_default_ts)

    def _time_12h_picker(label: str, default_t, key_prefix: str):
        h0, m0, ap0 = split_12h(default_t)
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            hour12 = st.selectbox(
                f"{label} hour",
                list(range(1, 13)),
                index=h0 - 1,
                key=f"{key_prefix}_h",
            )
        with tc2:
            minute = st.selectbox(
                "Minute",
                list(range(0, 60, 5)),
                index=min(m0 // 5, 11),
                key=f"{key_prefix}_m",
                format_func=lambda x: f"{x:02d}",
            )
        with tc3:
            ampm = st.selectbox("AM/PM", ["AM", "PM"], index=0 if ap0 == "AM" else 1, key=f"{key_prefix}_ap")
        return combine_12h(hour12, minute, ampm)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("**Period start (PST)**")
        start_date = st.date_input("Start date", value=default_start_date, key="cfg_start_d")
        start_time = _time_12h_picker("Start", default_start_time, "cfg_start")
        st.caption(format_pst(pst_wall_to_utc(start_date, start_time)))
    with p2:
        st.markdown("**Period end (PST)**")
        end_date = st.date_input("End date", value=default_end_date, key="cfg_end_d")
        end_time = _time_12h_picker("End", default_end_time, "cfg_end")
        st.caption(format_pst(pst_wall_to_utc(end_date, end_time)))
    with p3:
        speed = st.select_slider(
            "Replay speed",
            options=["Slow", "Normal", "Fast", "Very fast", "Instant burst"],
            value="Fast",
            key="cfg_speed",
        )
        bars_per_tick = {"Slow": 1, "Normal": 1, "Fast": 5, "Very fast": 25, "Instant burst": 100}[speed]
        delay_s = {"Slow": 0.35, "Normal": 0.12, "Fast": 0.05, "Very fast": 0.02, "Instant burst": 0.0}[speed]
        st.caption(f"{bars_per_tick} bar(s)/tick · {delay_s:.2f}s delay")

    # User typed Pakistan wall clock → convert to UTC for the engine
    start_dt = pst_wall_to_utc(start_date, start_time)
    end_dt = pst_wall_to_utc(end_date, end_time)

    b1, b2, b3, b4 = st.columns(4)
    start_clicked = b1.button("Start live replay", type="primary", use_container_width=True)
    pause_clicked = b2.button("Pause", use_container_width=True)
    resume_clicked = b3.button("Resume", use_container_width=True)
    reset_clicked = b4.button("Reset", use_container_width=True)

    if reset_clicked:
        st.session_state.replay_playing = False
        st.session_state.replay_session = None
        st.session_state.replay_trades = []
        st.session_state.replay_opens = []
        st.session_state.replay_frames_seen = 0
        st.session_state.replay_last_frame = None
        st.session_state.replay_error = None
        st.rerun()

    if pause_clicked:
        st.session_state.replay_playing = False

    if resume_clicked and st.session_state.replay_session is not None:
        sess = st.session_state.replay_session
        if not sess.summary().get("done"):
            st.session_state.replay_playing = True

    if start_clicked:
        try:
            with st.spinner("Preparing features & signals for selected period..."):
                session = prepare_replay(
                    store,
                    interval=interval,
                    start=start_dt,
                    end=end_dt,
                    equity_usd=float(equity),
                    leverage=float(leverage),
                    fee_rate=float(fee_bps) / 10_000.0,
                )
            st.session_state.replay_session = session
            st.session_state.replay_trades = []
            st.session_state.replay_opens = []
            st.session_state.replay_frames_seen = 0
            st.session_state.replay_last_frame = None
            st.session_state.replay_error = None
            st.session_state.replay_playing = True
        except Exception as exc:  # noqa: BLE001
            st.session_state.replay_error = str(exc)
            st.session_state.replay_playing = False
            st.session_state.replay_session = None

    if st.session_state.replay_error:
        st.error(st.session_state.replay_error)

    session = st.session_state.replay_session
    if session is None:
        st.info("Configure settings above (times in PST AM/PM), then press **Start live replay**.")
        return

    # Advance while playing
    if st.session_state.replay_playing:
        frames = session.step_n(bars_per_tick)
        for fr in frames:
            st.session_state.replay_frames_seen += 1
            st.session_state.replay_last_frame = fr
            if fr.opened_trades:
                st.session_state.replay_opens = list(fr.opened_trades) + list(st.session_state.replay_opens)
            if fr.new_trades:
                st.session_state.replay_trades = list(fr.new_trades) + list(st.session_state.replay_trades)
            if fr.done:
                st.session_state.replay_playing = False
                break
        if delay_s > 0 and st.session_state.replay_playing:
            time.sleep(delay_s)

    summary = session.summary()
    frame = st.session_state.replay_last_frame

    st.progress(
        min(1.0, float(summary.get("progress") or 0.0)),
        text=f"Period progress · strategy `{session.strategy_name}` · clocks in PST",
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Equity", f"${summary['final_equity_usd']:,.2f}")
    m2.metric("PnL", f"${summary['net_profit_usd']:+,.2f}")
    m3.metric("Trades", summary["n_trades"])
    m4.metric("Win rate", f"{summary['win_rate']*100:.1f}%")
    m5.metric("Leverage", f"{summary['leverage']:.0f}x")
    status = "RUNNING" if st.session_state.replay_playing else ("DONE" if summary.get("done") else "PAUSED")
    m6.metric("Status", status)

    if frame is not None:
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Candle (PST)", format_pst(frame.open_time))
        f2.metric("Close", f"{frame.close:,.2f}")
        f3.metric("Signal", frame.signal)
        f4.metric("Unrealized", f"${frame.unrealized_pnl:+,.2f}")
        if frame.open_position:
            st.success(
                f"OPEN {frame.open_position['side']} @ {frame.open_position['entry_price']:.2f} · "
                f"entry {format_pst(frame.open_position.get('entry_time', frame.open_time))} · "
                f"notional ${frame.open_position['notional_usd']:.2f} · "
                f"margin ${frame.open_position['margin_usd']:.2f}"
            )
        if frame.opened_trades:
            for t in frame.opened_trades:
                st.info(
                    f"OPENED #{t.get('order_id')} {t['side']} @ {t['entry_price']:.2f} · "
                    f"{format_pst(t.get('entry_time'))}"
                )
        if frame.new_trades:
            for t in frame.new_trades:
                tone = st.success if t["net_pnl"] >= 0 else st.error
                tone(
                    f"CLOSED #{t['order_id']} {t['side']} · PnL ${t['net_pnl']:+.2f} · "
                    f"{t['exit_reason']} · {format_pst(t['exit_time'])} · equity ${t['equity_after']:.2f}"
                )

    # ——— Broker-style live TradingView-like chart ———
    st.markdown("### Live broker chart")
    st.caption(
        "Candlesticks · ▲ LONG entry · ▼ SHORT entry · ✕ exit · yellow dashed = open position · "
        "green/red dotted = closed trade path · TP/SL guides when in a trade"
    )
    if session.price_curve:
        ohlc = pd.DataFrame(session.price_curve)
        # Enrich open position with entry_time for chart
        open_pos = None
        if frame and frame.open_position:
            open_pos = dict(frame.open_position)
        fig = build_broker_chart(
            ohlc,
            closed_trades=list(reversed(st.session_state.replay_trades[:80])),
            open_markers=list(st.session_state.replay_opens[:80]),
            open_position=open_pos,
            current_close=frame.close if frame else None,
            title=f"BTCUSDT {session.interval} · Live paper · Pakistan PST 12-hr",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})
    else:
        st.info("Chart appears after the first candle of the replay.")

    st.markdown("**Live trades (newest first, PST)**")
    trades = st.session_state.replay_trades
    if trades:
        tdf = _fmt_trade_times(trades)
        show_cols = [
            c
            for c in [
                "order_id",
                "side",
                "entry_time",
                "exit_time",
                "entry_price",
                "exit_price",
                "notional_usd",
                "net_pnl",
                "exit_reason",
                "equity_after",
            ]
            if c in tdf.columns
        ]
        st.dataframe(tdf[show_cols].head(100), use_container_width=True, height=320)
    else:
        st.caption("No closed trades yet — waiting for signals as candles advance…")

    if summary.get("done"):
        st.balloons()
        st.success(
            f"Period complete. Final equity **${summary['final_equity_usd']:.2f}** "
            f"(PnL **${summary['net_profit_usd']:+.2f}**) over {summary['n_trades']} paper trades."
        )

    if st.session_state.replay_playing:
        st.rerun()


def _render_mt5_demo_bot() -> None:
    """Start/Stop controls for the frozen 1h strategy on an MT5 DEMO account. Does not auto-start."""
    from btc_futures.live.mt5_controller import is_running, read_status, start_bot, stop_bot

    st.subheader("MT5 Demo Bot — frozen 1h paper strategy")
    st.caption(
        "Aligned with Live Replay: frozen 1h strategy, **100×** sizing, trailing SL, "
        "TP/SL, `max_hold_bars=1`. After Start, waits for the **next** closed 1h candle. "
        "**DEMO only.** Does **not** auto-start."
    )
    st.info(
        "MT5 Terminal must stay open and logged into a **demo** account on this Windows PC. "
        "Use **Start / Stop** below, or `scripts/start_mt5_bot_detached.ps1` for a detached worker. "
        "Configure credentials in `.env` (see `.env.example`). **Never** enable real-money trading for this project."
    )

    running = is_running()
    status = read_status()

    c1, c2, c3 = st.columns(3)
    with c1:
        leverage = st.selectbox(
            "Sizing leverage",
            options=["1", "2", "5", "10", "100", "max"],
            index=4,  # default 100 — matches paper trading lab
            key="mt5_lev",
            help="Default 100× matches the paper lab. On $100 equity that sizes ~full equity×100 notional (can wipe the demo quickly).",
        )
    with c2:
        poll = st.number_input("Poll seconds", min_value=5.0, max_value=120.0, value=20.0, step=5.0, key="mt5_poll")
    with c3:
        flatten_on_stop = st.checkbox("Close bot positions on Stop", value=False, key="mt5_flatten")

    b1, b2, b3 = st.columns(3)
    start_clicked = b1.button(
        "Start MT5 bot",
        type="primary",
        width="stretch",
        disabled=running,
        key="mt5_start",
    )
    stop_clicked = b2.button(
        "Stop MT5 bot",
        width="stretch",
        disabled=not running,
        key="mt5_stop",
    )
    refresh_clicked = b3.button("Refresh status", width="stretch", key="mt5_refresh")

    if start_clicked:
        try:
            st.session_state["mt5_last"] = start_bot(
                interval="1h",
                poll_seconds=float(poll),
                live_demo=True,
                leverage=str(leverage),
            )
            st.success(
                title="MT5 bot started",
                body="Demo orders enabled. Waiting for the **next** closed 1h candle before the first trade.",
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Start failed: {exc}")
        st.rerun()

    if stop_clicked:
        try:
            st.session_state["mt5_last"] = stop_bot(flatten=bool(flatten_on_stop))
            st.warning(title="Stop requested", body="Worker will exit on its next poll.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Stop failed: {exc}")
        st.rerun()

    if refresh_clicked:
        st.rerun()

    running = is_running()
    status = read_status()
    st.metric("Bot status", "RUNNING" if running else "STOPPED")
    acct = status.get("account") or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Equity", f"${float(acct.get('equity') or 0):,.2f}" if acct else "—")
    m2.metric("Balance", f"${float(acct.get('balance') or 0):,.2f}" if acct else "—")
    m3.metric("Last signal", str(status.get("last_signal") or "—"))
    m4.metric("Demo?", str(acct.get("is_demo") if acct else "—"))

    st.write(status.get("message") or "")
    with st.expander("Bot status JSON / connection tips", expanded=False):
        st.json(status)
        st.markdown(
            """
**Before Start**
1. MetaTrader 5 is open and logged into your **$100 DEMO** account  
2. Algo Trading is **enabled** in MT5  
3. `.env` has `MT5_LOGIN`, `MT5_SERVER`, `MT5_SYMBOL` (password optional if already logged in)  
4. Symbol is visible in Market Watch  

**Safety:** refuses real-account order sends unless `MT5_ALLOW_REAL=1`.
"""
        )


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="BTC Live Paper Trading", layout="wide")
    st.title("BTCUSDT — Live Paper Trading Lab")
    st.caption(
        "Educational research · Times in Pakistan Standard Time / PST (12-hr AM/PM) · "
        "Paper replay + optional MT5 demo bot (Start required)"
    )

    store = CandleStore(DB_PATH)
    refresh = _auto_refresh(store)
    with st.expander("Data refresh status", expanded=False):
        st.json(refresh)
        if st.button("Refresh data now"):
            st.session_state.pop("data_refreshed", None)
            st.rerun()

    tab_live, tab_mt5, tab_monitor = st.tabs(["Live Replay", "MT5 Demo Bot", "Market Monitor"])
    with tab_live:
        _render_live_replay(store)
    with tab_mt5:
        _render_mt5_demo_bot()
    with tab_monitor:
        _render_monitor(store)


if __name__ == "__main__":
    main()
