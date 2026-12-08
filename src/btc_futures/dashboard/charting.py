"""Broker-style live candlestick chart with trade markers (Plotly)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from btc_futures.dashboard.timefmt import format_pst, to_pst


def build_broker_chart(
    ohlc: pd.DataFrame,
    *,
    closed_trades: list[dict[str, Any]] | None = None,
    open_markers: list[dict[str, Any]] | None = None,
    open_position: dict[str, Any] | None = None,
    current_close: float | None = None,
    title: str = "BTCUSDT · Live paper chart (Pakistan PST)",
    max_bars: int = 180,
) -> go.Figure:
    """
    TradingView-like candle chart:
    - green/red candles
    - LONG entry ▲ / SHORT entry ▼
    - exit markers + entry→exit trade lines
    - open position dashed line to live price
    """
    closed_trades = closed_trades or []
    open_markers = open_markers or []

    if ohlc is None or ohlc.empty:
        fig = go.Figure()
        fig.update_layout(title="Waiting for candles…", template="plotly_dark", height=560)
        return fig

    df = ohlc.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df.tail(max_bars).reset_index(drop=True)
    df["t_pst"] = df["open_time"].map(to_pst)
    df["t_label"] = df["t_pst"].dt.strftime("%b %d %I:%M %p")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.78, 0.22],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["t_pst"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
            increasing_line_color="#26a69a",
            increasing_fillcolor="#26a69a",
            decreasing_line_color="#ef5350",
            decreasing_fillcolor="#ef5350",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    if "equity" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["t_pst"],
                y=df["equity"],
                mode="lines",
                name="Equity",
                line=dict(color="#42a5f5", width=1.5),
            ),
            row=2,
            col=1,
        )

    # Closed trade paths + exit markers
    for t in closed_trades:
        try:
            et = to_pst(t["entry_time"])
            xt = to_pst(t["exit_time"])
            ep = float(t["entry_price"])
            xp = float(t["exit_price"])
            side = str(t.get("side", ""))
            pnl = float(t.get("net_pnl", 0.0))
            color = "#26a69a" if pnl >= 0 else "#ef5350"
            fig.add_trace(
                go.Scatter(
                    x=[et, xt],
                    y=[ep, xp],
                    mode="lines",
                    line=dict(color=color, width=1.5, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            entry_sym = "triangle-up" if side == "LONG" else "triangle-down"
            entry_color = "#00e676" if side == "LONG" else "#ff1744"
            tp = t.get("tp_price", t.get("tp"))
            sl = t.get("sl_price", t.get("sl"))
            trail = t.get("trail_price", t.get("trail"))
            levels = []
            if tp is not None:
                levels.append(f"TP {float(tp):,.2f}")
            if sl is not None:
                levels.append(f"SL {float(sl):,.2f}")
            if trail is not None:
                levels.append(f"trail {float(trail):,.2f}")
            level_txt = ("<br>" + " · ".join(levels)) if levels else ""
            fig.add_trace(
                go.Scatter(
                    x=[et],
                    y=[ep],
                    mode="markers",
                    marker=dict(symbol=entry_sym, size=12, color=entry_color, line=dict(width=1, color="#fff")),
                    name=f"Entry {side}",
                    text=f"ENTRY {side}<br>{format_pst(et)}<br>@ {ep:,.2f}{level_txt}",
                    hoverinfo="text",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[xt],
                    y=[xp],
                    mode="markers",
                    marker=dict(symbol="x", size=11, color=color, line=dict(width=2)),
                    name="Exit",
                    text=(
                        f"EXIT {side}<br>{format_pst(xt)}<br>@ {xp:,.2f}"
                        f"<br>PnL ${pnl:+.2f}<br>{t.get('exit_reason', '')}{level_txt}"
                    ),
                    hoverinfo="text",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
        except Exception:
            continue

    # Open markers that are still live (not yet closed) — dedupe with closed
    closed_ids = {int(t.get("order_id", -1)) for t in closed_trades}
    for m in open_markers:
        oid = int(m.get("order_id", -1))
        if oid in closed_ids:
            continue
        try:
            et = to_pst(m.get("entry_time"))
            ep = float(m["entry_price"])
            side = str(m.get("side", ""))
            entry_sym = "triangle-up" if side == "LONG" else "triangle-down"
            entry_color = "#00e676" if side == "LONG" else "#ff1744"
            tp = m.get("tp_price", m.get("tp"))
            sl = m.get("sl_price", m.get("sl"))
            trail = m.get("trail_price", m.get("trail"))
            levels = []
            if tp is not None:
                levels.append(f"TP {float(tp):,.2f}")
            if sl is not None:
                levels.append(f"SL {float(sl):,.2f}")
            if trail is not None:
                levels.append(f"trail {float(trail):,.2f}")
            level_txt = ("<br>" + " · ".join(levels)) if levels else ""
            fig.add_trace(
                go.Scatter(
                    x=[et],
                    y=[ep],
                    mode="markers",
                    marker=dict(symbol=entry_sym, size=13, color=entry_color, line=dict(width=1, color="#fff")),
                    text=f"OPEN {side}<br>{format_pst(et)}<br>@ {ep:,.2f}{level_txt}",
                    hoverinfo="text",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
        except Exception:
            continue

    # Active open position → dashed line to current price
    if open_position and current_close is not None:
        try:
            et = to_pst(open_position.get("entry_time") or df["open_time"].iloc[-1])
            ep = float(open_position["entry_price"])
            now_t = to_pst(df["open_time"].iloc[-1])
            side = str(open_position.get("side", ""))
            tp = open_position.get("tp_price", open_position.get("tp"))
            sl = open_position.get("sl_price", open_position.get("sl"))
            trail = open_position.get("trail_price", open_position.get("trail"))
            open_levels = f"OPEN {side} @ {ep:,.2f}"
            if tp is not None:
                open_levels += f"<br>TP {float(tp):,.2f}"
            if sl is not None:
                open_levels += f"<br>SL {float(sl):,.2f}"
            if trail is not None:
                open_levels += f"<br>trail {float(trail):,.2f}"
            fig.add_trace(
                go.Scatter(
                    x=[et, now_t],
                    y=[ep, float(current_close)],
                    mode="lines+markers",
                    line=dict(color="#ffca28", width=2, dash="dash"),
                    marker=dict(size=6, color="#ffca28"),
                    name=f"Open {side}",
                    text=[
                        open_levels,
                        f"Mark {float(current_close):,.2f}",
                    ],
                    hoverinfo="text",
                ),
                row=1,
                col=1,
            )
            # TP / SL guide lines
            tp_line = open_position.get("tp", open_position.get("tp_price"))
            sl_line = open_position.get("sl", open_position.get("sl_price"))
            if tp_line is not None:
                fig.add_hline(
                    y=float(tp_line),
                    line=dict(color="#26a69a", width=1, dash="dot"),
                    row=1,
                    col=1,
                    annotation_text="TP",
                    annotation_position="right",
                )
            if sl_line is not None:
                fig.add_hline(
                    y=float(sl_line),
                    line=dict(color="#ef5350", width=1, dash="dot"),
                    row=1,
                    col=1,
                    annotation_text="SL",
                    annotation_position="right",
                )
        except Exception:
            pass

    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16)),
        template="plotly_dark",
        height=620,
        margin=dict(l=48, r=24, t=56, b=40),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor="#0f1115",
        plot_bgcolor="#0f1115",
        uirevision="broker-live-chart",
    )
    fig.update_xaxes(
        title_text="Time (Pakistan PST)",
        tickformat="%-I:%M %p<br>%b %d" if False else "%b %d %I:%M %p",
        gridcolor="#1e222d",
        row=2,
        col=1,
    )
    fig.update_xaxes(gridcolor="#1e222d", row=1, col=1)
    fig.update_yaxes(title_text="Price", gridcolor="#1e222d", row=1, col=1)
    fig.update_yaxes(title_text="Equity $", gridcolor="#1e222d", row=2, col=1)
    return fig
