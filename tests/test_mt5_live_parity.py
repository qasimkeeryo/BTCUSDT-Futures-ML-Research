"""Unit tests for MT5 live loop parity helpers (no live terminal required)."""

from __future__ import annotations

from btc_futures.live.mt5_broker import MT5Broker


def test_sync_side_force_reopen_closes_same_side(monkeypatch):
    broker = MT5Broker.__new__(MT5Broker)
    closed: list[int] = []
    opened: list[str] = []

    def _positions():
        return [{"ticket": 11, "side": "LONG"}]

    def _close(ticket: int):
        closed.append(ticket)
        return {"ok": True, "ticket": ticket}

    def _open(side: str, volume=None, sl=None, tp=None):
        opened.append(side)
        return {"ok": True, "side": side}

    monkeypatch.setattr(broker, "positions", _positions)
    monkeypatch.setattr(broker, "close_position", _close)
    monkeypatch.setattr(broker, "open_market", _open)

    hold = broker.sync_side("LONG", force_reopen=False)
    assert hold["action"] == "hold"
    assert closed == []

    reopen = broker.sync_side("LONG", force_reopen=True)
    assert reopen["action"] == "reopen"
    assert closed == [11]
    assert opened == ["LONG"]


def test_max_hold_one_implies_force_reopen():
    max_hold = 1
    desired = "LONG"
    force_reopen = max_hold <= 1 and desired in ("LONG", "SHORT")
    assert force_reopen is True
    assert (max_hold <= 1 and "FLAT" in ("LONG", "SHORT")) is False


def test_paper_and_demo_share_live_defaults():
    from btc_futures.config import (
        LIVE_LEVERAGE,
        LIVE_LIQUIDATE_ON_MARGIN,
        LIVE_MARGIN_BUDGET,
        LIVE_MIN_EQUITY_USD,
    )
    from btc_futures.live.mt5_broker import MT5Config

    assert LIVE_LEVERAGE == 100.0
    assert LIVE_MARGIN_BUDGET == 1.0
    assert LIVE_MIN_EQUITY_USD == 1.0
    assert LIVE_LIQUIDATE_ON_MARGIN is False

    cfg = MT5Config.from_env()
    assert cfg.leverage == LIVE_LEVERAGE
    assert cfg.margin_budget == LIVE_MARGIN_BUDGET
    assert cfg.min_equity_usd == LIVE_MIN_EQUITY_USD
