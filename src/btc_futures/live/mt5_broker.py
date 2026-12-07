"""
MetaTrader 5 broker adapter for demo (and optional real) accounts.

Requires the MetaTrader 5 terminal installed on Windows and the `MetaTrader5`
Python package. Credentials come from environment variables / `.env`.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover
    mt5 = None  # type: ignore


def _parse_leverage(raw: str) -> float:
    s = (raw or "").strip().lower()
    if s in {"max", "account", "full", "0", "-1"}:
        return 0.0  # 0 => use account max at sizing time
    return max(1.0, float(s))


@dataclass
class MT5Config:
    login: int | None = None
    password: str | None = None
    server: str | None = None
    path: str | None = None
    symbol: str = "BTCUSD"
    magic: int = 260412
    deviation: int = 30
    enable_trading: bool = False
    allow_real: bool = False
    dry_run: bool = True
    leverage: float = 0.0  # 0 / max => account leverage
    risk_fraction: float = 1.0
    margin_budget: float = 0.05
    min_equity_usd: float = 20.0
    comment: str = "btc_futures_demo"

    @classmethod
    def from_env(cls) -> "MT5Config":
        from btc_futures.config import (
            LIVE_LEVERAGE,
            LIVE_MARGIN_BUDGET,
            LIVE_MIN_EQUITY_USD,
            LIVE_RISK_FRACTION,
        )

        def _flag(name: str, default: str = "0") -> bool:
            return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}

        login_raw = os.getenv("MT5_LOGIN", "").strip()
        login = int(login_raw) if login_raw.isdigit() else None
        live = _flag("MT5_LIVE")
        enable = _flag("MT5_ENABLE_TRADING")
        return cls(
            login=login,
            password=os.getenv("MT5_PASSWORD") or None,
            server=os.getenv("MT5_SERVER") or None,
            path=os.getenv("MT5_PATH") or None,
            symbol=os.getenv("MT5_SYMBOL", "BTCUSD").strip() or "BTCUSD",
            magic=int(os.getenv("MT5_MAGIC", "260412")),
            deviation=int(os.getenv("MT5_DEVIATION", "30")),
            enable_trading=enable,
            allow_real=_flag("MT5_ALLOW_REAL"),
            dry_run=not (live and enable),
            leverage=_parse_leverage(os.getenv("MT5_LEVERAGE", str(LIVE_LEVERAGE))),
            risk_fraction=float(os.getenv("MT5_RISK_FRACTION", str(LIVE_RISK_FRACTION))),
            margin_budget=float(os.getenv("MT5_MARGIN_BUDGET", str(LIVE_MARGIN_BUDGET))),
            min_equity_usd=float(os.getenv("MT5_MIN_EQUITY", str(LIVE_MIN_EQUITY_USD))),
            comment=os.getenv("MT5_COMMENT", "btc_futures_demo"),
        )


class MT5Broker:
    def __init__(self, cfg: MT5Config | None = None) -> None:
        if mt5 is None:
            raise ImportError("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        self.cfg = cfg or MT5Config.from_env()
        self._connected = False

    def connect(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.cfg.path:
            kwargs["path"] = self.cfg.path
        # Only pass login triple when password is set; otherwise attach to the
        # already-open MT5 terminal session (typical for local demo use).
        have_creds = bool(self.cfg.password) and self.cfg.login is not None and bool(self.cfg.server)
        if have_creds:
            kwargs["login"] = self.cfg.login
            kwargs["password"] = self.cfg.password
            kwargs["server"] = self.cfg.server

        ok = mt5.initialize(**kwargs) if kwargs else mt5.initialize()
        if not ok:
            err = mt5.last_error()
            raise RuntimeError(f"MT5 initialize failed: {err}")

        if have_creds:
            if not mt5.login(self.cfg.login, password=self.cfg.password, server=self.cfg.server):
                err = mt5.last_error()
                mt5.shutdown()
                raise RuntimeError(f"MT5 login failed: {err}")

        self._connected = True
        info = self.account_info()
        # Soft check: warn if terminal account differs from MT5_LOGIN in .env
        if self.cfg.login is not None and int(info.get("login") or 0) != int(self.cfg.login):
            logger.warning(
                "MT5 terminal login=%s differs from MT5_LOGIN=%s — using the terminal session.",
                info.get("login"),
                self.cfg.login,
            )
        self._assert_account_allowed(info)
        if not mt5.symbol_select(self.cfg.symbol, True):
            self.shutdown()
            raise RuntimeError(
                f"Symbol {self.cfg.symbol} not found/selected in Market Watch. "
                "Set MT5_SYMBOL to your broker's BTC symbol (e.g. BTCUSD, BTCUSDm)."
            )
        logger.info(
            "MT5 connected login=%s server=%s balance=%.2f demo=%s dry_run=%s symbol=%s",
            info.get("login"),
            info.get("server"),
            info.get("balance"),
            info.get("is_demo"),
            self.cfg.dry_run,
            self.cfg.symbol,
        )
        return info

    def shutdown(self) -> None:
        if self._connected:
            mt5.shutdown()
            self._connected = False

    def _assert_account_allowed(self, info: dict[str, Any]) -> None:
        if info.get("is_demo"):
            return
        if self.cfg.dry_run or not self.cfg.enable_trading:
            logger.warning(
                "Attached to a REAL account (login=%s). Dry-run only — orders blocked. "
                "Switch to a DEMO account before enabling MT5_LIVE.",
                info.get("login"),
            )
            return
        if self.cfg.allow_real:
            logger.warning("REAL account trading explicitly allowed (MT5_ALLOW_REAL=1)")
            return
        self.shutdown()
        raise RuntimeError(
            "Connected account is NOT a demo account. For safety this bot refuses "
            "real-account order sends unless MT5_ALLOW_REAL=1. Create an MT5 demo "
            "with ~$100 and retry."
        )

    def account_info(self) -> dict[str, Any]:
        ai = mt5.account_info()
        if ai is None:
            raise RuntimeError(f"account_info failed: {mt5.last_error()}")
        trade_mode = int(ai.trade_mode)
        # ACCOUNT_TRADE_MODE_DEMO = 0 on most builds; also treat trial servers as demo
        is_demo = trade_mode == 0 or "demo" in str(ai.server).lower() or "trial" in str(ai.server).lower()
        return {
            "login": int(ai.login),
            "server": str(ai.server),
            "name": str(ai.name),
            "balance": float(ai.balance),
            "equity": float(ai.equity),
            "margin": float(ai.margin),
            "margin_free": float(ai.margin_free),
            "currency": str(ai.currency),
            "leverage": int(ai.leverage),
            "trade_mode": trade_mode,
            "is_demo": bool(is_demo),
            "company": str(ai.company),
        }

    def symbol_info(self) -> dict[str, Any]:
        si = mt5.symbol_info(self.cfg.symbol)
        if si is None:
            raise RuntimeError(f"symbol_info({self.cfg.symbol}) failed: {mt5.last_error()}")
        tick = mt5.symbol_info_tick(self.cfg.symbol)
        return {
            "name": si.name,
            "digits": si.digits,
            "point": float(si.point),
            "trade_contract_size": float(si.trade_contract_size),
            "volume_min": float(si.volume_min),
            "volume_max": float(si.volume_max),
            "volume_step": float(si.volume_step),
            "bid": float(tick.bid) if tick else 0.0,
            "ask": float(tick.ask) if tick else 0.0,
        }

    def positions(self) -> list[dict[str, Any]]:
        pos = mt5.positions_get(symbol=self.cfg.symbol) or []
        out: list[dict[str, Any]] = []
        for p in pos:
            if int(p.magic) != int(self.cfg.magic):
                continue
            out.append(
                {
                    "ticket": int(p.ticket),
                    "side": "LONG" if p.type == mt5.POSITION_TYPE_BUY else "SHORT",
                    "volume": float(p.volume),
                    "price_open": float(p.price_open),
                    "sl": float(p.sl),
                    "tp": float(p.tp),
                    "profit": float(p.profit),
                    "magic": int(p.magic),
                    "comment": str(p.comment),
                }
            )
        return out

    def modify_sltp(
        self,
        ticket: int,
        *,
        sl: float | None = None,
        tp: float | None = None,
    ) -> dict[str, Any]:
        """Update SL/TP on an open position (used for trailing stop parity with paper)."""
        pos_list = mt5.positions_get(ticket=ticket)
        if not pos_list:
            return {"ok": False, "error": f"position {ticket} not found"}
        p = pos_list[0]
        sl_v = float(p.sl) if sl is None else float(sl)
        tp_v = float(p.tp) if tp is None else float(tp)
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": self.cfg.symbol,
            "position": int(ticket),
            "sl": sl_v,
            "tp": tp_v,
            "magic": int(self.cfg.magic),
            "comment": f"{self.cfg.comment}|trail",
        }
        return self._send(request, action="modify_sltp")

    def _normalize_volume(self, volume: float) -> float:
        si = mt5.symbol_info(self.cfg.symbol)
        step = float(si.volume_step) if si else 0.01
        vmin = float(si.volume_min) if si else 0.01
        vmax = float(si.volume_max) if si else volume
        steps = int(volume / step) if step > 0 else 0
        vol = max(vmin, min(vmax, steps * step))
        # Round to step decimals
        text = f"{step:.10f}".rstrip("0")
        decimals = max(0, len(text) - text.find(".") - 1) if "." in text else 0
        return float(f"{vol:.{decimals}f}")

    def effective_leverage(self) -> float:
        """Sizing leverage: account max when cfg.leverage <= 0."""
        ai = self.account_info()
        acct = float(ai.get("leverage") or 1.0)
        if self.cfg.leverage <= 0:
            return max(1.0, acct)
        return max(1.0, min(float(self.cfg.leverage), acct))

    def volume_for_equity(self, equity: float | None = None, price: float | None = None) -> float:
        """
        Size from a margin budget, then apply account leverage.

        margin = equity * margin_budget * risk_fraction
        notional = margin * leverage
        volume ≈ notional / (price * contract_size)
        """
        ai = self.account_info()
        si = self.symbol_info()
        eq = float(equity if equity is not None else ai["equity"])
        if eq < self.cfg.min_equity_usd:
            return 0.0
        px = float(price if price is not None else (si["ask"] or si["bid"]))
        if px <= 0:
            raise RuntimeError("No price for volume sizing")
        lev = self.effective_leverage()
        budget = max(0.001, min(1.0, float(self.cfg.margin_budget)))
        risk = max(0.01, min(1.0, float(self.cfg.risk_fraction)))
        margin = eq * budget * risk
        notional = margin * lev
        contract = float(si.get("trade_contract_size") or 1.0)
        raw = notional / (px * contract) if contract > 0 else 0.0
        return self._normalize_volume(raw)

    def _filling_mode(self) -> int:
        si = mt5.symbol_info(self.cfg.symbol)
        filling = int(si.filling_mode) if si else 0
        # Prefer IOC then FOK then RETURN
        if filling & 2:
            return mt5.ORDER_FILLING_IOC
        if filling & 1:
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    def close_all(self) -> list[dict[str, Any]]:
        results = []
        for p in self.positions():
            results.append(self.close_position(p["ticket"]))
        return results

    def close_position(self, ticket: int) -> dict[str, Any]:
        pos_list = mt5.positions_get(ticket=ticket)
        if not pos_list:
            return {"ok": False, "error": f"position {ticket} not found"}
        p = pos_list[0]
        tick = mt5.symbol_info_tick(self.cfg.symbol)
        if p.type == mt5.POSITION_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.cfg.symbol,
            "volume": float(p.volume),
            "type": order_type,
            "position": int(ticket),
            "price": float(price),
            "deviation": int(self.cfg.deviation),
            "magic": int(self.cfg.magic),
            "comment": f"{self.cfg.comment}|close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(),
        }
        return self._send(request, action="close")

    def open_market(
        self,
        side: str,
        volume: float | None = None,
        sl: float | None = None,
        tp: float | None = None,
    ) -> dict[str, Any]:
        side = side.upper()
        if side not in ("LONG", "SHORT"):
            raise ValueError("side must be LONG or SHORT")
        ai = self.account_info()
        eq = float(ai.get("equity") or 0.0)
        if eq < self.cfg.min_equity_usd:
            return {
                "ok": False,
                "action": f"open_{side}",
                "error": f"Equity {eq} below min {self.cfg.min_equity_usd}",
            }
        tick = mt5.symbol_info_tick(self.cfg.symbol)
        if tick is None:
            raise RuntimeError(f"No tick for {self.cfg.symbol}: {mt5.last_error()}")
        if side == "LONG":
            order_type = mt5.ORDER_TYPE_BUY
            price = float(tick.ask)
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = float(tick.bid)
        vol = self._normalize_volume(volume if volume is not None else self.volume_for_equity(price=price))
        if vol <= 0:
            return {"ok": False, "action": f"open_{side}", "error": "Computed volume is 0"}

        si = self.symbol_info()
        point = float(si["point"] or 0.01)
        pad = max(point * 1.4, price * 0.0005)
        sl_v = float(sl) if sl is not None else 0.0
        tp_v = float(tp) if tp is not None else 0.0
        # Soft guard: ensure SL/TP are on the correct side of price
        if sl_v:
            if side == "LONG" and sl_v >= price:
                sl_v = price - pad
            if side == "SHORT" and sl_v <= price:
                sl_v = price + pad
        if tp_v:
            if side == "LONG" and tp_v <= price:
                tp_v = price + pad
            if side == "SHORT" and tp_v >= price:
                tp_v = price - pad

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.cfg.symbol,
            "volume": float(vol),
            "type": order_type,
            "price": price,
            "sl": sl_v,
            "tp": tp_v,
            "deviation": int(self.cfg.deviation),
            "magic": int(self.cfg.magic),
            "comment": f"{self.cfg.comment}|{side}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(),
        }
        return self._send(request, action=f"open_{side}")

    def sync_side(
        self,
        side: str,
        volume: float | None = None,
        sl: float | None = None,
        tp: float | None = None,
        *,
        force_reopen: bool = False,
    ) -> dict[str, Any]:
        """
        Align bot positions to desired side:
        FLAT → close all; LONG/SHORT → close opposite then open if flat.

        force_reopen=True closes same-side positions and opens fresh (bar time-stop /
        max_hold_bars=1 parity with paper).
        """
        side = side.upper()
        if side in ("FLAT", "NO_TRADE", ""):
            closed = self.close_all()
            return {"action": "flatten", "closed": closed, "opened": None}

        existing = self.positions()
        same = [p for p in existing if p["side"] == side]
        other = [p for p in existing if p["side"] != side]
        closed = [self.close_position(p["ticket"]) for p in other]
        if same and not force_reopen:
            return {"action": "hold", "closed": closed, "opened": None, "position": same[0]}
        if same and force_reopen:
            closed.extend(self.close_position(p["ticket"]) for p in same)
        opened = self.open_market(side, volume=volume, sl=sl, tp=tp)
        return {
            "action": "reopen" if force_reopen and same else "open",
            "closed": closed,
            "opened": opened,
        }

    def _send(self, request: dict[str, Any], action: str) -> dict[str, Any]:
        stamp = datetime.now(timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "ok": True,
            "action": action,
            "dry_run": bool(self.cfg.dry_run),
            "request": request,
            "timestamp": stamp,
        }
        if self.cfg.dry_run:
            payload["simulated"] = True
            payload["message"] = (
                "DRY RUN — order not sent. Set MT5_LIVE=1 and MT5_ENABLE_TRADING=1 on a DEMO account."
            )
            logger.info("MT5 dry-run %s %s", action, request.get("symbol"))
            return payload

        ai = mt5.account_info()
        is_demo = False
        if ai is not None:
            is_demo = int(ai.trade_mode) == 0 or "demo" in str(ai.server).lower() or "trial" in str(ai.server).lower()
        if not is_demo and not self.cfg.allow_real:
            payload["ok"] = False
            payload["error"] = "Refusing to send order on REAL account (set MT5_ALLOW_REAL=1 to override)."
            logger.error(payload["error"])
            return payload
        if not self.cfg.enable_trading:
            payload["ok"] = False
            payload["error"] = "enable_trading is False"
            return payload

        result = mt5.order_send(request)
        if result is None:
            err = str(mt5.last_error())
            payload["ok"] = False
            payload["error"] = f"MT5 order_send None: {err}"
            logger.error(payload["error"])
            return payload

        payload.update(
            {
                "retcode": int(result.retcode),
                "deal": int(result.deal),
                "order": int(result.order),
                "volume": float(result.volume),
                "price": float(result.price),
                "comment": str(result.comment),
            }
        )
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            payload["ok"] = False
            payload["error"] = f"retcode={result.retcode} comment={result.comment}"
            logger.error("MT5 order failed: %s", payload["error"])
        else:
            logger.info("MT5 order OK action=%s deal=%s price=%s", action, result.deal, result.price)
        return payload
