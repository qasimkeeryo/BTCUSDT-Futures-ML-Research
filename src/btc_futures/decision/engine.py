"""Fuse direction, ICT, macro, DXY, and psychology into a numeric forecast card."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from btc_futures.config import DEFAULT_LONG_THRESHOLD, DEFAULT_SHORT_THRESHOLD


@dataclass
class ForecastCard:
    bias: str
    conviction: float
    prob_up: float
    last_close: float
    pred_close_1h: float
    pred_high_1h: float
    pred_low_1h: float
    pred_ret_1h_pct: float
    pred_close_4h: float | None = None
    pred_close_24h: float | None = None
    invalidation: float | None = None
    risk_notes: str = ""
    ict_context: str = ""
    components: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            "=== BTCUSDT Advanced Forecast Card ===",
            f"bias: {self.bias}",
            f"conviction: {self.conviction:.1f}/100",
            f"prob_up: {self.prob_up:.4f}",
            f"last_close: {self.last_close:,.2f}",
            f"pred_close_1h: {self.pred_close_1h:,.2f}",
            f"pred_high_1h: {self.pred_high_1h:,.2f}",
            f"pred_low_1h: {self.pred_low_1h:,.2f}",
            f"pred_ret_1h_pct: {self.pred_ret_1h_pct:+.3f}%",
        ]
        if self.pred_close_4h is not None:
            lines.append(f"pred_close_4h: {self.pred_close_4h:,.2f}")
        if self.pred_close_24h is not None:
            lines.append(f"pred_close_24h: {self.pred_close_24h:,.2f}")
        if self.invalidation is not None:
            lines.append(f"invalidation: {self.invalidation:,.2f}")
        lines.append(f"risk_notes: {self.risk_notes}")
        lines.append(f"ict_context: {self.ict_context}")
        lines.append("Educational research only. Not financial advice.")
        return "\n".join(lines)


class DecisionEngine:
    def __init__(
        self,
        long_threshold: float = DEFAULT_LONG_THRESHOLD,
        short_threshold: float = DEFAULT_SHORT_THRESHOLD,
        macro_block_threshold: float = 1.5,
    ) -> None:
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        self.macro_block_threshold = macro_block_threshold

    def build_card(
        self,
        row: pd.Series,
        prob_up: float,
        price_preds: dict[str, float],
    ) -> ForecastCard:
        last_close = float(row["close"])
        pred_ret = float(price_preds.get("pred_ret_1h", 0.0))
        pred_close = float(price_preds.get("pred_close_1h", last_close * (1 + pred_ret)))
        pred_high = float(price_preds.get("pred_high_1h", max(last_close, pred_close) * 1.001))
        pred_low = float(price_preds.get("pred_low_1h", min(last_close, pred_close) * 0.999))
        if pred_high < pred_low:
            pred_high, pred_low = pred_low, pred_high
        pred_high = max(pred_high, pred_close, last_close * 0.999)
        pred_low = min(pred_low, pred_close, last_close * 1.001)

        pred_close_4h = price_preds.get("pred_close_4h")
        pred_close_24h = price_preds.get("pred_close_24h")
        if pred_close_4h is None and "pred_ret_4h" in price_preds:
            pred_close_4h = last_close * (1 + float(price_preds["pred_ret_4h"]))
        if pred_close_24h is None and "pred_ret_24h" in price_preds:
            pred_close_24h = last_close * (1 + float(price_preds["pred_ret_24h"]))

        # ICT alignment score (-1..+1)
        ict_score = 0.0
        ict_score += 0.25 * float(row.get("liq_sweep_low", 0) or 0)
        ict_score -= 0.25 * float(row.get("liq_sweep_high", 0) or 0)
        ict_score += 0.2 * float(row.get("bos_up", 0) or 0)
        ict_score -= 0.2 * float(row.get("bos_down", 0) or 0)
        ict_score += 0.15 * float(row.get("choch_up", 0) or 0)
        ict_score -= 0.15 * float(row.get("choch_down", 0) or 0)
        ict_score += 0.15 * float(row.get("displacement_up", 0) or 0)
        ict_score -= 0.15 * float(row.get("displacement_down", 0) or 0)
        # Prefer longs in discount, shorts in premium
        pd_pos = float(row.get("premium_discount", 0) or 0)
        ict_score += -0.2 * pd_pos  # discount (neg) supports long
        ict_score = float(np.clip(ict_score, -1, 1))

        # DXY: rising DXY often headwind for BTC
        dxy_ret = float(row.get("dxy_ret_1d", 0) or 0)
        dxy_score = float(np.clip(-dxy_ret * 50, -1, 1))  # rising DXY -> negative for BTC

        psych = float(row.get("psych_risk_on", 0) or 0)
        # Extreme fear can be contrarian bullish; extreme greed caution
        fg = row.get("fear_greed")
        psych_adj = psych
        if fg is not None and not (isinstance(fg, float) and np.isnan(fg)):
            fg_v = float(fg)
            if fg_v <= 25:
                psych_adj += 0.25
            elif fg_v >= 75:
                psych_adj -= 0.25
        psych_adj = float(np.clip(psych_adj, -1, 1))

        macro_risk = float(row.get("macro_risk_score", 0) or 0)

        # Blend probability with context
        context_edge = 0.15 * ict_score + 0.10 * dxy_score + 0.10 * psych_adj
        adj_prob = float(np.clip(prob_up + context_edge * 0.15, 0.01, 0.99))

        bias = "NO_TRADE"
        if adj_prob >= self.long_threshold and pred_ret > 0:
            bias = "LONG"
        elif adj_prob <= self.short_threshold and pred_ret < 0:
            bias = "SHORT"

        # Widen NO_TRADE near major macro events
        if macro_risk >= self.macro_block_threshold:
            bias = "NO_TRADE"

        # Conviction 0–100
        conf = abs(adj_prob - 0.5) * 200  # 0..100 from probability distance
        conf += abs(ict_score) * 15
        conf += max(0, 10 - macro_risk * 5)
        if bias == "NO_TRADE":
            conf *= 0.5
        conviction = float(np.clip(conf, 0, 100))

        # Invalidation: opposing swing / OB
        invalidation = None
        if bias == "LONG":
            inv = row.get("swing_low")
            if inv is not None and not (isinstance(inv, float) and np.isnan(inv)):
                invalidation = float(inv)
        elif bias == "SHORT":
            inv = row.get("swing_high")
            if inv is not None and not (isinstance(inv, float) and np.isnan(inv)):
                invalidation = float(inv)

        risk_bits = []
        for etype, label in (("nfp", "NFP"), ("cpi", "CPI"), ("ppi", "PPI"), ("fomc", "FOMC")):
            ht = row.get(f"hours_to_{etype}")
            if ht is not None and not (isinstance(ht, float) and np.isnan(ht)) and 0 <= float(ht) <= 48:
                risk_bits.append(f"{label} in {float(ht):.0f}h")
        if dxy_ret > 0.002:
            risk_bits.append("DXY rising")
        elif dxy_ret < -0.002:
            risk_bits.append("DXY falling")
        if fg is not None and not (isinstance(fg, float) and np.isnan(fg)):
            risk_bits.append(f"Fear&Greed={float(fg):.0f}")
        if macro_risk >= self.macro_block_threshold:
            risk_bits.append("macro window: NO_TRADE forced")
        risk_notes = "; ".join(risk_bits) if risk_bits else "none"

        ict_context = (
            f"sweep_low={int(float(row.get('liq_sweep_low', 0) or 0))}, "
            f"sweep_high={int(float(row.get('liq_sweep_high', 0) or 0))}, "
            f"bos_up={int(float(row.get('bos_up', 0) or 0))}, "
            f"bos_down={int(float(row.get('bos_down', 0) or 0))}, "
            f"bull_ob_dist_atr={float(row.get('bullish_ob_dist_atr', np.nan) or np.nan):.2f}, "
            f"fvg_bull={int(float(row.get('fvg_bull_active', 0) or 0))}, "
            f"premium_discount={float(row.get('premium_discount', 0) or 0):.2f}"
        )

        return ForecastCard(
            bias=bias,
            conviction=conviction,
            prob_up=float(adj_prob),
            last_close=last_close,
            pred_close_1h=float(pred_close),
            pred_high_1h=float(pred_high),
            pred_low_1h=float(pred_low),
            pred_ret_1h_pct=float(pred_ret * 100),
            pred_close_4h=float(pred_close_4h) if pred_close_4h is not None else None,
            pred_close_24h=float(pred_close_24h) if pred_close_24h is not None else None,
            invalidation=invalidation,
            risk_notes=risk_notes,
            ict_context=ict_context,
            components={
                "raw_prob_up": float(prob_up),
                "ict_score": ict_score,
                "dxy_score": dxy_score,
                "psych_adj": psych_adj,
                "macro_risk": macro_risk,
                "context_edge": context_edge,
            },
        )
