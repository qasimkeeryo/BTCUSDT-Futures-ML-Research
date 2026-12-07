"""Candle validation: OHLC consistency, non-negative volumes, gap detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    n_rows_in: int = 0
    n_rows_out: int = 0
    n_duplicates_removed: int = 0
    n_ohlc_violations: int = 0
    n_negative_volume: int = 0
    n_null_prices: int = 0
    missing_hours: list[pd.Timestamp] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_rows_in": self.n_rows_in,
            "n_rows_out": self.n_rows_out,
            "n_duplicates_removed": self.n_duplicates_removed,
            "n_ohlc_violations": self.n_ohlc_violations,
            "n_negative_volume": self.n_negative_volume,
            "n_null_prices": self.n_null_prices,
            "n_missing_hours": len(self.missing_hours),
            "missing_hours_sample": [str(t) for t in self.missing_hours[:20]],
            "notes": self.notes,
        }


def validate_candles(df: pd.DataFrame, drop_invalid: bool = True) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate and optionally drop inconsistent rows. Does not interpolate missing prices."""
    report = ValidationReport(n_rows_in=len(df))
    if df.empty:
        report.notes.append("Empty input frame")
        return df.copy(), report

    out = df.copy()
    if "open_time" not in out.columns:
        raise ValueError("DataFrame must contain open_time")

    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)
    out = out.sort_values("open_time")
    before = len(out)
    out = out.drop_duplicates(subset=["open_time"], keep="last")
    report.n_duplicates_removed = before - len(out)

    price_cols = ["open", "high", "low", "close"]
    null_mask = out[price_cols].isna().any(axis=1)
    report.n_null_prices = int(null_mask.sum())

    ohlc_ok = (
        (out["high"] >= out[["open", "close", "low"]].max(axis=1))
        & (out["low"] <= out[["open", "close", "high"]].min(axis=1))
        & (out["high"] >= out["low"])
    )
    report.n_ohlc_violations = int((~ohlc_ok).sum())

    vol_cols = [c for c in ["volume", "quote_volume", "taker_buy_base", "taker_buy_quote"] if c in out.columns]
    neg_vol = (out[vol_cols] < 0).any(axis=1) if vol_cols else pd.Series(False, index=out.index)
    report.n_negative_volume = int(neg_vol.sum())

    invalid = null_mask | (~ohlc_ok) | neg_vol
    if drop_invalid and invalid.any():
        report.notes.append(f"Dropped {int(invalid.sum())} invalid rows")
        out = out.loc[~invalid].copy()

    # Gap detection on inferred bar grid (skip if too many bars to avoid huge lists)
    if len(out) >= 2:
        interval = str(out["interval"].iloc[0]) if "interval" in out.columns else "1h"
        freq_map = {
            "1m": "min",
            "5m": "5min",
            "15m": "15min",
            "30m": "30min",
            "1h": "h",
            "4h": "4h",
        }
        freq = freq_map.get(interval, "h")
        span = out["open_time"].max() - out["open_time"].min()
        # Only enumerate gaps when the expected grid is manageable
        if span <= pd.Timedelta(days=120) or interval in ("1h", "4h", "30m"):
            full_range = pd.date_range(out["open_time"].min(), out["open_time"].max(), freq=freq, tz="UTC")
            present = set(out["open_time"])
            missing = [t for t in full_range if t not in present]
            report.missing_hours = missing[:5000]
            if missing:
                report.notes.append(
                    f"Found {len(missing)} missing {interval} candles; prices were NOT interpolated"
                )
        else:
            report.notes.append(f"Skipped full gap scan for large {interval} span")

    report.n_rows_out = len(out)
    logger.info("Validation: %s -> %s rows; %s missing hours", report.n_rows_in, report.n_rows_out, len(report.missing_hours))
    return out.reset_index(drop=True), report
