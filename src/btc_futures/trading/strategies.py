"""Signal generators for profit-max search (ML + rule-based + hybrids)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def signals_from_ml(
    probs: np.ndarray,
    long_th: float,
    short_th: float,
    min_edge: float = 0.0,
) -> np.ndarray:
    out = np.full(len(probs), "NO_TRADE", dtype=object)
    edge = np.abs(probs - 0.5) >= min_edge
    out[(probs >= long_th) & edge] = "LONG"
    out[(probs <= short_th) & edge] = "SHORT"
    return out


def signals_momentum(df: pd.DataFrame, lookback: int = 3, thresh: float = 0.001) -> np.ndarray:
    ret = df["close"].pct_change(lookback)
    out = np.full(len(df), "NO_TRADE", dtype=object)
    out[ret > thresh] = "LONG"
    out[ret < -thresh] = "SHORT"
    return out


def signals_mean_reversion(df: pd.DataFrame, rsi_low: float = 30, rsi_high: float = 70) -> np.ndarray:
    rsi = df["rsi_14"] if "rsi_14" in df.columns else pd.Series(np.nan, index=df.index)
    out = np.full(len(df), "NO_TRADE", dtype=object)
    out[rsi <= rsi_low] = "LONG"
    out[rsi >= rsi_high] = "SHORT"
    return out


def signals_ict(df: pd.DataFrame, mode: str = "sweep") -> np.ndarray:
    out = np.full(len(df), "NO_TRADE", dtype=object)
    if mode == "sweep":
        out[df.get("liq_sweep_low", 0).fillna(0).to_numpy() > 0] = "LONG"
        out[df.get("liq_sweep_high", 0).fillna(0).to_numpy() > 0] = "SHORT"
    elif mode == "bos":
        out[df.get("bos_up", 0).fillna(0).to_numpy() > 0] = "LONG"
        out[df.get("bos_down", 0).fillna(0).to_numpy() > 0] = "SHORT"
    elif mode == "fvg":
        out[df.get("fvg_bull_active", 0).fillna(0).to_numpy() > 0] = "LONG"
        out[df.get("fvg_bear_active", 0).fillna(0).to_numpy() > 0] = "SHORT"
    elif mode == "confluence":
        long_score = (
            df.get("liq_sweep_low", 0).fillna(0)
            + df.get("bos_up", 0).fillna(0)
            + df.get("displacement_up", 0).fillna(0)
            + (df.get("premium_discount", 0).fillna(0) < 0).astype(float)
        )
        short_score = (
            df.get("liq_sweep_high", 0).fillna(0)
            + df.get("bos_down", 0).fillna(0)
            + df.get("displacement_down", 0).fillna(0)
            + (df.get("premium_discount", 0).fillna(0) > 0).astype(float)
        )
        out[long_score >= 2] = "LONG"
        out[short_score >= 2] = "SHORT"
    return out


def signals_breakout(df: pd.DataFrame, window: int = 24) -> np.ndarray:
    hh = df["high"].rolling(window).max().shift(1)
    ll = df["low"].rolling(window).min().shift(1)
    out = np.full(len(df), "NO_TRADE", dtype=object)
    out[df["close"] > hh] = "LONG"
    out[df["close"] < ll] = "SHORT"
    return out


def signals_hybrid_ml_ict(
    df: pd.DataFrame,
    probs: np.ndarray,
    long_th: float,
    short_th: float,
    need_ict: bool = True,
) -> np.ndarray:
    base = signals_from_ml(probs, long_th, short_th)
    if not need_ict:
        return base
    ict_long = (
        df.get("liq_sweep_low", 0).fillna(0).to_numpy()
        + df.get("bos_up", 0).fillna(0).to_numpy()
        + df.get("fvg_bull_active", 0).fillna(0).to_numpy()
    ) >= 1
    ict_short = (
        df.get("liq_sweep_high", 0).fillna(0).to_numpy()
        + df.get("bos_down", 0).fillna(0).to_numpy()
        + df.get("fvg_bear_active", 0).fillna(0).to_numpy()
    ) >= 1
    out = np.full(len(df), "NO_TRADE", dtype=object)
    out[(base == "LONG") & ict_long] = "LONG"
    out[(base == "SHORT") & ict_short] = "SHORT"
    return out


def apply_filters(
    df: pd.DataFrame,
    signals: np.ndarray,
    avoid_macro: bool = True,
    macro_max: float = 1.0,
    hour_filter: str = "all",
    side_mode: str = "both",
) -> np.ndarray:
    out = signals.copy()
    hours = pd.to_datetime(df["open_time"], utc=True).dt.hour.to_numpy()
    if hour_filter == "london_ny":
        bad = ~((hours >= 7) & (hours <= 16))
        out[bad] = "NO_TRADE"
    elif hour_filter == "asia_avoid":
        bad = (hours >= 0) & (hours <= 5)
        out[bad] = "NO_TRADE"

    if avoid_macro and "macro_risk_score" in df.columns:
        risk = df["macro_risk_score"].fillna(0).to_numpy()
        out[risk > macro_max] = "NO_TRADE"

    if side_mode == "long_only":
        out[out == "SHORT"] = "NO_TRADE"
    elif side_mode == "short_only":
        out[out == "LONG"] = "NO_TRADE"
    return out
