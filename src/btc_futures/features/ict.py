"""ICT-style structure features from OHLC (causal approximations)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.config import ICT_FEATURE_COLUMNS


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def build_ict_features(df: pd.DataFrame, swing_lookback: int = 5) -> pd.DataFrame:
    """
    Build ICT-inspired features using only information available at each candle close.

    These are OHLC approximations of liquidity sweeps, order blocks, FVGs, BOS/CHOCH,
    equal highs/lows, displacement, and premium/discount dealing-range position.
    """
    out = df.sort_values("open_time").copy()
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_ = out["open"].astype(float)
    close = out["close"].astype(float)
    atr = _atr(high, low, close, 14).replace(0, np.nan)

    # Swing highs / lows: confirmed after lookback bars on each side (causal: use past-only pivots)
    # Past-only swing: high[t-L] is swing high if max of window ending at t-L equals that high
    L = swing_lookback
    roll_max = high.rolling(2 * L + 1, center=False).max()
    roll_min = low.rolling(2 * L + 1, center=False).min()
    # Candidate pivot at t-L once window completes at t
    pivot_high = high.shift(L)
    pivot_low = low.shift(L)
    is_swing_high = (pivot_high == roll_max) & pivot_high.notna()
    is_swing_low = (pivot_low == roll_min) & pivot_low.notna()

    last_swing_high = pivot_high.where(is_swing_high).ffill()
    last_swing_low = pivot_low.where(is_swing_low).ffill()
    out["swing_high"] = last_swing_high
    out["swing_low"] = last_swing_low

    # Liquidity sweep: wick takes out prior swing then closes back inside
    sweep_high = (high > last_swing_high.shift(1)) & (close < last_swing_high.shift(1))
    sweep_low = (low < last_swing_low.shift(1)) & (close > last_swing_low.shift(1))
    out["liq_sweep_high"] = sweep_high.fillna(False).astype(float)
    out["liq_sweep_low"] = sweep_low.fillna(False).astype(float)

    # Displacement: body > 1.5 * ATR
    body = (close - open_).abs()
    disp_up = (close > open_) & (body > 1.5 * atr)
    disp_down = (close < open_) & (body > 1.5 * atr)
    out["displacement_up"] = disp_up.fillna(False).astype(float)
    out["displacement_down"] = disp_down.fillna(False).astype(float)

    # Order blocks: last opposing candle before displacement
    bullish_ob_high = pd.Series(np.nan, index=out.index)
    bullish_ob_low = pd.Series(np.nan, index=out.index)
    bearish_ob_high = pd.Series(np.nan, index=out.index)
    bearish_ob_low = pd.Series(np.nan, index=out.index)

    bearish_candle = (close < open_).astype(bool)
    bullish_candle = (close > open_).astype(bool)
    # When displacement up at t, OB is prior bearish candle (t-1) if bearish
    prev_bear = bearish_candle.shift(1)
    prev_bull = bullish_candle.shift(1)
    bull_ob_mask = disp_up & prev_bear.where(prev_bear.notna(), False).astype(bool)
    bear_ob_mask = disp_down & prev_bull.where(prev_bull.notna(), False).astype(bool)
    bullish_ob_high = high.shift(1).where(bull_ob_mask)
    bullish_ob_low = low.shift(1).where(bull_ob_mask)
    bearish_ob_high = high.shift(1).where(bear_ob_mask)
    bearish_ob_low = low.shift(1).where(bear_ob_mask)
    bull_ob_h = bullish_ob_high.ffill()
    bull_ob_l = bullish_ob_low.ffill()
    bear_ob_h = bearish_ob_high.ffill()
    bear_ob_l = bearish_ob_low.ffill()

    mid_bull = (bull_ob_h + bull_ob_l) / 2
    mid_bear = (bear_ob_h + bear_ob_l) / 2
    out["bullish_ob_dist_atr"] = ((close - mid_bull) / atr).clip(-10, 10)
    out["bearish_ob_dist_atr"] = ((close - mid_bear) / atr).clip(-10, 10)
    # Mitigated when price trades through OB
    out["bullish_ob_mitigated"] = (low <= bull_ob_l).astype(float)
    out["bearish_ob_mitigated"] = (high >= bear_ob_h).astype(float)

    # Fair value gaps (3-candle)
    # Bullish FVG: low[t] > high[t-2]
    # Bearish FVG: high[t] < low[t-2]
    bull_fvg = low > high.shift(2)
    bear_fvg = high < low.shift(2)
    bull_fvg_top = low.where(bull_fvg)
    bull_fvg_bot = high.shift(2).where(bull_fvg)
    bear_fvg_top = low.shift(2).where(bear_fvg)
    bear_fvg_bot = high.where(bear_fvg)
    bf_top = bull_fvg_top.ffill()
    bf_bot = bull_fvg_bot.ffill()
    br_top = bear_fvg_top.ffill()
    br_bot = bear_fvg_bot.ffill()
    bull_active = (close < bf_top) & (close > bf_bot)
    bear_active = (close < br_top) & (close > br_bot)
    out["fvg_bull_active"] = bull_active.fillna(False).astype(float)
    out["fvg_bear_active"] = bear_active.fillna(False).astype(float)
    out["fvg_bull_dist_atr"] = (((bf_top + bf_bot) / 2 - close) / atr).clip(-10, 10)
    out["fvg_bear_dist_atr"] = (((br_top + br_bot) / 2 - close) / atr).clip(-10, 10)

    # BOS / CHOCH vs prior swing
    bos_up = close > last_swing_high.shift(1)
    bos_down = close < last_swing_low.shift(1)
    # CHOCH: close breaks opposite swing after recent structure (simplified)
    trend_up = (last_swing_high > last_swing_high.shift(L)).astype(bool)
    prev_trend = trend_up.shift(1)
    prev_trend_bool = prev_trend.where(prev_trend.notna(), False).astype(bool)
    choch_up = (~prev_trend_bool) & bos_up
    choch_down = prev_trend_bool & bos_down
    out["bos_up"] = bos_up.fillna(False).astype(float)
    out["bos_down"] = bos_down.fillna(False).astype(float)
    out["choch_up"] = choch_up.fillna(False).astype(float)
    out["choch_down"] = choch_down.fillna(False).astype(float)

    # Equal highs / lows within 0.15 ATR of last swing
    tol = 0.15 * atr
    out["eq_highs"] = ((high - last_swing_high).abs() <= tol).fillna(False).astype(float)
    out["eq_lows"] = ((low - last_swing_low).abs() <= tol).fillna(False).astype(float)

    # Premium / discount dealing range
    rng = (last_swing_high - last_swing_low).replace(0, np.nan)
    dealing_pos = (close - last_swing_low) / rng
    out["dealing_range_pos"] = dealing_pos.clip(0, 1)
    out["premium_discount"] = (dealing_pos - 0.5) * 2  # -1 discount .. +1 premium

    for col in ICT_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out
