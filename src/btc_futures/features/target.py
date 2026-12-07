"""Prediction targets for direction and next-hour volatility state."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_direction_target(df: pd.DataFrame, equal_rule: str = "down") -> pd.DataFrame:
    """
    y(t) = 1 if Close(t+1) > Open(t+1), else 0.

    equal_rule:
      - 'down': treat Open==Close as class 0 (documented default)
      - 'drop': set NaN and exclude later
    """
    out = df.copy()
    next_open = out["open"].shift(-1)
    next_close = out["close"].shift(-1)
    bullish = next_close > next_open
    equal = next_close == next_open
    y = bullish.astype(float)
    if equal_rule == "down":
        y = np.where(equal, 0.0, y)
    elif equal_rule == "drop":
        y = np.where(equal, np.nan, y)
    else:
        raise ValueError(f"Unknown equal_rule: {equal_rule}")
    out["y_direction"] = y
    # Last row has no next candle
    out.loc[out.index[-1], "y_direction"] = np.nan
    return out


def add_volatility_target(df: pd.DataFrame, train_mask: pd.Series | None = None) -> pd.DataFrame:
    """
    Binary target: next-hour high-range candle exceeds training-set median of (H-L)/Open.
    """
    out = df.copy()
    range_frac = (out["high"] - out["low"]) / out["open"].replace(0, np.nan)
    next_range = range_frac.shift(-1)
    if train_mask is None:
        threshold = float(range_frac.median())
    else:
        threshold = float(range_frac.loc[train_mask].median())
    out["y_high_vol"] = (next_range > threshold).astype(float)
    out.loc[out.index[-1], "y_high_vol"] = np.nan
    out["high_vol_threshold"] = threshold
    return out


def add_price_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Numeric price / return targets for multi-horizon forecasts.

    At close of candle t:
      y_ret_1h  = Close(t+1)/Close(t) - 1
      y_high_1h = High(t+1)
      y_low_1h  = Low(t+1)
      y_close_1h = Close(t+1)
      y_ret_4h / y_ret_24h similarly on future closes
    """
    out = df.copy()
    close = out["close"].astype(float)
    out["y_ret_1h"] = close.shift(-1) / close - 1.0
    out["y_high_1h"] = out["high"].shift(-1)
    out["y_low_1h"] = out["low"].shift(-1)
    out["y_close_1h"] = close.shift(-1)
    out["y_ret_4h"] = close.shift(-4) / close - 1.0
    out["y_ret_24h"] = close.shift(-24) / close - 1.0
    out["y_close_4h"] = close.shift(-4)
    out["y_close_24h"] = close.shift(-24)
    return out
