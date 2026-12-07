"""Scale-invariant technical and statistical features (no look-ahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.config import FEATURE_COLUMNS


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - macd_signal
    return macd, macd_signal, hist


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features using only information available at each candle close.

    Raw price levels are replaced by returns and ratios. Volume/trade counts
    are log-transformed. Rolling windows never look ahead.
    """
    if df.empty:
        return df.copy()

    out = df.sort_values("open_time").copy()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)

    close = out["close"].astype(float)
    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float).clip(lower=0)
    n_trades = out["n_trades"].astype(float).clip(lower=0)
    taker_buy = out.get("taker_buy_base", pd.Series(0.0, index=out.index)).astype(float).clip(lower=0)

    log_close = np.log(close.replace(0, np.nan))
    ret_1h = log_close.diff()

    out["ret_1h"] = ret_1h
    out["ret_3h"] = log_close.diff(3)
    out["ret_6h"] = log_close.diff(6)
    out["ret_24h"] = log_close.diff(24)

    out["rsi_14"] = _rsi(close, 14)
    macd, macd_signal, macd_hist = _macd(close)
    # Scale MACD by price so eras are comparable
    out["macd"] = macd / close
    out["macd_signal"] = macd_signal / close
    out["macd_hist"] = macd_hist / close

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    out["ema_20"] = ema20 / close - 1.0
    out["ema_50"] = ema50 / close - 1.0
    out["ema_sep"] = (ema20 - ema50) / close
    out["trend_slope"] = (ema20 / ema20.shift(6) - 1.0)

    atr = _atr(high, low, close, 14)
    out["atr_14"] = atr / close
    out["vol_roll_24"] = ret_1h.rolling(24, min_periods=24).std()

    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std()
    out["bb_width"] = (2 * std) / mid.replace(0, np.nan)

    hl_range = (high - low) / open_.replace(0, np.nan)
    body = (close - open_).abs() / (high - low).replace(0, np.nan)
    out["hl_range"] = hl_range
    out["body_frac"] = body.fillna(0.0)

    out["log_volume"] = np.log1p(volume)
    out["volume_change"] = out["log_volume"].diff()
    out["log_n_trades"] = np.log1p(n_trades)
    out["taker_buy_ratio"] = (taker_buy / volume.replace(0, np.nan)).clip(0, 1).fillna(0.5)

    hours = out["open_time"].dt.hour
    dows = out["open_time"].dt.day_of_week
    out["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dows / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dows / 7)

    # Ensure column order / presence
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out
