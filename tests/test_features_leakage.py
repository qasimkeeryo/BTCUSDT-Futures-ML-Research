"""Unit tests for feature engineering and leakage guard."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.features.engineering import build_features
from btc_futures.features.leakage_test import run_leakage_test
from btc_futures.features.target import add_direction_target


def _synth(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    price = 10000 * np.exp(np.cumsum(rng.normal(0, 0.002, size=n)))
    high = price * (1 + rng.uniform(0, 0.002, size=n))
    low = price * (1 - rng.uniform(0, 0.002, size=n))
    open_ = price * (1 + rng.normal(0, 0.0005, size=n))
    close = price
    volume = rng.uniform(100, 1000, size=n)
    return pd.DataFrame(
        {
            "open_time": idx,
            "close_time": idx + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1),
            "open": open_,
            "high": np.maximum.reduce([open_, close, high]),
            "low": np.minimum.reduce([open_, close, low]),
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "n_trades": rng.integers(100, 1000, size=n),
            "taker_buy_base": volume * 0.5,
            "taker_buy_quote": volume * close * 0.5,
            "symbol": "BTCUSDT",
            "interval": "1h",
        }
    )


def test_build_features_shapes():
    df = _synth()
    feat = build_features(df)
    assert len(feat) == len(df)
    assert "ret_1h" in feat.columns
    assert "rsi_14" in feat.columns


def test_leakage_passes_on_causal_features():
    df = _synth(500)
    result = run_leakage_test(df, truncate_frac=0.7)
    assert result.passed, result.message


def test_direction_target_alignment():
    df = _synth(50)
    out = add_direction_target(df)
    # y at t uses open/close of t+1
    assert np.isnan(out["y_direction"].iloc[-1])
    expected = float(df["close"].iloc[1] > df["open"].iloc[1])
    assert out["y_direction"].iloc[0] == expected
