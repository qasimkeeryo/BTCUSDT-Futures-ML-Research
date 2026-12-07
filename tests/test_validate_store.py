"""Tests for validation and SQLite store."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.data.store import CandleStore
from btc_futures.data.validate import validate_candles


def test_validate_drops_bad_ohlc(tmp_path):
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "open_time": idx,
            "close_time": idx + pd.Timedelta(hours=1),
            "open": [1, 1, 1, 1, 1],
            "high": [2, 0.5, 2, 2, 2],  # second row invalid high < open
            "low": [0.5, 0.4, 0.5, 0.5, 0.5],
            "close": [1.5, 1.1, 1.2, 1.3, 1.4],
            "volume": [1, 1, 1, 1, -1],  # last negative
            "quote_volume": [1, 1, 1, 1, 1],
            "n_trades": [1, 1, 1, 1, 1],
            "taker_buy_base": [0.5] * 5,
            "taker_buy_quote": [0.5] * 5,
        }
    )
    clean, report = validate_candles(df)
    assert report.n_ohlc_violations >= 1
    assert report.n_negative_volume >= 1
    assert len(clean) < len(df)


def test_store_roundtrip(tmp_path):
    db = tmp_path / "test.db"
    store = CandleStore(db)
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "open_time": idx,
            "close_time": idx + pd.Timedelta(hours=1),
            "open": [1.0, 1.1, 1.2],
            "high": [1.2, 1.3, 1.4],
            "low": [0.9, 1.0, 1.1],
            "close": [1.1, 1.2, 1.3],
            "volume": [10.0, 11.0, 12.0],
            "quote_volume": [10.0, 11.0, 12.0],
            "n_trades": [100, 110, 120],
            "taker_buy_base": [5.0, 5.5, 6.0],
            "taker_buy_quote": [5.0, 5.5, 6.0],
            "symbol": "BTCUSDT",
            "interval": "1h",
        }
    )
    assert store.upsert_candles(df) == 3
    loaded = store.load_candles()
    assert len(loaded) == 3
    assert store.candle_count() == 3
