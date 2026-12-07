"""Tests for ICT features and decision engine numeric card."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.decision.engine import DecisionEngine
from btc_futures.features.ict import build_ict_features
from btc_futures.features.leakage_test import run_ict_leakage_test
from btc_futures.features.target import add_price_targets


def _synth(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
    price = 30000 * np.exp(np.cumsum(rng.normal(0, 0.003, size=n)))
    open_ = price * (1 + rng.normal(0, 0.0005, size=n))
    close = price
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, size=n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, size=n))
    return pd.DataFrame(
        {
            "open_time": idx,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100, 1000, size=n),
            "n_trades": rng.integers(50, 500, size=n),
            "taker_buy_base": rng.uniform(40, 500, size=n),
        }
    )


def test_ict_columns_present():
    df = build_ict_features(_synth())
    assert "liq_sweep_low" in df.columns
    assert "fvg_bull_active" in df.columns
    assert "premium_discount" in df.columns


def test_ict_leakage():
    result = run_ict_leakage_test(_synth(600))
    assert result.passed, result.message


def test_price_targets():
    out = add_price_targets(_synth(100))
    assert "y_ret_1h" in out.columns
    assert "y_close_24h" in out.columns
    assert np.isnan(out["y_ret_1h"].iloc[-1])


def test_decision_card_numbers():
    df = build_ict_features(_synth(200))
    row = df.iloc[-1]
    engine = DecisionEngine()
    card = engine.build_card(
        row,
        prob_up=0.72,
        price_preds={
            "pred_ret_1h": 0.002,
            "pred_high_1h": float(row["close"]) * 1.005,
            "pred_low_1h": float(row["close"]) * 0.997,
            "pred_ret_4h": 0.004,
            "pred_ret_24h": 0.01,
        },
    )
    assert card.bias in {"LONG", "SHORT", "NO_TRADE"}
    assert card.pred_close_1h > 0
    assert card.pred_high_1h >= card.pred_low_1h
    assert 0 <= card.conviction <= 100
    text = card.format_text()
    assert "pred_close_1h" in text
