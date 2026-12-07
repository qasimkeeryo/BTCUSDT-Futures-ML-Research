"""Latest paper-trading signal from the frozen max-profit strategy."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from btc_futures.config import MODELS_DIR
from btc_futures.data.store import CandleStore
from btc_futures.decision.engine import DecisionEngine
from btc_futures.features.assemble import build_advanced_feature_frame
from btc_futures.trading.profit_optimizer import ProfitConfig, build_signals_for_config
from btc_futures.trading.paper_broker import BrokerConfig


def _prep_x(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df.copy()
    for c in cols:
        if c not in x.columns:
            x[c] = 0.0
    x = x[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return x.fillna(x.median(numeric_only=True)).fillna(0.0)


def _prob(bundle: dict, row_df: pd.DataFrame) -> float:
    if bundle.get("name") == "ensemble_mean" and bundle.get("members"):
        ps = []
        for m in bundle["members"]:
            cols = m["feature_columns"]
            x = _prep_x(row_df, cols)
            ps.append(float(m["model"].predict_proba(x)[:, 1][0]))
        return float(np.mean(ps))
    cols = bundle["feature_columns"]
    x = _prep_x(row_df, cols)
    return float(bundle["model"].predict_proba(x)[:, 1][0])


def predict_profit_latest(store: CandleStore | None = None, models_dir: Path | None = None) -> dict[str, Any]:
    store = store or CandleStore()
    models_dir = Path(models_dir or MODELS_DIR)
    meta = json.loads((models_dir / "profit_best_meta.json").read_text(encoding="utf-8"))
    bundle = joblib.load(models_dir / "profit_best_model.joblib")
    regime = joblib.load(models_dir / "profit_regime.joblib")
    cfg = ProfitConfig(**meta["profit_config"])

    candles = store.load_candles()
    feat = build_advanced_feature_frame(candles.tail(800), store=store, include_targets=False)
    feat = regime.assign(feat)
    row_df = feat.iloc[[-1]].copy()
    row = row_df.iloc[0]
    # Need enough history for breakout etc. — use last 200 rows for signal context
    window = feat.tail(200).copy()
    probs = np.full(len(window), 0.5)
    # fill probs for last row accurately; for prior rows approximate with 0.5 unless we score all
    # Score all rows for ML families
    if cfg.family in ("ml", "ml_ict"):
        if bundle.get("name") == "ensemble_mean" and bundle.get("members"):
            mats = []
            for m in bundle["members"]:
                cols = m["feature_columns"]
                x = _prep_x(window, cols)
                mats.append(m["model"].predict_proba(x)[:, 1])
            probs = np.mean(np.vstack(mats), axis=0)
        else:
            cols = bundle["feature_columns"]
            x = _prep_x(window, cols)
            probs = bundle["model"].predict_proba(x)[:, 1]

    sigs = build_signals_for_config(window, probs, cfg)
    signal = str(sigs[-1])
    prob = float(probs[-1])

    close = float(row["close"])
    atr_frac = float(row["atr_14"]) if pd.notna(row.get("atr_14")) else 0.003
    atr = atr_frac * close
    bcfg = BrokerConfig(**{k: v for k, v in cfg.broker.items() if k in BrokerConfig.__dataclass_fields__})
    if signal == "LONG":
        pred_close = close + bcfg.tp_atr_mult * atr if bcfg.use_tp_sl else close * 1.001
        pred_high = close + bcfg.tp_atr_mult * atr
        pred_low = close - bcfg.sl_atr_mult * atr
        inv = float(row["swing_low"]) if pd.notna(row.get("swing_low")) else close - atr
    elif signal == "SHORT":
        pred_close = close - bcfg.tp_atr_mult * atr if bcfg.use_tp_sl else close * 0.999
        pred_high = close + bcfg.sl_atr_mult * atr
        pred_low = close - bcfg.tp_atr_mult * atr
        inv = float(row["swing_high"]) if pd.notna(row.get("swing_high")) else close + atr
    else:
        pred_close, pred_high, pred_low, inv = close, close + 0.3 * atr, close - 0.3 * atr, None

    card = DecisionEngine(
        long_threshold=float(cfg.params.get("long_th", 0.6)),
        short_threshold=float(cfg.params.get("short_th", 0.4)),
    ).build_card(
        row,
        prob_up=prob,
        price_preds={
            "pred_ret_1h": pred_close / close - 1.0,
            "pred_close_1h": pred_close,
            "pred_high_1h": pred_high,
            "pred_low_1h": pred_low,
            "pred_ret_4h": pred_close / close - 1.0,
            "pred_ret_24h": pred_close / close - 1.0,
        },
    )
    card.bias = signal
    card.invalidation = inv
    card.components["profit_config"] = cfg.to_dict()
    card.components["paper_trading_only"] = True
    card.risk_notes = (
        f"{card.risk_notes}; PAPER max-profit strategy={cfg.name} family={cfg.family} "
        f"hold={bcfg.max_hold_bars}h"
    ).strip("; ")

    store.upsert_advanced_forecast(
        {
            "candle_open_time": pd.Timestamp(row["open_time"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "predicted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bias": card.bias,
            "conviction": card.conviction,
            "prob_up": card.prob_up,
            "pred_close_1h": card.pred_close_1h,
            "pred_high_1h": card.pred_high_1h,
            "pred_low_1h": card.pred_low_1h,
            "pred_ret_1h_pct": card.pred_ret_1h_pct,
            "pred_close_4h": card.pred_close_4h,
            "pred_close_24h": card.pred_close_24h,
            "invalidation": card.invalidation,
            "risk_notes": card.risk_notes,
            "ict_context": card.ict_context,
            "card_json": json.dumps(card.to_dict()),
        }
    )
    return {"card": card, "meta": meta, "signal": signal, "prob": prob}
