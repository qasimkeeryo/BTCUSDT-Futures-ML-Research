"""Produce the frozen aggressive-scalp forecast for the latest candle."""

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
from btc_futures.decision.engine import DecisionEngine, ForecastCard
from btc_futures.features.assemble import build_advanced_feature_frame
from btc_futures.scalping.optimizer import ScalpConfig, build_signals


def _predict_proba(bundle: dict, row_df: pd.DataFrame) -> float:
    if bundle.get("name") == "ensemble_mean" and bundle.get("members"):
        probs = []
        for m in bundle["members"]:
            cols = m["feature_columns"]
            x = row_df.copy()
            for c in cols:
                if c not in x.columns:
                    x[c] = 0.0
            probs.append(float(m["model"].predict_proba(x[cols])[:, 1][0]))
        return float(np.mean(probs))
    cols = bundle["feature_columns"]
    x = row_df.copy()
    for c in cols:
        if c not in x.columns:
            x[c] = 0.0
    return float(bundle["model"].predict_proba(x[cols])[:, 1][0])


def predict_scalp_latest(store: CandleStore | None = None, models_dir: Path | None = None) -> dict[str, Any]:
    store = store or CandleStore()
    models_dir = Path(models_dir or MODELS_DIR)
    meta_path = models_dir / "scalp_best_meta.json"
    model_path = models_dir / "scalp_best_model.joblib"
    regime_path = models_dir / "scalp_regime.joblib"
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError("Run scripts/optimize_scalping.py first to freeze the best scalp strategy.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bundle = joblib.load(model_path)
    regime = joblib.load(regime_path) if regime_path.exists() else None
    cfg = ScalpConfig.from_dict(meta["scalp_config"])

    candles = store.load_candles()
    feat = build_advanced_feature_frame(candles.tail(600), store=store, include_targets=False)
    if regime is not None:
        feat = regime.assign(feat)
    feat = feat.dropna(subset=[c for c in bundle.get("feature_columns", []) if c != "regime"][:8], how="all")
    # fill remaining
    row_df = feat.iloc[[-1]].copy()
    row = row_df.iloc[0]
    prob = _predict_proba(bundle, row_df)
    sig = build_signals(row_df, np.array([prob]), cfg)[0]

    # Numeric prices from simple ATR scalp targets
    close = float(row["close"])
    atr_frac = float(row["atr_14"]) if pd.notna(row.get("atr_14")) else 0.003
    atr = atr_frac * close
    if sig == "LONG":
        pred_close = close * (1 + cfg.tp_atr_mult * atr_frac) if cfg.use_tp_sl else close * 1.001
        pred_high = close + cfg.tp_atr_mult * atr
        pred_low = close - cfg.sl_atr_mult * atr
        inv = float(row["swing_low"]) if pd.notna(row.get("swing_low")) else close - atr
    elif sig == "SHORT":
        pred_close = close * (1 - cfg.tp_atr_mult * atr_frac) if cfg.use_tp_sl else close * 0.999
        pred_high = close + cfg.sl_atr_mult * atr
        pred_low = close - cfg.tp_atr_mult * atr
        inv = float(row["swing_high"]) if pd.notna(row.get("swing_high")) else close + atr
    else:
        pred_close = close
        pred_high = close + 0.3 * atr
        pred_low = close - 0.3 * atr
        inv = None

    engine = DecisionEngine(long_threshold=cfg.long_threshold, short_threshold=cfg.short_threshold)
    # Override bias with scalp signal
    card = engine.build_card(
        row,
        prob_up=prob,
        price_preds={
            "pred_ret_1h": (pred_close / close) - 1.0,
            "pred_close_1h": pred_close,
            "pred_high_1h": pred_high,
            "pred_low_1h": pred_low,
            "pred_ret_4h": (pred_close / close) - 1.0,
            "pred_ret_24h": (pred_close / close) - 1.0,
        },
    )
    card.bias = str(sig)
    if inv is not None:
        card.invalidation = inv
    card.components["scalp_config"] = cfg.to_dict()
    card.components["model_name"] = meta.get("model_name")
    card.risk_notes = (card.risk_notes + f"; scalp={cfg.name}").strip("; ")

    predicted_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    candle_time = pd.Timestamp(row["open_time"]).strftime("%Y-%m-%dT%H:%M:%SZ")
    store.upsert_advanced_forecast(
        {
            "candle_open_time": candle_time,
            "predicted_at": predicted_at,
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
    return {"card": card, "meta": meta, "signal": sig, "prob": prob}
