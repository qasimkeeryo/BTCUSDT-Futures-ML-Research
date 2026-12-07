"""Latest strategy signal for MT5 live/demo loop (multi-TF freeze preferred)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from btc_futures.config import FEATURE_COLUMNS, MODELS_DIR, TIMEFRAMES
from btc_futures.data.rest_client import fetch_closed_klines
from btc_futures.data.store import CandleStore
from btc_futures.features.engineering import build_features
from btc_futures.features.ict import build_ict_features
from btc_futures.trading.paper_broker import BrokerConfig
from btc_futures.trading.profit_optimizer import ProfitConfig, build_signals_for_config
from btc_futures.trading.strategies import signals_momentum


def _prep_x(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns]
    x = df[use].astype(float).replace([np.inf, -np.inf], np.nan)
    for c in cols:
        if c not in x.columns:
            x[c] = 0.0
    return x[cols].fillna(x.median(numeric_only=True)).fillna(0.0)


def _load_strategy(interval: str, models_dir: Path) -> tuple[ProfitConfig, Any | None, list[str]]:
    mt = models_dir / "multitf" / interval
    if (mt / "meta.json").exists():
        meta = json.loads((mt / "meta.json").read_text(encoding="utf-8"))
        cfg = ProfitConfig(**meta["profit_config"])
        model = None
        cols: list[str] = []
        if (mt / "model.joblib").exists() and cfg.family in ("ml", "ml_ict"):
            bundle = joblib.load(mt / "model.joblib")
            model = bundle.get("model")
            cols = list(bundle.get("feature_columns") or [])
        return cfg, model, cols

    if interval == "1h" and (models_dir / "profit_best_meta.json").exists():
        meta = json.loads((models_dir / "profit_best_meta.json").read_text(encoding="utf-8"))
        cfg = ProfitConfig(**meta["profit_config"])
        model = None
        cols: list[str] = []
        if (models_dir / "profit_best_model.joblib").exists() and cfg.family in ("ml", "ml_ict"):
            bundle = joblib.load(models_dir / "profit_best_model.joblib")
            if isinstance(bundle, dict):
                model = bundle.get("model")
                cols = list(bundle.get("feature_columns") or FEATURE_COLUMNS)
            else:
                model = bundle
                cols = list(FEATURE_COLUMNS)
        return cfg, model, cols

    return (
        ProfitConfig(
            name="fallback_momentum",
            family="momentum",
            params={
                "lookback": 3,
                "thresh": 0.001,
                "avoid_macro": False,
                "hour_filter": "all",
                "side_mode": "both",
            },
            broker={
                "fee_rate": 0.0,
                "slippage": 0.0,
                "max_hold_bars": 3,
                "use_tp_sl": True,
                "tp_atr_mult": 0.5,
                "sl_atr_mult": 0.3,
                "trail_atr_mult": 0.0,
                "allow_flip": True,
                "conservative_path": True,
            },
        ),
        None,
        [],
    )


def latest_signal(
    interval: str = "1h",
    store: CandleStore | None = None,
    models_dir: Path | None = None,
    lookback_bars: int = 400,
) -> dict[str, Any]:
    """
    Compute the latest closed-bar signal for `interval`.

    Returns side LONG/SHORT/NO_TRADE plus optional TP/SL prices in quote currency.
    """
    if interval not in TIMEFRAMES:
        raise ValueError(f"interval must be one of {TIMEFRAMES}")

    store = store or CandleStore()
    models_dir = Path(models_dir or MODELS_DIR)

    candles = store.load_candles(interval=interval)
    if candles.empty or len(candles) < 50:
        # Fall back to a fresh REST pull into memory (does not require DB)
        from datetime import datetime, timedelta, timezone

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=14 if interval.endswith("m") else 60)
        candles = fetch_closed_klines(start=start, end=end, interval=interval, only_closed=True)
        if not candles.empty:
            candles["interval"] = interval

    if candles.empty or len(candles) < 50:
        raise RuntimeError(f"Need candles for {interval}. Run download_multitf.py first.")

    window = candles.tail(lookback_bars).copy()
    feat = build_features(window)
    feat = build_ict_features(feat).reset_index(drop=True)

    cfg, model, cols = _load_strategy(interval, models_dir)
    if "macro_risk_score" not in feat.columns:
        cfg.params = dict(cfg.params)
        cfg.params["avoid_macro"] = False

    probs = np.full(len(feat), 0.5, dtype=float)
    if cfg.family in ("ml", "ml_ict") and model is not None:
        use_cols = cols or [c for c in FEATURE_COLUMNS if c in feat.columns]
        try:
            probs = model.predict_proba(_prep_x(feat, use_cols))[:, 1]
        except Exception:
            probs = np.full(len(feat), 0.5, dtype=float)

    try:
        signals = build_signals_for_config(feat, probs, cfg)
    except Exception:
        signals = signals_momentum(feat, lookback=3, thresh=0.001)

    row = feat.iloc[-1]
    signal = str(signals[-1])
    close = float(row["close"])
    atr_frac = float(row["atr_14"]) if pd.notna(row.get("atr_14")) else 0.003
    atr = atr_frac * close
    bcfg = BrokerConfig(
        **{k: v for k, v in cfg.broker.items() if k in BrokerConfig.__dataclass_fields__}
    )

    tp = sl = None
    if signal in ("LONG", "SHORT") and bcfg.use_tp_sl:
        if signal == "LONG":
            tp = close + bcfg.tp_atr_mult * atr
            sl = close - bcfg.sl_atr_mult * atr
        else:
            tp = close - bcfg.tp_atr_mult * atr
            sl = close + bcfg.sl_atr_mult * atr

    return {
        "interval": interval,
        "strategy": cfg.name,
        "family": cfg.family,
        "signal": signal,
        "prob_up": float(probs[-1]),
        "candle_open_time": str(row["open_time"]),
        "close": close,
        "atr": float(atr),
        "tp": tp,
        "sl": sl,
        "broker": bcfg.__dict__,
    }
