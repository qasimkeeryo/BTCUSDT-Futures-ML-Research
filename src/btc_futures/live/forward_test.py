"""Log timestamped predictions on newly completed hourly candles."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from btc_futures.backtest.signals import probs_to_signals
from btc_futures.config import INTERVAL, MODELS_DIR, SYMBOL
from btc_futures.data.rest_client import fetch_closed_klines
from btc_futures.data.store import CandleStore
from btc_futures.data.validate import validate_candles
from btc_futures.features.engineering import build_features

logger = logging.getLogger(__name__)


def _load_artifacts(models_dir: Path = MODELS_DIR):
    regime = joblib.load(models_dir / "regime_model.joblib")
    model = joblib.load(models_dir / "best_model.joblib")
    meta_path = models_dir / "forward_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return regime, model, meta


def run_forward_cycle(
    lookback_hours: int = 300,
    models_dir: Path | None = None,
    model_version: str = "v1",
) -> dict:
    """
    1) Backfill recently closed candles into SQLite
    2) Rebuild features on recent history
    3) Assign regime + predict for the latest completed candle
    4) Fill actual outcomes for prior predictions once next candle is known
    """
    models_dir = Path(models_dir or MODELS_DIR)
    store = CandleStore()
    regime_model, clf, meta = _load_artifacts(models_dir)
    long_th = float(meta.get("long_threshold", 0.60))
    short_th = float(meta.get("short_threshold", 0.40))

    end = datetime.now(timezone.utc)
    start = end - pd.Timedelta(hours=lookback_hours)
    fresh = fetch_closed_klines(start=start, end=end, only_closed=True)
    if fresh.empty:
        return {"status": "no_new_data"}
    clean, report = validate_candles(fresh)
    store.upsert_candles(clean)
    store.log_quality(report.to_dict())

    hist = store.load_candles(start=start - pd.Timedelta(hours=100), end=end)
    feat = build_features(hist)
    feat = regime_model.assign(feat)
    feat = feat.dropna(subset=clf.feature_columns).copy()
    if feat.empty:
        return {"status": "insufficient_features"}

    latest = feat.iloc[-1]
    candle_time = pd.Timestamp(latest["open_time"]).strftime("%Y-%m-%dT%H:%M:%SZ")
    x = feat.iloc[[-1]]
    prob = float(clf.predict_proba(x)[0])
    signal = str(probs_to_signals([prob], long_th, short_th)[0])
    regime = int(latest["regime"])

    store.upsert_prediction(
        {
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "candle_open_time": candle_time,
            "predicted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_name": f"{clf.name}_{clf.experiment}",
            "model_version": model_version,
            "regime": regime,
            "prob_up": prob,
            "signal": signal,
            "actual_up": None,
            "actual_recorded_at": None,
            "meta_json": json.dumps({"lookback_hours": lookback_hours}),
        }
    )

    # Fill outcomes for previous predictions
    preds = store.load_predictions(model_name=f"{clf.name}_{clf.experiment}")
    if not preds.empty:
        candle_map = hist.set_index(hist["open_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        for _, row in preds[preds["actual_up"].isna()].iterrows():
            t = row["candle_open_time"]
            # outcome is next candle after prediction candle
            try:
                t_ts = pd.Timestamp(t)
                next_ts = t_ts + pd.Timedelta(hours=1)
                key = next_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
                # hist index may be Timestamp; also try direct filter
                nxt = hist[hist["open_time"] == next_ts]
                if nxt.empty:
                    continue
                actual_up = int(float(nxt.iloc[0]["close"]) > float(nxt.iloc[0]["open"]))
                store.update_prediction_outcome(
                    candle_open_time=t,
                    actual_up=actual_up,
                    model_name=row["model_name"],
                    model_version=row.get("model_version") or model_version,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not fill outcome for %s: %s", t, exc)

    result = {
        "status": "ok",
        "candle_open_time": candle_time,
        "prob_up": prob,
        "signal": signal,
        "regime": regime,
        "model": f"{clf.name}_{clf.experiment}",
    }
    logger.info("Forward prediction: %s", result)
    return result
