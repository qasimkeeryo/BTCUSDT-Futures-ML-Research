"""Train expanded ICT+macro+DXY+psychology models and write advanced reports."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import (
    ADVANCED_FEATURE_COLUMNS,
    CLASSIC_PLUS_ICT_COLUMNS,
    FEATURE_COLUMNS,
    MODELS_DIR,
    REPORTS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    ensure_directories,
)
from btc_futures.data.store import CandleStore
from btc_futures.features.assemble import build_advanced_feature_frame
from btc_futures.features.leakage_test import run_ict_leakage_test, run_leakage_test
from btc_futures.models.classifiers import train_one
from btc_futures.models.evaluate import classification_report_dict
from btc_futures.models.price_models import band_coverage, train_price_models
from btc_futures.regimes.kmeans import fit_regime_model
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def _split_masks(df: pd.DataFrame):
    t = df["open_time"]
    train = (t >= pd.Timestamp(TRAIN_START)) & (t <= pd.Timestamp(TRAIN_END))
    val = (t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))
    test = (t >= pd.Timestamp(TEST_START)) & (t <= pd.Timestamp(TEST_END))
    return train, val, test


def _xgb():
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )


def main() -> None:
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("advanced_pipeline")

    store = CandleStore()
    candles = store.load_candles(start=TRAIN_START, end=TEST_END)
    if candles.empty:
        raise SystemExit("No candles found. Run scripts/download_history.py first.")

    leak = run_leakage_test(candles)
    log.info("%s", leak.message)
    ict_leak = run_ict_leakage_test(candles)
    log.info("%s (max_diff=%.3e)", ict_leak.message, ict_leak.max_abs_diff)

    feat = build_advanced_feature_frame(candles, store=store, include_targets=True)
    train_mask, val_mask, test_mask = _split_masks(feat)

    # Available feature columns (drop all-null)
    available = [c for c in ADVANCED_FEATURE_COLUMNS if c in feat.columns and feat[c].notna().any()]
    need = available + ["y_direction", "y_ret_1h", "y_high_1h", "y_low_1h"]
    model_df = feat.dropna(subset=["y_direction"] + [c for c in available if c in FEATURE_COLUMNS][:5]).copy()
    # Broader dropna on core classic features only; advanced may be sparse early
    classic_need = [c for c in FEATURE_COLUMNS if c in model_df.columns]
    model_df = model_df.dropna(subset=classic_need + ["y_direction"]).copy()
    train_mask, val_mask, test_mask = _split_masks(model_df)
    train_df = model_df.loc[train_mask].copy()
    val_df = model_df.loc[val_mask].copy()
    test_df = model_df.loc[test_mask].copy()
    log.info("Rows train/val/test = %s/%s/%s", len(train_df), len(val_df), len(test_df))

    regime = fit_regime_model(train_df, auto_select=True)
    train_df = regime.assign(train_df)
    val_df = regime.assign(val_df)
    test_df = regime.assign(test_df)
    regime.save(MODELS_DIR / "advanced_regime.joblib")

    sets = {
        "classic": [c for c in FEATURE_COLUMNS if c in train_df.columns],
        "classic_ict": [c for c in CLASSIC_PLUS_ICT_COLUMNS if c in train_df.columns],
        "full": [c for c in available if c in train_df.columns] + ["regime"],
    }

    direction_models = {}
    direction_metrics = {}
    for name, cols in sets.items():
        cols = list(dict.fromkeys(cols))
        tm = train_one("xgboost", _xgb(), train_df, val_df, cols, experiment=name)
        tm.save(MODELS_DIR / f"advanced_dir_{name}.joblib")
        direction_models[name] = tm
        y_te = test_df["y_direction"].astype(int)
        prob = tm.predict_proba(test_df)
        pred = (prob >= 0.5).astype(int)
        direction_metrics[name] = classification_report_dict(y_te, pred, prob)
        log.info("Direction %s test macro-F1=%.4f acc=%.4f", name, direction_metrics[name]["macro_f1"], direction_metrics[name]["accuracy"])

    best_dir_name = max(direction_models, key=lambda k: direction_models[k].metrics_val["macro_f1"])
    best_dir = direction_models[best_dir_name]
    best_dir.save(MODELS_DIR / "advanced_best_direction.joblib")

    # Price models on full feature set
    price_cols = [c for c in sets["full"] if c != "regime"] + ["regime"]
    price_bundle = train_price_models(train_df, val_df, feature_columns=price_cols)
    price_bundle.save(MODELS_DIR / "advanced_price_models.joblib")

    # Test regression metrics + band coverage
    test_price = price_bundle.predict_frame(test_df)
    reg_test = {}
    for pred_name, y_col in [
        ("pred_ret_1h", "y_ret_1h"),
        ("pred_high_1h", "y_high_1h"),
        ("pred_low_1h", "y_low_1h"),
        ("pred_ret_4h", "y_ret_4h"),
        ("pred_ret_24h", "y_ret_24h"),
    ]:
        if pred_name not in test_price.columns or y_col not in test_df.columns:
            continue
        mask = test_df[y_col].notna()
        actual = test_df.loc[mask, y_col].to_numpy()
        pred = test_price.loc[mask, pred_name].to_numpy()
        reg_test[pred_name] = {
            "mae": float(np.mean(np.abs(actual - pred))),
            "rmse": float(np.sqrt(np.mean((actual - pred) ** 2))),
        }
    if {"pred_high_1h", "pred_low_1h", "pred_close_1h"}.issubset(test_price.columns):
        mask = test_df["y_close_1h"].notna()
        reg_test["band_coverage_close"] = band_coverage(
            test_price.loc[mask, "pred_high_1h"].to_numpy(),
            test_price.loc[mask, "pred_low_1h"].to_numpy(),
            test_df.loc[mask, "y_close_1h"].to_numpy(),
        )

    meta = {
        "best_direction_set": best_dir_name,
        "long_threshold": 0.60,
        "short_threshold": 0.40,
        "feature_columns_full": price_cols,
        "leakage_classic": leak.message,
        "leakage_ict": ict_leak.message,
    }
    (MODELS_DIR / "advanced_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = {
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "regime_k": regime.k,
        "direction_val": {k: v.metrics_val for k, v in direction_models.items()},
        "direction_test": direction_metrics,
        "price_val_metrics": price_bundle.metrics,
        "price_test_metrics": reg_test,
        "best_direction_set": best_dir_name,
        "fred_series_present": {
            sid: (not store.load_macro_series(sid).empty) for sid in ("CPIAUCSL", "PPIACO", "PAYEMS", "UNRATE")
        },
        "dxy_rows": len(store.load_dxy()),
        "fear_greed_rows": len(store.load_fear_greed()),
        "econ_events": len(store.load_econ_events()),
        "notes": [
            "ICT features are OHLC approximations, not Level-2 orderflow.",
            "Macro event times are approximate calendar rules for proximity risk.",
            "Educational research only; not financial advice.",
        ],
    }
    out = REPORTS_DIR / "advanced_results.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", out)
    log.info(
        "Best dir=%s test F1=%.4f | ret_1h MAE=%.6f | band_cov=%s",
        best_dir_name,
        direction_metrics[best_dir_name]["macro_f1"],
        reg_test.get("pred_ret_1h", {}).get("mae", float("nan")),
        reg_test.get("band_coverage_close"),
    )


if __name__ == "__main__":
    main()
