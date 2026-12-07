"""End-to-end historical research pipeline: features → regimes → models → tests → backtest."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.backtest.signals import choose_thresholds_on_validation
from btc_futures.backtest.simulator import baseline_backtests, run_backtest
from btc_futures.config import (
    FEATURE_COLUMNS,
    FEE_RATE_HIGH,
    FEE_RATE_LOW,
    FEE_RATE_MAIN,
    MODELS_DIR,
    REPORTS_DIR,
    SLIPPAGE_MAIN,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    ensure_directories,
)
from btc_futures.data.store import CandleStore
from btc_futures.features.engineering import build_features
from btc_futures.features.leakage_test import run_leakage_test
from btc_futures.features.target import add_direction_target, add_volatility_target
from btc_futures.models.baselines import majority_baseline, momentum_baseline, random_baseline
from btc_futures.models.classifiers import train_classifier_suite
from btc_futures.models.evaluate import classification_report_dict
from btc_futures.regimes.kmeans import fit_regime_model
from btc_futures.stats.bootstrap import binomial_accuracy_test, paired_block_bootstrap_f1


def _split_masks(df: pd.DataFrame):
    t = df["open_time"]
    train = (t >= pd.Timestamp(TRAIN_START)) & (t <= pd.Timestamp(TRAIN_END))
    val = (t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END))
    test = (t >= pd.Timestamp(TEST_START)) & (t <= pd.Timestamp(TEST_END))
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-leakage-test", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("run_pipeline")

    store = CandleStore()
    raw = store.load_candles(start=TRAIN_START, end=TEST_END)
    if raw.empty:
        raise SystemExit("No candles in SQLite. Run scripts/download_history.py first.")
    log.info("Loaded %s candles", len(raw))

    if not args.skip_leakage_test:
        leak = run_leakage_test(raw)
        log.info("%s (max_abs_diff=%.3e, n=%s)", leak.message, leak.max_abs_diff, leak.n_compared)
        if not leak.passed:
            raise SystemExit("Aborting: leakage test failed")

    feat = build_features(raw)
    train_mask, val_mask, test_mask = _split_masks(feat)
    feat = add_direction_target(feat)
    feat = add_volatility_target(feat, train_mask=train_mask)

    # Drop warm-up / missing target rows
    need = FEATURE_COLUMNS + ["y_direction"]
    model_df = feat.dropna(subset=need).copy()
    train_mask, val_mask, test_mask = _split_masks(model_df)

    train_df = model_df.loc[train_mask].copy()
    val_df = model_df.loc[val_mask].copy()
    test_df = model_df.loc[test_mask].copy()
    log.info("Rows train/val/test = %s/%s/%s", len(train_df), len(val_df), len(test_df))

    # Regimes
    regime_model = fit_regime_model(train_df, auto_select=True)
    train_df = regime_model.assign(train_df)
    val_df = regime_model.assign(val_df)
    test_df = regime_model.assign(test_df)
    regime_model.save(MODELS_DIR / "regime_model.joblib")
    log.info("Selected k=%s cluster stats=%s", regime_model.k, regime_model.cluster_stats)

    # Baselines on validation
    y_val = val_df["y_direction"].astype(int).to_numpy()
    bas_maj = majority_baseline(train_df["y_direction"], val_df.index)
    bas_mom = momentum_baseline(val_df)
    bas_rand = random_baseline(len(val_df), p_up=float(train_df["y_direction"].mean()))
    baseline_metrics = {
        "majority": classification_report_dict(y_val, bas_maj),
        "momentum": classification_report_dict(y_val, bas_mom),
        "random": classification_report_dict(y_val, bas_rand),
    }

    # Classifiers A/B
    trained = train_classifier_suite(train_df, val_df)
    for key, tm in trained.items():
        tm.save(MODELS_DIR / f"{key}.joblib")
        log.info(
            "%s val macro-F1=%.4f acc=%.4f cv=%s",
            key,
            tm.metrics_val["macro_f1"],
            tm.metrics_val["accuracy"],
            [round(s, 4) for s in tm.cv_scores],
        )

    # Choose best model by validation macro-F1 among B (or all)
    best_key = max(trained.keys(), key=lambda k: trained[k].metrics_val["macro_f1"])
    best = trained[best_key]
    log.info("Best validation model: %s", best_key)

    # Thresholds on validation for best model
    val_prob = best.predict_proba(val_df)
    long_th, short_th, th_report = choose_thresholds_on_validation(
        val_prob,
        y_val,
        val_df["open"].to_numpy(),
        val_df["close"].to_numpy(),
        fee_rate=FEE_RATE_MAIN,
        slippage=SLIPPAGE_MAIN,
    )
    log.info("Chosen thresholds long/short = %.2f/%.2f", long_th, short_th)

    # --- ONE-SHOT TEST EVALUATION (frozen decisions) ---
    y_test = test_df["y_direction"].astype(int).to_numpy()
    test_metrics = {}
    test_preds = {}
    for key, tm in trained.items():
        prob = tm.predict_proba(test_df)
        pred = (prob >= 0.5).astype(int)
        test_preds[key] = {"prob": prob, "pred": pred}
        test_metrics[key] = classification_report_dict(
            y_test, pred, prob, regimes=test_df["regime"].to_numpy()
        )
        test_metrics[key]["binomial_vs_50"] = binomial_accuracy_test(y_test, pred)

    # A/B significance for matching model families
    significance = {}
    for family in ("logistic_regression", "random_forest", "xgboost"):
        a_key, b_key = f"{family}_A", f"{family}_B"
        if a_key in test_preds and b_key in test_preds:
            significance[family] = paired_block_bootstrap_f1(
                y_test, test_preds[a_key]["pred"], test_preds[b_key]["pred"]
            )

    # Volatility secondary experiment (RQ7) using same features + XGBoost A/B quick fit
    vol_report = {}
    try:
        from sklearn.base import clone
        from xgboost import XGBClassifier
        from sklearn.metrics import f1_score, roc_auc_score

        yv_tr = train_df["y_high_vol"].astype(int)
        yv_te = test_df["y_high_vol"].astype(int)
        for exp, cols in (("A", FEATURE_COLUMNS), ("B", FEATURE_COLUMNS + ["regime"])):
            clf = XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
            xtr = train_df[cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            xte = test_df[cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            clf.fit(xtr, yv_tr)
            prob = clf.predict_proba(xte)[:, 1]
            pred = (prob >= 0.5).astype(int)
            vol_report[exp] = {
                "macro_f1": float(f1_score(yv_te, pred, average="macro", zero_division=0)),
                "roc_auc": float(roc_auc_score(yv_te, prob)),
            }
    except Exception as exc:  # noqa: BLE001
        vol_report = {"error": str(exc)}

    # Backtest best model on test
    best_prob = test_preds[best_key]["prob"]
    bt_main = run_backtest(test_df, best_prob, long_th, short_th, FEE_RATE_MAIN, SLIPPAGE_MAIN)
    sensitivity = {
        "fee_low": run_backtest(test_df, best_prob, long_th, short_th, FEE_RATE_LOW, SLIPPAGE_MAIN),
        "fee_high": run_backtest(test_df, best_prob, long_th, short_th, FEE_RATE_HIGH, SLIPPAGE_MAIN),
        "slip_2x": run_backtest(test_df, best_prob, long_th, short_th, FEE_RATE_MAIN, SLIPPAGE_MAIN * 2),
    }
    # Strip bulky curves from sensitivity for JSON size
    for d in list(sensitivity.values()) + [bt_main]:
        d.pop("equity_curve", None)
        d.pop("period_returns", None)
        d.pop("signals", None)

    trade_freq = float(np.mean(np.array(probs_to_active(best_prob, long_th, short_th))))
    baselines_bt = baseline_backtests(test_df, trade_freq, FEE_RATE_MAIN, SLIPPAGE_MAIN)
    for d in baselines_bt.values():
        d.pop("equity_curve", None)
        d.pop("period_returns", None)

    # Persist best + meta for forward test
    best.save(MODELS_DIR / "best_model.joblib")
    forward_meta = {
        "best_key": best_key,
        "long_threshold": long_th,
        "short_threshold": short_th,
        "regime_k": regime_model.k,
    }
    (MODELS_DIR / "forward_meta.json").write_text(json.dumps(forward_meta, indent=2), encoding="utf-8")

    report = {
        "n_candles": len(raw),
        "n_model_rows": len(model_df),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "regime": {
            "k": regime_model.k,
            "cluster_stats": regime_model.cluster_stats,
            "selection": regime_model.selection_report,
        },
        "baselines_val": baseline_metrics,
        "validation_metrics": {k: v.metrics_val for k, v in trained.items()},
        "threshold_selection": {"chosen": [long_th, short_th], "candidates": th_report},
        "test_metrics": test_metrics,
        "significance_A_vs_B": significance,
        "volatility_rq7": vol_report,
        "backtest_best": bt_main,
        "backtest_sensitivity": {k: {kk: vv for kk, vv in v.items() if kk not in {}} for k, v in sensitivity.items()},
        "backtest_baselines": baselines_bt,
        "best_model": best_key,
        "notes": [
            "Test set evaluated once after freezing decisions.",
            "Profitability is not assumed; null findings are valid.",
        ],
    }
    # Clean threshold report curves
    for stats in report["threshold_selection"]["candidates"].values():
        stats.pop("equity_curve", None)
        stats.pop("period_returns", None)

    out_path = REPORTS_DIR / "pipeline_results.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Wrote results to %s", out_path)
    log.info(
        "TEST best=%s macro-F1=%.4f acc=%.4f | backtest net return=%.4f maxDD=%.4f",
        best_key,
        test_metrics[best_key]["macro_f1"],
        test_metrics[best_key]["accuracy"],
        bt_main["net_cumulative_return"],
        bt_main["max_drawdown"],
    )


def probs_to_active(probs, long_th, short_th):
    return (probs >= long_th) | (probs <= short_th)


if __name__ == "__main__":
    main()
