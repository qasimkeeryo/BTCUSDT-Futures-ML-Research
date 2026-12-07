"""
Multi-timeframe paper trading with $100 capital (1m/5m/15m/30m/1h/4h).

Fees/slippage = 0. Maximizes USD profit per timeframe. No real orders.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import (
    FEATURE_COLUMNS,
    INITIAL_CAPITAL_USD,
    MODELS_DIR,
    REPORTS_DIR,
    TIMEFRAMES,
    ensure_directories,
    load_dotenv,
)
from btc_futures.data.store import CandleStore
from btc_futures.features.engineering import build_features
from btc_futures.features.ict import build_ict_features
from btc_futures.features.target import add_direction_target, add_price_targets
from btc_futures.models.calibrate import fit_calibrator
from btc_futures.trading.profit_optimizer import ProfitConfig, evaluate_profit, search_max_profit
from btc_futures.trading.strategies import signals_momentum


def _chrono_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    n = len(df)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


def _matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns]
    x = df[use].astype(float).replace([np.inf, -np.inf], np.nan)
    return x.fillna(x.median(numeric_only=True)).fillna(0.0)


def _build_frame(candles: pd.DataFrame) -> pd.DataFrame:
    feat = build_features(candles)
    feat = build_ict_features(feat)
    feat = add_direction_target(feat)
    feat = add_price_targets(feat)
    return feat


def _train_xgb(train_df, val_df, cols):
    est = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    x_tr, y_tr = _matrix(train_df, cols), train_df["y_direction"].astype(int)
    x_va, y_va = _matrix(val_df, cols), val_df["y_direction"].astype(int)
    est.fit(x_tr, y_tr)
    try:
        model = fit_calibrator(est, x_va, y_va)
    except Exception:
        model = est
    return model


def run_one_tf(store: CandleStore, interval: str, log: logging.Logger) -> dict:
    candles = store.load_candles(interval=interval)
    if candles.empty or len(candles) < 500:
        return {"interval": interval, "ok": False, "error": f"Need >=500 candles, got {len(candles)}"}

    log.info("%s: %s candles %s -> %s", interval, len(candles), candles.open_time.min(), candles.open_time.max())
    feat = _build_frame(candles)
    cols = [c for c in FEATURE_COLUMNS if c in feat.columns]
    model_df = feat.dropna(subset=cols + ["y_direction"]).copy()
    if len(model_df) < 400:
        return {"interval": interval, "ok": False, "error": f"Insufficient modeling rows: {len(model_df)}"}

    train_df, val_df, test_df = _chrono_split(model_df)
    model = _train_xgb(train_df, val_df, cols)
    val_prob = model.predict_proba(_matrix(val_df, cols))[:, 1]
    test_prob = model.predict_proba(_matrix(test_df, cols))[:, 1]

    # Lighter search on very fast TFs
    random_iters = 80 if interval in ("1m", "5m") else 160
    min_trades = 30 if interval in ("1m", "5m", "15m") else 20

    search = search_max_profit(
        val_df,
        val_prob,
        test_df,
        test_prob,
        min_trades=min_trades,
        random_iters=random_iters,
        seed=42,
    )
    if not search.get("best_val"):
        return {"interval": interval, "ok": False, "error": "No viable strategy"}

    best_cfg = ProfitConfig(**search["best_val"]["config"])
    # Ensure $100 capital
    best_cfg.broker["initial_capital_usd"] = INITIAL_CAPITAL_USD
    best_cfg.broker["fee_rate"] = 0.0
    best_cfg.broker["slippage"] = 0.0

    test_stats = evaluate_profit(test_df, test_prob, best_cfg)
    orders = test_stats.get("orders") or search.get("best_test_orders") or []
    wins = [o for o in orders if float(o.get("net_pnl") or 0) > 0]

    out_dir = MODELS_DIR / "multitf" / interval
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": cols, "interval": interval}, out_dir / "model.joblib")
    meta = {
        "interval": interval,
        "initial_capital_usd": INITIAL_CAPITAL_USD,
        "fees": 0.0,
        "slippage": 0.0,
        "n_candles": len(candles),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "profit_config": best_cfg.to_dict(),
        "validation": {k: v for k, v in search["best_val"].items() if k != "orders"},
        "test": {k: v for k, v in test_stats.items() if k != "orders"},
        "winning_orders": len(wins),
        "sample_winning_orders": wins[:30],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    (REPORTS_DIR / f"multitf_{interval}_orders.json").write_text(
        json.dumps(orders[:1000], indent=2, default=str), encoding="utf-8"
    )

    log.info(
        "%s BEST family=%s test_profit=$%.2f final_equity=$%.2f trades=%s wr=%.3f",
        interval,
        best_cfg.family,
        test_stats.get("net_profit_usd", 0),
        test_stats.get("final_equity_usd", INITIAL_CAPITAL_USD),
        test_stats.get("n_trades"),
        test_stats.get("win_rate"),
    )
    return {"interval": interval, "ok": True, **{k: meta[k] for k in meta if k != "sample_winning_orders"}}


def main() -> None:
    load_dotenv()
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("multitf_profit")
    store = CandleStore()

    # Ensure load_candles supports interval kw — patch call sites use SQL above
    results = []
    for iv in TIMEFRAMES:
        try:
            results.append(run_one_tf(store, iv, log))
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed %s", iv)
            results.append({"interval": iv, "ok": False, "error": str(exc)})

    # Pick overall best by USD profit
    ok = [r for r in results if r.get("ok") and r.get("test")]
    ok.sort(key=lambda r: r["test"].get("net_profit_usd", -1e18), reverse=True)
    summary = {
        "initial_capital_usd": INITIAL_CAPITAL_USD,
        "fees": 0.0,
        "slippage": 0.0,
        "timeframes": results,
        "best_timeframe": ok[0]["interval"] if ok else None,
        "best_test_profit_usd": ok[0]["test"]["net_profit_usd"] if ok else None,
        "best_final_equity_usd": ok[0]["test"]["final_equity_usd"] if ok else None,
        "disclaimer": "Paper trading only. Gross P&L (no fees). Not financial advice.",
    }
    path = REPORTS_DIR / "multitf_profit_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    md = [
        "# Multi-Timeframe Profit Summary ($100 capital)",
        "",
        "Fees=0, slippage=0. Paper trading only.",
        "",
        f"**Best TF:** `{summary['best_timeframe']}` → "
        f"**${summary['best_test_profit_usd']:.2f}** profit "
        f"(final equity **${summary['best_final_equity_usd']:.2f}**)",
        "",
        "| TF | Test profit USD | Final equity | Trades | Win rate | Family |",
        "|----|-----------------|--------------|--------|----------|--------|",
    ]
    for r in results:
        if not r.get("ok"):
            md.append(f"| {r.get('interval')} | ERROR | - | - | - | {r.get('error','')} |")
            continue
        t = r["test"]
        fam = r["profit_config"]["family"]
        md.append(
            f"| {r['interval']} | ${t['net_profit_usd']:.2f} | ${t['final_equity_usd']:.2f} | "
            f"{t['n_trades']} | {t['win_rate']:.3f} | {fam} |"
        )
    (REPORTS_DIR / "MULTITF_PROFIT_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log.info("Wrote %s", path)
    print(json.dumps({k: summary[k] for k in summary if k != "timeframes"}, indent=2))


if __name__ == "__main__":
    main()
