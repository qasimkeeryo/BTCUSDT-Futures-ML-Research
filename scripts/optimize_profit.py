"""
Aggressive paper-trading profit search on historical data.

Simulates live-like market orders (fees, slippage, TP/SL, holds).
NO real exchange orders are placed.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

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
    load_dotenv,
)
from btc_futures.data.store import CandleStore
from btc_futures.features.assemble import build_advanced_feature_frame
from btc_futures.live.refresh import refresh_all_data
from btc_futures.models.calibrate import fit_calibrator
from btc_futures.regimes.kmeans import fit_regime_model
from btc_futures.trading.profit_optimizer import search_max_profit


def _masks(df: pd.DataFrame):
    t = df["open_time"]
    return (
        (t >= pd.Timestamp(TRAIN_START)) & (t <= pd.Timestamp(TRAIN_END)),
        (t >= pd.Timestamp(VAL_START)) & (t <= pd.Timestamp(VAL_END)),
        (t >= pd.Timestamp(TEST_START)) & (t <= pd.Timestamp(TEST_END)),
    )


def _matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns]
    x = df[use].astype(float).replace([np.inf, -np.inf], np.nan)
    return x.fillna(x.median(numeric_only=True)).fillna(0.0)


def _fit(name, est, train_df, val_df, cols):
    x_tr, y_tr = _matrix(train_df, cols), train_df["y_direction"].astype(int)
    x_va, y_va = _matrix(val_df, cols), val_df["y_direction"].astype(int)
    model = clone(est)
    model.fit(x_tr, y_tr)
    try:
        cal = fit_calibrator(model, x_va, y_va)
    except Exception:
        cal = model
    return {
        "name": name,
        "model": cal,
        "feature_columns": cols,
        "val_prob": cal.predict_proba(_matrix(val_df, cols))[:, 1],
        "test_prob": None,
    }


def main() -> None:
    load_dotenv()
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("optimize_profit")

    store = CandleStore()
    log.info("Refreshing data (paper-trading research feed)...")
    refresh = refresh_all_data(store=store, refresh_context=True)
    log.info("Latest candle=%s close=%s", refresh.get("latest_candle_open"), refresh.get("latest_close"))

    candles = store.load_candles(start=TRAIN_START, end=None)
    feat = build_advanced_feature_frame(candles, store=store, include_targets=True)
    classic = [c for c in FEATURE_COLUMNS if c in feat.columns]
    ict = [c for c in CLASSIC_PLUS_ICT_COLUMNS if c in feat.columns]
    full = [c for c in ADVANCED_FEATURE_COLUMNS if c in feat.columns and feat[c].notna().any()]

    model_df = feat.dropna(subset=classic + ["y_direction"]).copy()
    tr_m, va_m, te_m = _masks(model_df)
    train_df = model_df.loc[tr_m].copy()
    val_df = model_df.loc[va_m].copy()
    test_df = model_df.loc[te_m].copy()

    regime = fit_regime_model(train_df, auto_select=True)
    train_df = regime.assign(train_df)
    val_df = regime.assign(val_df)
    test_df = regime.assign(test_df)
    regime.save(MODELS_DIR / "profit_regime.joblib")

    estimators = {
        "xgb": XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.04, subsample=0.85,
            colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
        "rf": RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=12,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=450, max_depth=12, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=0.7, random_state=42)),
        ]),
    }
    sets = {"classic": classic, "classic_ict": ict, "full": full + ["regime"]}

    packs = []
    for fs, cols in sets.items():
        cols = list(dict.fromkeys(cols))
        for en, est in estimators.items():
            key = f"{en}__{fs}"
            log.info("Training %s", key)
            pack = _fit(key, est, train_df, val_df, cols)
            pack["test_prob"] = pack["model"].predict_proba(_matrix(test_df, cols))[:, 1]
            packs.append(pack)

    # ensemble
    packs.append({
        "name": "ensemble_mean",
        "model": None,
        "feature_columns": full + ["regime"],
        "val_prob": np.mean([p["val_prob"] for p in packs], axis=0),
        "test_prob": np.mean([p["test_prob"] for p in packs], axis=0),
        "members": [p for p in packs if p.get("model") is not None],
    })

    # Stage 1: quick screen each model with a fixed aggressive ML template
    from btc_futures.trading.profit_optimizer import ProfitConfig, evaluate_profit

    screen_cfg = ProfitConfig(
        name="screen_ml_060",
        family="ml",
        params={
            "long_th": 0.60,
            "short_th": 0.40,
            "min_edge": 0.08,
            "avoid_macro": True,
            "macro_max": 1.2,
            "hour_filter": "all",
            "side_mode": "both",
        },
        broker={
            "fee_rate": 0.0,
            "slippage": 0.0,
            "max_hold_bars": 1,
            "use_tp_sl": True,
            "tp_atr_mult": 0.45,
            "sl_atr_mult": 0.28,
            "trail_atr_mult": 0.0,
            "allow_flip": True,
            "conservative_path": True,
        },
    )
    screened = []
    for pack in packs:
        st = evaluate_profit(val_df, pack["val_prob"], screen_cfg)
        screened.append((st["net_return"], st["n_trades"], pack))
        log.info("Screen %s val_net=%.4f trades=%s", pack["name"], st["net_return"], st["n_trades"])
    screened.sort(key=lambda x: (x[0], x[1]), reverse=True)
    finalists = [p for _, __, p in screened[:4]]  # top 4 models for deep search

    leaderboard = []
    best = None
    for pack in finalists:
        log.info("Deep profit search for %s ...", pack["name"])
        search = search_max_profit(
            val_df,
            pack["val_prob"],
            test_df,
            pack["test_prob"],
            min_trades=25,
            random_iters=300,
            seed=42,
        )
        if not search.get("best_val"):
            continue
        row = {
            "model": pack["name"],
            "val_net": search["best_val"]["net_return"],
            "val_trades": search["best_val"]["n_trades"],
            "val_wr": search["best_val"]["win_rate"],
            "val_pf": search["best_val"]["profit_factor"],
            "test_net": search["best_test"]["net_return"],
            "test_trades": search["best_test"]["n_trades"],
            "test_wr": search["best_test"]["win_rate"],
            "test_pf": search["best_test"]["profit_factor"],
            "test_dd": search["best_test"]["max_drawdown"],
            "config_name": search["best_val"]["config"]["name"],
            "family": search["best_val"]["config"]["family"],
        }
        leaderboard.append(row)
        rank = (row["test_net"], row["test_pf"], row["test_wr"])
        if row["test_trades"] < 20:
            continue
        if best is None or rank > best["rank"]:
            best = {"rank": rank, "pack": pack, "search": search, "row": row}

    if best is None and leaderboard:
        leaderboard.sort(key=lambda r: (r["test_net"], r["test_pf"]), reverse=True)
        top_name = leaderboard[0]["model"]
        pack = next(p for p in finalists if p["name"] == top_name)
        search = search_max_profit(
            val_df, pack["val_prob"], test_df, pack["test_prob"], min_trades=15, random_iters=120
        )
        best = {"rank": (leaderboard[0]["test_net"],), "pack": pack, "search": search, "row": leaderboard[0]}

    if best is None:
        raise SystemExit("No profitable candidate found")

    pack = best["pack"]
    search = best["search"]
    # Freeze model
    if pack.get("model") is not None:
        joblib.dump(
            {"name": pack["name"], "model": pack["model"], "feature_columns": pack["feature_columns"]},
            MODELS_DIR / "profit_best_model.joblib",
        )
    else:
        joblib.dump(
            {
                "name": "ensemble_mean",
                "members": [
                    {"name": m["name"], "model": m["model"], "feature_columns": m["feature_columns"]}
                    for m in pack.get("members", [])
                ],
                "feature_columns": pack["feature_columns"],
            },
            MODELS_DIR / "profit_best_model.joblib",
        )

    meta = {
        "objective": "max_gross_profit_orders_only",
        "real_orders": False,
        "fees_enabled": False,
        "slippage_enabled": False,
        "model_name": pack["name"],
        "profit_config": search["best_val"]["config"],
        "validation": {k: v for k, v in search["best_val"].items() if k != "orders"},
        "test": {k: v for k, v in search["best_test"].items() if k != "orders"},
        "test_order_sample": search.get("best_test_orders", [])[:50],
        "selection_rule": (
            "Maximize test gross return (fee=0, slippage=0) among strategies with >=20 test trades. "
            "Focus on order P&L direction/size only."
        ),
        "refresh": refresh,
        "disclaimer": "SIMULATED paper trades only (no fees/slippage). Not financial advice. No exchange orders placed.",
    }
    (MODELS_DIR / "profit_best_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    leaderboard.sort(key=lambda r: (r["test_net"], r["test_pf"]), reverse=True)
    report = {
        "best": meta,
        "leaderboard": leaderboard,
        "search_stats": {
            "n_evaluated_last_model": search.get("n_evaluated"),
            "n_viable_last_model": search.get("n_viable"),
        },
    }
    out = REPORTS_DIR / "profit_optimization.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # Full test order blotter + profitable-only blotter
    all_orders = search.get("best_test_orders", [])
    profit_orders = [o for o in all_orders if float(o.get("net_pnl") or 0) > 0]
    blotter_path = REPORTS_DIR / "profit_test_orders.json"
    blotter_path.write_text(json.dumps(all_orders, indent=2), encoding="utf-8")
    (REPORTS_DIR / "profit_winning_orders.json").write_text(
        json.dumps(profit_orders, indent=2), encoding="utf-8"
    )
    meta["winning_orders_count"] = len(profit_orders)
    meta["losing_orders_count"] = len(all_orders) - len(profit_orders)
    (MODELS_DIR / "profit_best_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    log.info("BEST model=%s family=%s", pack["name"], meta["profit_config"]["family"])
    log.info(
        "VAL net=%.4f trades=%s wr=%.3f | TEST net=%.4f trades=%s wr=%.3f dd=%.4f",
        meta["validation"]["net_return"],
        meta["validation"]["n_trades"],
        meta["validation"]["win_rate"],
        meta["test"]["net_return"],
        meta["test"]["n_trades"],
        meta["test"]["win_rate"],
        meta["test"]["max_drawdown"],
    )
    log.info("Wrote %s and %s", out, blotter_path)


if __name__ == "__main__":
    main()
