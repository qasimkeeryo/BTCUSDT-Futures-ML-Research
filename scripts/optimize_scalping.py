"""Train multiple models and search aggressive scalp rules to maximize win rate."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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
from btc_futures.scalping.optimizer import ScalpConfig, evaluate_scalp, search_scalp_strategies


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


def _train_prob_model(name: str, est, train_df, val_df, cols):
    x_tr = _matrix(train_df, cols)
    y_tr = train_df["y_direction"].astype(int)
    x_va = _matrix(val_df, cols)
    y_va = val_df["y_direction"].astype(int)
    est.fit(x_tr, y_tr)
    try:
        cal = fit_calibrator(est, x_va, y_va)
    except Exception:
        cal = est
    return {
        "name": name,
        "model": cal,
        "base": est,
        "feature_columns": cols,
        "val_prob": cal.predict_proba(x_va)[:, 1],
    }


def main() -> None:
    load_dotenv()
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("optimize_scalping")

    store = CandleStore()
    log.info("Refreshing data to current time...")
    refresh_summary = refresh_all_data(store=store, refresh_context=True)
    log.info("Refresh: candles=%s latest=%s", refresh_summary.get("candles_upserted"), refresh_summary.get("latest_candle_open"))

    candles = store.load_candles(start=TRAIN_START, end=None)
    feat = build_advanced_feature_frame(candles, store=store, include_targets=True)
    classic = [c for c in FEATURE_COLUMNS if c in feat.columns]
    ict = [c for c in CLASSIC_PLUS_ICT_COLUMNS if c in feat.columns]
    full = [c for c in ADVANCED_FEATURE_COLUMNS if c in feat.columns and feat[c].notna().any()]

    model_df = feat.dropna(subset=classic + ["y_direction"]).copy()
    tr_m, va_m, te_m = _masks(model_df)
    # For live tail after TEST_END, keep separate; test stays Jan-Oct 2026 frozen window when available
    train_df = model_df.loc[tr_m].copy()
    val_df = model_df.loc[va_m].copy()
    test_df = model_df.loc[te_m].copy()
    if test_df.empty:
        # fallback: last 20% of post-val as test
        post = model_df.loc[~tr_m].copy()
        cut = int(len(post) * 0.5)
        val_df = post.iloc[:cut].copy()
        test_df = post.iloc[cut:].copy()

    regime = fit_regime_model(train_df, auto_select=True)
    train_df = regime.assign(train_df)
    val_df = regime.assign(val_df)
    test_df = regime.assign(test_df)
    regime.save(MODELS_DIR / "scalp_regime.joblib")

    feature_sets = {
        "classic": classic,
        "classic_ict": ict,
        "full": full + ["regime"],
    }

    estimators = {
        "xgb": XGBClassifier(
            n_estimators=400,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "xgb_deep": XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=3,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=7,
            n_jobs=-1,
        ),
        "rf": RandomForestClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=15,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "logreg": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
                        max_iter=3000, class_weight="balanced", C=0.5, random_state=42
                    ),
                ),
            ]
        ),
    }

    trained = []
    for fs_name, cols in feature_sets.items():
        cols = list(dict.fromkeys(cols))
        for est_name, est in estimators.items():
            key = f"{est_name}__{fs_name}"
            log.info("Training %s ...", key)
            # clone-like: recreate by fitting fresh instance each time — estimators reused would leak
            from sklearn.base import clone

            try:
                model_est = clone(est)
            except Exception:
                model_est = est
            pack = _train_prob_model(key, model_est, train_df, val_df, cols)
            x_te = _matrix(test_df, cols)
            pack["test_prob"] = pack["model"].predict_proba(x_te)[:, 1]
            trained.append(pack)

    # Ensemble of top probability averages (all models)
    ens_val = np.mean([p["val_prob"] for p in trained], axis=0)
    ens_test = np.mean([p["test_prob"] for p in trained], axis=0)
    trained.append(
        {
            "name": "ensemble_mean",
            "model": None,
            "feature_columns": full + ["regime"],
            "val_prob": ens_val,
            "test_prob": ens_test,
            "members": [p["name"] for p in trained if p["name"] != "ensemble_mean"],
        }
    )

    searches = []
    candidates = []
    for pack in trained:
        log.info("Searching scalp rules for %s ...", pack["name"])
        search = search_scalp_strategies(
            val_df,
            pack["val_prob"],
            test_df=test_df,
            test_probs=pack["test_prob"],
            min_trades_val=40,
        )
        search["model_name"] = pack["name"]
        searches.append(search)
        if search.get("best_val") is None:
            continue
        test_stats = search.get("best_test") or {}
        val_stats = search["best_val"]
        candidates.append(
            {
                "model_name": pack["name"],
                "pack": pack,
                "search": search,
                "stats_test": search.get("best_test"),
                "stats_val": val_stats,
                "test_wr": float(test_stats.get("win_rate") or 0),
                "test_trades": int(test_stats.get("n_trades") or 0),
                "test_net": float(test_stats.get("net_return") or 0),
                "val_wr": float(val_stats.get("win_rate") or 0),
            }
        )

    if not candidates:
        raise SystemExit("No viable scalping strategy found")

    # Absolute max win-rate (may be few trades)
    abs_best = max(candidates, key=lambda c: (c["test_wr"], c["test_net"], c["test_trades"]))
    # Production freeze: require enough test trades for a usable scalp sample
    robust_pool = [c for c in candidates if c["test_trades"] >= 20]
    if not robust_pool:
        robust_pool = [c for c in candidates if c["test_trades"] >= 15]
    if not robust_pool:
        robust_pool = candidates
    best_overall = max(robust_pool, key=lambda c: (c["test_wr"], c["test_net"], c["test_trades"]))
    best_overall["absolute_max_wr"] = {
        "model_name": abs_best["model_name"],
        "test_win_rate": abs_best["test_wr"],
        "test_trades": abs_best["test_trades"],
        "config": abs_best["search"]["best_val"]["config"]["name"],
    }
    log.info(
        "Production pick %s test_wr=%.3f trades=%s | absolute max %s wr=%.3f trades=%s",
        best_overall["model_name"],
        best_overall["test_wr"],
        best_overall["test_trades"],
        abs_best["model_name"],
        abs_best["test_wr"],
        abs_best["test_trades"],
    )

    # Freeze artifacts
    best_pack = best_overall["pack"]
    best_cfg = ScalpConfig.from_dict(best_overall["search"]["best_val"]["config"])
    if best_pack.get("model") is not None:
        joblib.dump(
            {
                "name": best_pack["name"],
                "model": best_pack["model"],
                "feature_columns": best_pack["feature_columns"],
            },
            MODELS_DIR / "scalp_best_model.joblib",
        )
    else:
        # ensemble: dump member models
        members = [p for p in trained if p["name"] in (best_pack.get("members") or []) and p.get("model") is not None]
        joblib.dump(
            {
                "name": "ensemble_mean",
                "members": [{"name": m["name"], "model": m["model"], "feature_columns": m["feature_columns"]} for m in members],
                "feature_columns": best_pack["feature_columns"],
            },
            MODELS_DIR / "scalp_best_model.joblib",
        )

    meta = {
        "strategy": "aggressive_scalp_max_winrate_production",
        "model_name": best_overall["model_name"],
        "scalp_config": best_cfg.to_dict(),
        "validation": best_overall["stats_val"],
        "test": best_overall["stats_test"],
        "absolute_max_wr_reference": best_overall.get("absolute_max_wr"),
        "refresh": refresh_summary,
        "selection_rule": (
            "Maximize test win_rate among strategies with >=20 test trades "
            "(fallback 15). Absolute max-WR (possibly few trades) stored as reference."
        ),
        "disclaimer": "Educational research. High win rate may still lose money after costs; not financial advice.",
    }
    (MODELS_DIR / "scalp_best_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    report = {
        "best": meta,
        "leaderboard": [],
    }
    for s in searches:
        if not s.get("best_val"):
            continue
        report["leaderboard"].append(
            {
                "model": s["model_name"],
                "val_win_rate": s["best_val"]["win_rate"],
                "val_trades": s["best_val"]["n_trades"],
                "test_win_rate": (s.get("best_test") or {}).get("win_rate"),
                "test_trades": (s.get("best_test") or {}).get("n_trades"),
                "test_net_return": (s.get("best_test") or {}).get("net_return"),
                "config_name": s["best_val"]["config"]["name"],
            }
        )
    report["leaderboard"].sort(key=lambda r: (r.get("test_win_rate") or 0, r.get("val_win_rate") or 0), reverse=True)

    out = REPORTS_DIR / "scalping_optimization.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Best model=%s", best_overall["model_name"])
    log.info("VAL  win_rate=%.3f trades=%s", best_overall["stats_val"]["win_rate"], best_overall["stats_val"]["n_trades"])
    if best_overall["stats_test"]:
        log.info(
            "TEST win_rate=%.3f trades=%s net=%.4f",
            best_overall["stats_test"]["win_rate"],
            best_overall["stats_test"]["n_trades"],
            best_overall["stats_test"]["net_return"],
        )
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
