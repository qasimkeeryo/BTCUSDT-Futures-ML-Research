"""
Retrain + profit-search the 1h strategy on Exness MT5 BTCUSDm candles
with measured spread/commission costs. Freezes models/multitf/1h/.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btc_futures.config import (  # noqa: E402
    EXNESS_SYMBOL,
    FEATURE_COLUMNS,
    INITIAL_CAPITAL_USD,
    LIVE_LEVERAGE,
    MODELS_DIR,
    REPORTS_DIR,
    ensure_directories,
    load_dotenv,
)
from btc_futures.data.store import CandleStore  # noqa: E402
from btc_futures.features.engineering import build_features  # noqa: E402
from btc_futures.features.ict import build_ict_features  # noqa: E402
from btc_futures.features.target import add_direction_target, add_price_targets  # noqa: E402
from btc_futures.live.mt5_history import load_exness_costs  # noqa: E402
from btc_futures.models.calibrate import fit_calibrator  # noqa: E402
from btc_futures.trading.profit_optimizer import (  # noqa: E402
    ProfitConfig,
    evaluate_profit,
    search_max_profit,
)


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
        return fit_calibrator(est, x_va, y_va)
    except Exception:
        return est


def main() -> None:
    load_dotenv()
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("exness_1h")

    costs = load_exness_costs()
    fee_rate = float(costs.get("fee_rate") or 0.0)
    slippage = float(costs.get("slippage") or 0.0)
    symbol = str(costs.get("symbol") or EXNESS_SYMBOL)
    log.info(
        "Costs symbol=%s fee_rate=%.6f slippage=%.6f spread_bps=%s leverage=%s",
        symbol,
        fee_rate,
        slippage,
        costs.get("avg_spread_bps"),
        LIVE_LEVERAGE,
    )

    store = CandleStore()
    candles = store.load_candles(symbol=symbol, interval="1h")
    if candles.empty or len(candles) < 500:
        raise SystemExit(
            f"Need >=500 {symbol} 1h candles, got {len(candles)}. "
            "Run: python scripts/download_mt5_candles.py --interval 1h"
        )

    log.info(
        "Candles %s rows %s -> %s",
        len(candles),
        candles["open_time"].min(),
        candles["open_time"].max(),
    )
    feat = _build_frame(candles)
    cols = [c for c in FEATURE_COLUMNS if c in feat.columns]
    model_df = feat.dropna(subset=cols + ["y_direction"]).copy()
    if len(model_df) < 400:
        raise SystemExit(f"Insufficient modeling rows: {len(model_df)}")

    train_df, val_df, test_df = _chrono_split(model_df)
    model = _train_xgb(train_df, val_df, cols)
    val_prob = model.predict_proba(_matrix(val_df, cols))[:, 1]
    test_prob = model.predict_proba(_matrix(test_df, cols))[:, 1]

    search = search_max_profit(
        val_df,
        val_prob,
        test_df,
        test_prob,
        min_trades=20,
        random_iters=200,
        seed=42,
        fee_rate=fee_rate,
        slippage=slippage,
        leverage=LIVE_LEVERAGE,
    )
    if not search.get("best_val"):
        raise SystemExit("No viable strategy under Exness costs")

    best_cfg = ProfitConfig(**search["best_val"]["config"])
    best_cfg.broker["initial_capital_usd"] = INITIAL_CAPITAL_USD
    best_cfg.broker["fee_rate"] = fee_rate
    best_cfg.broker["slippage"] = slippage
    best_cfg.broker["leverage"] = LIVE_LEVERAGE
    best_cfg.broker["liquidate_on_margin"] = False
    best_cfg.broker["compound"] = True

    test_stats = evaluate_profit(test_df, test_prob, best_cfg)
    test_profit = float(test_stats.get("net_profit_usd") or 0.0)
    log.info(
        "BEST family=%s test_profit=$%.2f final=$%.2f trades=%s wr=%.3f pf=%.3f",
        best_cfg.family,
        test_profit,
        test_stats.get("final_equity_usd"),
        test_stats.get("n_trades"),
        test_stats.get("win_rate"),
        test_stats.get("profit_factor"),
    )

    out_dir = MODELS_DIR / "multitf" / "1h"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Backup previous freeze
    bak = MODELS_DIR / "multitf" / "1h_binance_backup"
    if (out_dir / "meta.json").exists() and not (bak / "meta.json").exists():
        bak.mkdir(parents=True, exist_ok=True)
        for name in ("meta.json", "model.joblib"):
            src = out_dir / name
            if src.exists():
                shutil.copy2(src, bak / name)
        log.info("Backed up prior 1h freeze to %s", bak)

    joblib.dump(
        {
            "model": model,
            "feature_columns": cols,
            "interval": "1h",
            "symbol": symbol,
            "source": "exness_mt5",
        },
        out_dir / "model.joblib",
    )
    meta = {
        "interval": "1h",
        "symbol": symbol,
        "source": "exness_mt5",
        "initial_capital_usd": INITIAL_CAPITAL_USD,
        "leverage": LIVE_LEVERAGE,
        "fees": fee_rate,
        "slippage": slippage,
        "costs": costs,
        "n_candles": len(candles),
        "history_start": str(candles["open_time"].iloc[0]),
        "history_end": str(candles["open_time"].iloc[-1]),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "profit_config": best_cfg.to_dict(),
        "validation": {k: v for k, v in search["best_val"].items() if k != "orders"},
        "test": {k: v for k, v in test_stats.items() if k != "orders"},
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Frozen on Exness MT5 BTCUSDm 1h with measured spread/commission. "
            "Paper/demo aligned costs. Not financial advice."
        ),
        "gate_pass": test_profit > 0,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    md = [
        "# Exness 1h Freeze Report",
        "",
        f"- **Symbol:** `{symbol}`",
        f"- **Source:** Exness MT5 OHLC",
        f"- **Candles:** {len(candles)} ({meta['history_start']} → {meta['history_end']})",
        f"- **Leverage:** {LIVE_LEVERAGE}×",
        f"- **fee_rate:** {fee_rate:.6f} · **slippage (half-spread frac):** {slippage:.6f}",
        f"- **Spread sample:** {costs.get('avg_spread_bps')} bps",
        "",
        f"## Winner: `{best_cfg.name}` ({best_cfg.family})",
        "",
        f"| Split | Net profit | Final equity | Trades | Win rate | Profit factor | Max DD |",
        f"|-------|------------|--------------|--------|----------|---------------|--------|",
    ]
    for label, block in (
        ("Validation", meta["validation"]),
        ("Test", meta["test"]),
    ):
        md.append(
            f"| {label} | ${block.get('net_profit_usd', 0):.2f} | "
            f"${block.get('final_equity_usd', 0):.2f} | {block.get('n_trades')} | "
            f"{float(block.get('win_rate') or 0):.3f} | {float(block.get('profit_factor') or 0):.3f} | "
            f"{float(block.get('max_drawdown') or 0):.4f} |"
        )
    md.extend(
        [
            "",
            f"**Gate (test profit > 0 after costs):** `{'PASS' if meta['gate_pass'] else 'FAIL'}`",
            "",
            f"Broker: `{json.dumps(best_cfg.broker, default=str)}`",
            "",
            "Not financial advice. Demo only until forward parity is checked.",
            "",
        ]
    )
    report = REPORTS_DIR / "exness_1h_freeze.md"
    report.write_text("\n".join(md), encoding="utf-8")
    (REPORTS_DIR / "exness_1h_freeze.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )
    log.info("Wrote freeze → %s and %s", out_dir, report)
    print(
        json.dumps(
            {
                "ok": True,
                "gate_pass": meta["gate_pass"],
                "family": best_cfg.family,
                "name": best_cfg.name,
                "test_profit_usd": test_profit,
                "final_equity_usd": test_stats.get("final_equity_usd"),
                "n_trades": test_stats.get("n_trades"),
                "fee_rate": fee_rate,
                "slippage": slippage,
            },
            indent=2,
        )
    )
    if not meta["gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
