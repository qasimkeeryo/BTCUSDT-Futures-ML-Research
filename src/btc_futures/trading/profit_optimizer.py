"""Maximize net simulated profit across strategy families with live-like fills."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from btc_futures.config import INITIAL_CAPITAL_USD
from btc_futures.trading.paper_broker import BrokerConfig, simulate_orders
from btc_futures.trading.strategies import (
    apply_filters,
    signals_breakout,
    signals_from_ml,
    signals_hybrid_ml_ict,
    signals_ict,
    signals_mean_reversion,
    signals_momentum,
)

_ZERO_COST_BROKER = {
    "fee_rate": 0.0,
    "slippage": 0.0,
    "initial_capital_usd": INITIAL_CAPITAL_USD,
    "compound": True,
}


@dataclass
class ProfitConfig:
    name: str
    family: str
    params: dict
    broker: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _broker_from_dict(d: dict) -> BrokerConfig:
    cleaned = {k: v for k, v in d.items() if k in BrokerConfig.__dataclass_fields__}
    cleaned.setdefault("initial_capital_usd", INITIAL_CAPITAL_USD)
    cleaned.setdefault("fee_rate", 0.0)
    cleaned.setdefault("slippage", 0.0)
    cleaned.setdefault("compound", True)
    return BrokerConfig(**cleaned)


def build_signals_for_config(df: pd.DataFrame, probs: np.ndarray | None, cfg: ProfitConfig) -> np.ndarray:
    p = cfg.params
    family = cfg.family
    if family == "ml":
        sig = signals_from_ml(probs, p["long_th"], p["short_th"], p.get("min_edge", 0.0))
    elif family == "ml_ict":
        sig = signals_hybrid_ml_ict(df, probs, p["long_th"], p["short_th"], need_ict=True)
    elif family == "momentum":
        sig = signals_momentum(df, lookback=p.get("lookback", 3), thresh=p.get("thresh", 0.001))
    elif family == "mean_reversion":
        sig = signals_mean_reversion(df, rsi_low=p.get("rsi_low", 30), rsi_high=p.get("rsi_high", 70))
    elif family == "ict":
        sig = signals_ict(df, mode=p.get("mode", "confluence"))
    elif family == "breakout":
        sig = signals_breakout(df, window=p.get("window", 24))
    else:
        raise ValueError(f"Unknown family {family}")

    return apply_filters(
        df,
        sig,
        avoid_macro=p.get("avoid_macro", True),
        macro_max=p.get("macro_max", 1.0),
        hour_filter=p.get("hour_filter", "all"),
        side_mode=p.get("side_mode", "both"),
    )


def evaluate_profit(
    df: pd.DataFrame,
    probs: np.ndarray | None,
    cfg: ProfitConfig,
) -> dict[str, Any]:
    signals = build_signals_for_config(df, probs, cfg)
    stats = simulate_orders(df, signals, _broker_from_dict(cfg.broker))
    # Drop bulky orders from search results by default
    slim = {k: v for k, v in stats.items() if k != "orders"}
    slim["config"] = cfg.to_dict()
    # Maximize USD profit on $100 capital
    slim["score"] = float(slim.get("net_profit_usd", slim.get("net_return", 0.0)))
    return slim


def _grid_configs() -> list[ProfitConfig]:
    configs: list[ProfitConfig] = []
    # ML aggressive (compact grid; random + hill-climb expand coverage)
    for long_th, short_th in [(0.55, 0.45), (0.60, 0.40), (0.65, 0.35), (0.70, 0.30)]:
        for hold in [1, 2, 4]:
            for use_tp in [True, False]:
                for hours in ["all", "london_ny"]:
                    for side in ["both", "long_only"]:
                        name = f"ml_{long_th}_{hold}h_tp{int(use_tp)}_{hours}_{side}"
                        configs.append(
                            ProfitConfig(
                                name=name,
                                family="ml",
                                params={
                                    "long_th": long_th,
                                    "short_th": short_th,
                                    "min_edge": abs(long_th - 0.5) * 0.5,
                                    "avoid_macro": True,
                                    "macro_max": 1.2,
                                    "hour_filter": hours,
                                    "side_mode": side,
                                },
                                broker={
                                    "fee_rate": 0.0,  # research mode: gross P&L only
                                    "slippage": 0.0,
                                    "max_hold_bars": hold,
                                    "use_tp_sl": use_tp,
                                    "tp_atr_mult": 0.45,
                                    "sl_atr_mult": 0.28,
                                    "trail_atr_mult": 0.15 if use_tp else 0.0,
                                    "allow_flip": True,
                                    "conservative_path": True,
                                },
                            )
                        )
    # ML + ICT
    for long_th, short_th in [(0.55, 0.45), (0.60, 0.40), (0.65, 0.35)]:
        for hold in [1, 2, 3]:
            configs.append(
                ProfitConfig(
                    name=f"ml_ict_{long_th}_{hold}h",
                    family="ml_ict",
                    params={
                        "long_th": long_th,
                        "short_th": short_th,
                        "avoid_macro": True,
                        "hour_filter": "all",
                        "side_mode": "both",
                    },
                    broker={
                        "fee_rate": 0.0,
                        "slippage": 0.0,
                        "max_hold_bars": hold,
                        "use_tp_sl": True,
                        "tp_atr_mult": 0.5,
                        "sl_atr_mult": 0.3,
                        "trail_atr_mult": 0.0,
                        "allow_flip": True,
                        "conservative_path": True,
                    },
                )
            )
    # Rule-based
    for lb, th in [(1, 0.001), (3, 0.0015), (6, 0.002), (12, 0.003)]:
        configs.append(
            ProfitConfig(
                name=f"mom_{lb}_{th}",
                family="momentum",
                params={"lookback": lb, "thresh": th, "avoid_macro": True, "hour_filter": "london_ny", "side_mode": "both"},
                broker={
                    "fee_rate": 0.0,
                    "slippage": 0.0,
                    "max_hold_bars": 2,
                    "use_tp_sl": True,
                    "tp_atr_mult": 0.4,
                    "sl_atr_mult": 0.25,
                    "trail_atr_mult": 0.15,
                    "allow_flip": True,
                    "conservative_path": True,
                },
            )
        )
    for lo, hi in [(25, 75), (30, 70), (20, 80)]:
        configs.append(
            ProfitConfig(
                name=f"mr_{lo}_{hi}",
                family="mean_reversion",
                params={"rsi_low": lo, "rsi_high": hi, "avoid_macro": True, "hour_filter": "all", "side_mode": "both"},
                broker={
                    "fee_rate": 0.0,
                    "slippage": 0.0,
                    "max_hold_bars": 2,
                    "use_tp_sl": True,
                    "tp_atr_mult": 0.35,
                    "sl_atr_mult": 0.25,
                    "trail_atr_mult": 0.0,
                    "allow_flip": False,
                    "conservative_path": True,
                },
            )
        )
    for mode in ["sweep", "bos", "fvg", "confluence"]:
        configs.append(
            ProfitConfig(
                name=f"ict_{mode}",
                family="ict",
                params={"mode": mode, "avoid_macro": True, "hour_filter": "all", "side_mode": "both"},
                broker={
                    "fee_rate": 0.0,
                    "slippage": 0.0,
                    "max_hold_bars": 3,
                    "use_tp_sl": True,
                    "tp_atr_mult": 0.55,
                    "sl_atr_mult": 0.3,
                    "trail_atr_mult": 0.2,
                    "allow_flip": True,
                    "conservative_path": True,
                },
            )
        )
    for w in [12, 24, 48]:
        configs.append(
            ProfitConfig(
                name=f"brk_{w}",
                family="breakout",
                params={"window": w, "avoid_macro": True, "hour_filter": "london_ny", "side_mode": "both"},
                broker={
                    "fee_rate": 0.0,
                    "slippage": 0.0,
                    "max_hold_bars": 4,
                    "use_tp_sl": True,
                    "tp_atr_mult": 0.6,
                    "sl_atr_mult": 0.35,
                    "trail_atr_mult": 0.25,
                    "allow_flip": True,
                    "conservative_path": True,
                },
            )
        )
    return configs


def _random_configs(rng: np.random.Generator, n: int = 200) -> list[ProfitConfig]:
    configs: list[ProfitConfig] = []
    families = ["ml", "ml_ict", "momentum", "mean_reversion", "ict", "breakout"]
    for i in range(n):
        family = rng.choice(families)
        hold = int(rng.choice([1, 2, 3, 4, 6]))
        use_tp = bool(rng.choice([True, True, False]))
        hours = str(rng.choice(["all", "london_ny", "asia_avoid"]))
        side = str(rng.choice(["both", "both", "long_only", "short_only"]))
        broker = {
            "fee_rate": 0.0,
            "slippage": 0.0,
            "max_hold_bars": hold,
            "use_tp_sl": use_tp,
            "tp_atr_mult": float(rng.uniform(0.25, 0.8)),
            "sl_atr_mult": float(rng.uniform(0.15, 0.45)),
            "trail_atr_mult": float(rng.choice([0.0, 0.0, 0.15, 0.25])),
            "allow_flip": bool(rng.choice([True, False])),
            "conservative_path": True,
        }
        if family in ("ml", "ml_ict"):
            long_th = float(rng.uniform(0.52, 0.78))
            params = {
                "long_th": long_th,
                "short_th": 1.0 - long_th,
                "min_edge": float(rng.uniform(0.0, 0.2)),
                "avoid_macro": bool(rng.choice([True, True, False])),
                "macro_max": float(rng.uniform(0.5, 2.0)),
                "hour_filter": hours,
                "side_mode": side,
            }
        elif family == "momentum":
            params = {
                "lookback": int(rng.choice([1, 2, 3, 6, 12])),
                "thresh": float(rng.uniform(0.0005, 0.004)),
                "avoid_macro": True,
                "hour_filter": hours,
                "side_mode": side,
            }
        elif family == "mean_reversion":
            lo = float(rng.uniform(15, 35))
            params = {
                "rsi_low": lo,
                "rsi_high": 100 - lo,
                "avoid_macro": True,
                "hour_filter": hours,
                "side_mode": side,
            }
        elif family == "ict":
            params = {
                "mode": str(rng.choice(["sweep", "bos", "fvg", "confluence"])),
                "avoid_macro": True,
                "hour_filter": hours,
                "side_mode": side,
            }
        else:
            params = {
                "window": int(rng.choice([8, 12, 24, 36, 48])),
                "avoid_macro": True,
                "hour_filter": hours,
                "side_mode": side,
            }
        configs.append(
            ProfitConfig(name=f"rand_{family}_{i}", family=family, params=params, broker=broker)
        )
    return configs


def search_max_profit(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    test_df: pd.DataFrame,
    test_probs: np.ndarray,
    min_trades: int = 30,
    random_iters: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Continuous search: full grid + random attack. Maximize validation net_return
    with enough trades, then evaluate winner once on test.
    """
    rng = np.random.default_rng(seed)
    configs = _grid_configs() + _random_configs(rng, n=random_iters)

    results = []
    for cfg in configs:
        try:
            stats = evaluate_profit(val_df, val_probs, cfg)
        except Exception:
            continue
        if stats["n_trades"] >= min_trades:
            results.append(stats)

    if not results:
        # relax
        for cfg in configs:
            try:
                stats = evaluate_profit(val_df, val_probs, cfg)
            except Exception:
                continue
            if stats["n_trades"] >= max(10, min_trades // 3):
                results.append(stats)

    if not results:
        return {"best_val": None, "best_test": None, "top": [], "n_evaluated": len(configs)}

    # Maximize USD profit on starting capital; tie-break PF then win rate
    results.sort(
        key=lambda r: (
            r.get("net_profit_usd", r.get("net_return", 0.0)),
            r["profit_factor"],
            r["win_rate"],
        ),
        reverse=True,
    )

    # Local hill-climb around top-3 ML configs
    climbers = []
    for base in results[:5]:
        cfg_d = base["config"]
        if cfg_d["family"] not in ("ml", "ml_ict"):
            continue
        for _ in range(30):
            p = dict(cfg_d["params"])
            b = dict(cfg_d["broker"])
            p["long_th"] = float(np.clip(p.get("long_th", 0.6) + rng.normal(0, 0.02), 0.51, 0.85))
            p["short_th"] = 1.0 - p["long_th"]
            b["tp_atr_mult"] = float(np.clip(b.get("tp_atr_mult", 0.4) + rng.normal(0, 0.05), 0.15, 1.2))
            b["sl_atr_mult"] = float(np.clip(b.get("sl_atr_mult", 0.25) + rng.normal(0, 0.03), 0.1, 0.8))
            b["max_hold_bars"] = int(np.clip(b.get("max_hold_bars", 1) + rng.integers(-1, 2), 1, 8))
            twin = ProfitConfig(
                name=f"climb_{cfg_d['name']}_{len(climbers)}",
                family=cfg_d["family"],
                params=p,
                broker=b,
            )
            st = evaluate_profit(val_df, val_probs, twin)
            if st["n_trades"] >= min_trades:
                climbers.append(st)
    results.extend(climbers)
    results.sort(
        key=lambda r: (
            r.get("net_profit_usd", r.get("net_return", 0.0)),
            r["profit_factor"],
            r["win_rate"],
        ),
        reverse=True,
    )

    best_val = results[0]
    best_cfg = ProfitConfig(**best_val["config"])
    best_test = evaluate_profit(test_df, test_probs, best_cfg)
    # Include order log on test for the winner
    sig = build_signals_for_config(test_df, test_probs, best_cfg)
    full_test = simulate_orders(test_df, sig, _broker_from_dict(best_cfg.broker))

    return {
        "best_val": best_val,
        "best_test": {k: v for k, v in best_test.items()},
        "best_test_orders": full_test.get("orders", [])[:500],
        "top20_val": results[:20],
        "n_evaluated": len(configs) + len(climbers),
        "n_viable": len(results),
    }
