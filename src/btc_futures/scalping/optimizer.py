"""Search aggressive scalping rules to maximize win rate under trade-count constraints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ScalpConfig:
    name: str
    long_threshold: float
    short_threshold: float
    require_ict_align: bool = False
    avoid_macro_window: bool = True
    macro_risk_max: float = 1.0
    min_atr: float = 0.0
    max_atr: float = 10.0
    hour_filter: str = "all"  # all | london_ny | asia_avoid
    require_regime: int | None = None
    use_tp_sl: bool = True
    tp_atr_mult: float = 0.35
    sl_atr_mult: float = 0.25
    min_edge: float = 0.0  # |prob-0.5| minimum
    side_mode: str = "both"  # both | long_only | short_only

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ScalpConfig":
        return ScalpConfig(**{k: v for k, v in d.items() if k in ScalpConfig.__dataclass_fields__})


def _hour_ok(hours: np.ndarray, mode: str) -> np.ndarray:
    if mode == "all":
        return np.ones(len(hours), dtype=bool)
    if mode == "london_ny":
        # UTC 7–16 covers London open through NY morning
        return (hours >= 7) & (hours <= 16)
    if mode == "asia_avoid":
        return ~((hours >= 0) & (hours <= 5))
    return np.ones(len(hours), dtype=bool)


def _ict_align_long(row_df: pd.DataFrame) -> np.ndarray:
    score = (
        row_df.get("liq_sweep_low", 0).fillna(0).to_numpy()
        + row_df.get("bos_up", 0).fillna(0).to_numpy()
        + row_df.get("choch_up", 0).fillna(0).to_numpy()
        + row_df.get("displacement_up", 0).fillna(0).to_numpy()
        + (row_df.get("premium_discount", 0).fillna(0).to_numpy() < 0).astype(float)
        + row_df.get("fvg_bull_active", 0).fillna(0).to_numpy()
    )
    return score >= 1.0


def _ict_align_short(row_df: pd.DataFrame) -> np.ndarray:
    score = (
        row_df.get("liq_sweep_high", 0).fillna(0).to_numpy()
        + row_df.get("bos_down", 0).fillna(0).to_numpy()
        + row_df.get("choch_down", 0).fillna(0).to_numpy()
        + row_df.get("displacement_down", 0).fillna(0).to_numpy()
        + (row_df.get("premium_discount", 0).fillna(0).to_numpy() > 0).astype(float)
        + row_df.get("fvg_bear_active", 0).fillna(0).to_numpy()
    )
    return score >= 1.0


def build_signals(df: pd.DataFrame, probs: np.ndarray, cfg: ScalpConfig) -> np.ndarray:
    n = len(df)
    signals = np.full(n, "NO_TRADE", dtype=object)
    hours = pd.to_datetime(df["open_time"], utc=True).dt.hour.to_numpy()
    hour_mask = _hour_ok(hours, cfg.hour_filter)

    atr = df["atr_14"].fillna(0).to_numpy() if "atr_14" in df.columns else np.zeros(n)
    atr_ok = (atr >= cfg.min_atr) & (atr <= cfg.max_atr)

    macro = df["macro_risk_score"].fillna(0).to_numpy() if "macro_risk_score" in df.columns else np.zeros(n)
    macro_ok = np.ones(n, dtype=bool)
    if cfg.avoid_macro_window:
        macro_ok = macro <= cfg.macro_risk_max

    regime_ok = np.ones(n, dtype=bool)
    if cfg.require_regime is not None and "regime" in df.columns:
        regime_ok = df["regime"].to_numpy() == cfg.require_regime

    edge_ok = np.abs(probs - 0.5) >= cfg.min_edge

    long_ok = (probs >= cfg.long_threshold) & hour_mask & atr_ok & macro_ok & regime_ok & edge_ok
    short_ok = (probs <= cfg.short_threshold) & hour_mask & atr_ok & macro_ok & regime_ok & edge_ok

    if cfg.require_ict_align:
        long_ok = long_ok & _ict_align_long(df)
        short_ok = short_ok & _ict_align_short(df)

    if cfg.side_mode == "long_only":
        short_ok[:] = False
    elif cfg.side_mode == "short_only":
        long_ok[:] = False

    signals[long_ok] = "LONG"
    signals[short_ok] = "SHORT"
    # If both true (shouldn't happen with separated thresholds), prefer higher edge
    both = long_ok & short_ok
    if both.any():
        signals[both] = np.where(probs[both] >= 0.5, "LONG", "SHORT")
    return signals


def evaluate_scalp(
    df: pd.DataFrame,
    probs: np.ndarray,
    cfg: ScalpConfig,
    fee_rate: float = 0.0004,
    slippage: float = 0.00005,
) -> dict[str, Any]:
    """
    Aggressive 1-hour scalp evaluation.

    Entry near next open. If use_tp_sl: take profit / stop using next candle's path
    approximated by high/low (optimistic path ordering: TP before SL for longs if both hit —
    reported separately as conservative variant too).
    """
    signals = build_signals(df, probs, cfg)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atr_abs = (df["atr_14"].fillna(0).to_numpy() * closes) if "atr_14" in df.columns else np.zeros(len(df))

    wins = 0
    losses = 0
    rets = []
    n_trades = 0

    for i in range(len(df) - 1):
        sig = signals[i]
        if sig == "NO_TRADE":
            continue
        o = opens[i + 1]
        h = highs[i + 1]
        l = lows[i + 1]
        c = closes[i + 1]
        if o <= 0 or not np.isfinite(o):
            continue
        n_trades += 1
        atr = atr_abs[i] if atr_abs[i] > 0 else o * 0.003
        cost = 2 * (fee_rate + slippage)  # enter+exit

        if cfg.use_tp_sl:
            if sig == "LONG":
                tp = o + cfg.tp_atr_mult * atr
                sl = o - cfg.sl_atr_mult * atr
                hit_tp = h >= tp
                hit_sl = l <= sl
                if hit_tp and not hit_sl:
                    gross = (tp / o) - 1.0
                elif hit_sl and not hit_tp:
                    gross = (sl / o) - 1.0
                elif hit_tp and hit_sl:
                    # Conservative: assume stop first when path unknown
                    gross = (sl / o) - 1.0
                else:
                    gross = (c / o) - 1.0
            else:
                tp = o - cfg.tp_atr_mult * atr
                sl = o + cfg.sl_atr_mult * atr
                hit_tp = l <= tp
                hit_sl = h >= sl
                if hit_tp and not hit_sl:
                    gross = 1.0 - (tp / o)
                elif hit_sl and not hit_tp:
                    gross = 1.0 - (sl / o)
                elif hit_tp and hit_sl:
                    gross = 1.0 - (sl / o)
                else:
                    gross = 1.0 - (c / o)
        else:
            # Directional close-to-open hold for the hour
            if sig == "LONG":
                gross = (c / o) - 1.0
            else:
                gross = 1.0 - (c / o)

        net = gross - cost
        rets.append(net)
        if net > 0:
            wins += 1
        else:
            losses += 1

    rets_a = np.asarray(rets, dtype=float) if rets else np.array([0.0])
    win_rate = wins / n_trades if n_trades else 0.0
    return {
        "config": cfg.to_dict(),
        "n_trades": int(n_trades),
        "wins": int(wins),
        "losses": int(losses),
        "win_rate": float(win_rate),
        "net_return": float(np.prod(1.0 + rets_a) - 1.0) if n_trades else 0.0,
        "mean_trade": float(rets_a.mean()) if n_trades else 0.0,
        "exposure": float(n_trades / max(len(df) - 1, 1)),
        "score": float(win_rate) if n_trades else 0.0,
    }


def _candidate_configs() -> list[ScalpConfig]:
    configs: list[ScalpConfig] = []
    thresholds = [(0.62, 0.38), (0.65, 0.35), (0.68, 0.32), (0.72, 0.28), (0.75, 0.25), (0.78, 0.22)]
    for long_th, short_th in thresholds:
        for ict, macro, hours, tp, edge, side in product(
            [False, True],
            [True],
            ["all", "london_ny", "asia_avoid"],
            [True, False],
            [0.08, 0.12, 0.15],
            ["both", "long_only", "short_only"],
        ):
            # Keep search manageable: skip some low-value combos
            if side != "both" and long_th < 0.68:
                continue
            if not tp and edge < 0.12:
                continue
            name = f"th{long_th:.2f}_ict{int(ict)}_{hours}_tp{int(tp)}_e{edge:.2f}_{side}"
            configs.append(
                ScalpConfig(
                    name=name,
                    long_threshold=long_th,
                    short_threshold=short_th,
                    require_ict_align=ict,
                    avoid_macro_window=macro,
                    macro_risk_max=1.0,
                    min_atr=0.001,
                    max_atr=0.05,
                    hour_filter=hours,
                    use_tp_sl=tp,
                    tp_atr_mult=0.30 if tp else 0.0,
                    sl_atr_mult=0.20 if tp else 0.0,
                    min_edge=edge,
                    side_mode=side,
                )
            )
    # Extra aggressive high-WR candidates
    for long_th, short_th in [(0.80, 0.20), (0.82, 0.18), (0.85, 0.15)]:
        configs.append(
            ScalpConfig(
                name=f"ultra_{long_th:.2f}_ict_london_tp",
                long_threshold=long_th,
                short_threshold=short_th,
                require_ict_align=True,
                avoid_macro_window=True,
                macro_risk_max=0.8,
                min_atr=0.0015,
                hour_filter="london_ny",
                use_tp_sl=True,
                tp_atr_mult=0.25,
                sl_atr_mult=0.18,
                min_edge=0.20,
                side_mode="both",
            )
        )
    return configs


def search_scalp_strategies(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    test_df: pd.DataFrame | None = None,
    test_probs: np.ndarray | None = None,
    min_trades_val: int = 40,
    fee_rate: float = 0.0004,
    slippage: float = 0.00005,
) -> dict[str, Any]:
    """
    Grid-search configs on validation; pick max win_rate with enough trades.
    Tie-break: higher mean_trade, then more trades.
    Evaluate winner once on test if provided.
    """
    results = []
    for cfg in _candidate_configs():
        stats = evaluate_scalp(val_df, val_probs, cfg, fee_rate=fee_rate, slippage=slippage)
        if stats["n_trades"] >= min_trades_val:
            results.append(stats)

    if not results:
        # Relax constraint
        for cfg in _candidate_configs():
            stats = evaluate_scalp(val_df, val_probs, cfg, fee_rate=fee_rate, slippage=slippage)
            if stats["n_trades"] >= max(15, min_trades_val // 3):
                results.append(stats)

    if not results:
        return {"best": None, "candidates": [], "error": "No configs met trade minimum"}

    results.sort(key=lambda r: (r["win_rate"], r["mean_trade"], r["n_trades"]), reverse=True)
    best = results[0]
    out: dict[str, Any] = {
        "best_val": best,
        "top10_val": results[:10],
        "n_candidates_viable": len(results),
    }
    if test_df is not None and test_probs is not None and best is not None:
        cfg = ScalpConfig.from_dict(best["config"])
        out["best_test"] = evaluate_scalp(test_df, test_probs, cfg, fee_rate=fee_rate, slippage=slippage)
    return out
