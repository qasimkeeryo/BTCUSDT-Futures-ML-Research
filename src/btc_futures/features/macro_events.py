"""Macro event and DXY features joined to hourly candles without look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.config import DXY_FEATURE_COLUMNS, FRED_SERIES, MACRO_FEATURE_COLUMNS


def _asof_daily_to_hourly(hourly: pd.DataFrame, daily: pd.DataFrame, value_cols: list[str], date_col: str = "date") -> pd.DataFrame:
    """Forward-fill daily values onto hourly timestamps using merge_asof (backward)."""
    left = hourly[["open_time"]].copy().sort_values("open_time")
    right = daily.copy()
    right[date_col] = pd.to_datetime(right[date_col], utc=True)
    right = right.sort_values(date_col)
    merged = pd.merge_asof(
        left,
        right,
        left_on="open_time",
        right_on=date_col,
        direction="backward",
    )
    return merged[value_cols]


def join_dxy_features(candles: pd.DataFrame, dxy: pd.DataFrame) -> pd.DataFrame:
    out = candles.sort_values("open_time").copy()
    if dxy is None or dxy.empty:
        for c in DXY_FEATURE_COLUMNS:
            out[c] = np.nan
        return out

    d = dxy.copy()
    d["date"] = pd.to_datetime(d["date"], utc=True)
    d = d.sort_values("date")
    d["dxy_close"] = d["close"].astype(float)
    d["dxy_ret_1d"] = d["dxy_close"].pct_change()
    d["dxy_ret_5d"] = d["dxy_close"].pct_change(5)
    roll = d["dxy_close"].rolling(20, min_periods=10)
    d["dxy_z_20"] = (d["dxy_close"] - roll.mean()) / roll.std().replace(0, np.nan)

    joined = _asof_daily_to_hourly(out, d, ["dxy_close", "dxy_ret_1d", "dxy_ret_5d", "dxy_z_20"])
    for c in ["dxy_close", "dxy_ret_1d", "dxy_ret_5d", "dxy_z_20"]:
        out[c] = joined[c].to_numpy()

    # BTC–DXY rolling correlation on overlapping daily closes mapped hourly
    btc_daily = (
        out.set_index("open_time")["close"]
        .resample("1D")
        .last()
        .dropna()
        .to_frame("btc")
        .reset_index()
        .rename(columns={"open_time": "date"})
    )
    both = pd.merge(btc_daily, d[["date", "dxy_close"]], on="date", how="inner").sort_values("date")
    if len(both) >= 48:
        both["btc_dxy_corr_48"] = both["btc"].pct_change().rolling(48, min_periods=20).corr(
            both["dxy_close"].pct_change()
        )
    else:
        both["btc_dxy_corr_48"] = np.nan
    corr_joined = _asof_daily_to_hourly(out, both.rename(columns={"date": "date"}), ["btc_dxy_corr_48"])
    out["btc_dxy_corr_48"] = corr_joined["btc_dxy_corr_48"].to_numpy()
    return out


def _series_mom_yoy(series: pd.DataFrame) -> pd.DataFrame:
    s = series.copy().sort_values("date")
    s["value"] = s["value"].astype(float)
    s["mom"] = s["value"].pct_change()
    s["yoy"] = s["value"].pct_change(12)
    return s


def join_macro_features(
    candles: pd.DataFrame,
    macro_by_series: dict[str, pd.DataFrame],
    events: pd.DataFrame,
    window_hours: int = 6,
) -> pd.DataFrame:
    out = candles.sort_values("open_time").copy()
    id_by_alias = {v: k for k, v in FRED_SERIES.items()}

    # Level / mom / yoy from FRED
    mapping = {
        "cpi": ("cpi_mom", "cpi_yoy"),
        "ppi": ("ppi_mom", "ppi_yoy"),
        "nfp": ("nfp_mom", None),
        "unrate": (None, None),
    }
    for alias_name, (mom_col, yoy_col) in mapping.items():
        series_id = id_by_alias[alias_name]
        frame = macro_by_series.get(series_id, pd.DataFrame())
        if frame is None or frame.empty:
            if mom_col:
                out[mom_col] = np.nan
            if yoy_col:
                out[yoy_col] = np.nan
            if alias_name == "unrate":
                out["unrate_level"] = np.nan
            continue
        enriched = _series_mom_yoy(frame)
        cols = ["value", "mom", "yoy"]
        joined = _asof_daily_to_hourly(out, enriched, cols)
        if mom_col:
            out[mom_col] = joined["mom"].to_numpy()
        if yoy_col:
            out[yoy_col] = joined["yoy"].to_numpy()
        if alias_name == "unrate":
            out["unrate_level"] = joined["value"].to_numpy()

    # Event proximity
    for etype in ("cpi", "ppi", "nfp", "fomc"):
        out[f"hours_to_{etype}"] = np.nan
        out[f"hours_since_{etype}"] = np.nan
        out[f"in_{etype}_window"] = 0.0

    if events is not None and not events.empty:
        ev = events.copy()
        ev["event_time"] = pd.to_datetime(ev["event_time"], utc=True)
        times = out["open_time"].to_numpy()
        for etype in ("cpi", "ppi", "nfp", "fomc"):
            etimes = ev.loc[ev["event_type"] == etype, "event_time"].sort_values().to_numpy()
            if len(etimes) == 0:
                continue
            # vectorized nearest next / previous
            idx_next = np.searchsorted(etimes, times, side="left")
            idx_prev = idx_next - 1
            hours_to = np.full(len(times), np.nan)
            hours_since = np.full(len(times), np.nan)
            in_win = np.zeros(len(times))
            for i, t in enumerate(times):
                if idx_next[i] < len(etimes):
                    hours_to[i] = (etimes[idx_next[i]] - t) / np.timedelta64(1, "h")
                if idx_prev[i] >= 0:
                    hours_since[i] = (t - etimes[idx_prev[i]]) / np.timedelta64(1, "h")
                # window: within +/- window_hours of any event
                near = False
                if idx_next[i] < len(etimes) and abs(hours_to[i]) <= window_hours:
                    near = True
                if idx_prev[i] >= 0 and abs(hours_since[i]) <= window_hours:
                    near = True
                in_win[i] = 1.0 if near else 0.0
            out[f"hours_to_{etype}"] = hours_to
            out[f"hours_since_{etype}"] = hours_since
            out[f"in_{etype}_window"] = in_win

    # Macro risk score: higher near major releases
    risk = (
        out.get("in_nfp_window", 0) * 1.0
        + out.get("in_cpi_window", 0) * 0.8
        + out.get("in_fomc_window", 0) * 0.9
        + out.get("in_ppi_window", 0) * 0.5
    )
    # Also elevate when next event is soon
    for etype, w in (("nfp", 1.0), ("cpi", 0.8), ("fomc", 0.9), ("ppi", 0.5)):
        ht = out.get(f"hours_to_{etype}")
        if ht is not None:
            soon = (ht >= 0) & (ht <= 24)
            risk = risk + soon.astype(float) * (0.3 * w)
    out["macro_risk_score"] = risk.clip(0, 5)

    for c in MACRO_FEATURE_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    return out
