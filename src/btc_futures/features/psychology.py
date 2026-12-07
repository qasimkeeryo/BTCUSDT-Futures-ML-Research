"""Market psychology features from Crypto Fear & Greed Index."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.config import PSYCHOLOGY_FEATURE_COLUMNS
from btc_futures.features.macro_events import _asof_daily_to_hourly


def join_psychology_features(candles: pd.DataFrame, fear_greed: pd.DataFrame) -> pd.DataFrame:
    out = candles.sort_values("open_time").copy()
    if fear_greed is None or fear_greed.empty:
        for c in PSYCHOLOGY_FEATURE_COLUMNS:
            out[c] = np.nan
        return out

    fg = fear_greed.copy()
    fg["date"] = pd.to_datetime(fg["date"], utc=True)
    fg = fg.sort_values("date")
    fg["fear_greed"] = fg["value"].astype(float)
    fg["fear_greed_chg_7d"] = fg["fear_greed"].diff(7)
    roll = fg["fear_greed"].rolling(30, min_periods=10)
    fg["fear_greed_z_30"] = (fg["fear_greed"] - roll.mean()) / roll.std().replace(0, np.nan)
    # Risk-on score: map 0–100 to -1..+1 centered at 50
    fg["psych_risk_on"] = (fg["fear_greed"] - 50.0) / 50.0

    joined = _asof_daily_to_hourly(
        out, fg, ["fear_greed", "fear_greed_z_30", "fear_greed_chg_7d", "psych_risk_on"]
    )
    for c in PSYCHOLOGY_FEATURE_COLUMNS:
        out[c] = joined[c].to_numpy()
    return out
