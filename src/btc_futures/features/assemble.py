"""Assemble classic + ICT + macro + DXY + psychology feature matrix."""

from __future__ import annotations

import pandas as pd

from btc_futures.config import FRED_SERIES
from btc_futures.data.store import CandleStore
from btc_futures.features.engineering import build_features
from btc_futures.features.ict import build_ict_features
from btc_futures.features.macro_events import join_dxy_features, join_macro_features
from btc_futures.features.psychology import join_psychology_features
from btc_futures.features.target import (
    add_direction_target,
    add_price_targets,
    add_volatility_target,
)


def build_advanced_feature_frame(
    candles: pd.DataFrame,
    store: CandleStore | None = None,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Full advanced feature matrix joined without look-ahead on external daily series."""
    store = store or CandleStore()
    feat = build_features(candles)
    feat = build_ict_features(feat)

    dxy = store.load_dxy()
    fng = store.load_fear_greed()
    events = store.load_econ_events()
    macro_by_series = {sid: store.load_macro_series(sid) for sid in FRED_SERIES}

    feat = join_dxy_features(feat, dxy)
    feat = join_macro_features(feat, macro_by_series, events)
    feat = join_psychology_features(feat, fng)

    if include_targets:
        feat = add_direction_target(feat)
        feat = add_volatility_target(feat)
        feat = add_price_targets(feat)
    return feat
