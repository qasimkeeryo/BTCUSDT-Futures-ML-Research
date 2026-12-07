"""Simple directional baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_futures.config import RANDOM_SEED


def majority_baseline(y_train: pd.Series, index: pd.Index) -> np.ndarray:
    majority = int(y_train.dropna().mode().iloc[0])
    return np.full(len(index), majority, dtype=int)


def momentum_baseline(df: pd.DataFrame, index: pd.Index | None = None) -> np.ndarray:
    """Lagged-direction rule: predict next candle up if current close > open."""
    frame = df if index is None else df.loc[index]
    pred = (frame["close"] > frame["open"]).astype(int).to_numpy()
    return pred


def random_baseline(n: int, p_up: float = 0.5, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.binomial(1, p_up, size=n)
