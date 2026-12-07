"""Multi-horizon return and range regressors for numeric price forecasts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from btc_futures.config import ADVANCED_FEATURE_COLUMNS, RANDOM_SEED


@dataclass
class PriceModelBundle:
    feature_columns: list[str]
    models: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        x = _matrix(df, self.feature_columns)
        out = pd.DataFrame(index=df.index)
        for name, model in self.models.items():
            out[name] = model.predict(x)
        # Convert returns to prices when close is available
        if "close" in df.columns:
            close = df["close"].astype(float)
            if "pred_ret_1h" in out.columns:
                out["pred_close_1h"] = close * (1.0 + out["pred_ret_1h"])
            if "pred_ret_4h" in out.columns:
                out["pred_close_4h"] = close * (1.0 + out["pred_ret_4h"])
            if "pred_ret_24h" in out.columns:
                out["pred_close_24h"] = close * (1.0 + out["pred_ret_24h"])
            # High/low models predict absolute levels; ensure ordering
            if "pred_high_1h" in out.columns and "pred_low_1h" in out.columns:
                hi = np.maximum(out["pred_high_1h"], out["pred_low_1h"])
                lo = np.minimum(out["pred_high_1h"], out["pred_low_1h"])
                # Also ensure high >= predicted close >= low when available
                if "pred_close_1h" in out.columns:
                    hi = np.maximum(hi, out["pred_close_1h"])
                    lo = np.minimum(lo, out["pred_close_1h"])
                out["pred_high_1h"] = hi
                out["pred_low_1h"] = lo
        return out

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "PriceModelBundle":
        return joblib.load(path)


def _matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns]
    x = df[use].astype(float).replace([np.inf, -np.inf], np.nan)
    return x.fillna(x.median(numeric_only=True)).fillna(0.0)


def _regressor(seed: int = RANDOM_SEED):
    return XGBRegressor(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        objective="reg:squarederror",
    )


TARGETS = {
    "pred_ret_1h": "y_ret_1h",
    "pred_high_1h": "y_high_1h",
    "pred_low_1h": "y_low_1h",
    "pred_ret_4h": "y_ret_4h",
    "pred_ret_24h": "y_ret_24h",
}


def train_price_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    random_seed: int = RANDOM_SEED,
) -> PriceModelBundle:
    feature_columns = feature_columns or [c for c in ADVANCED_FEATURE_COLUMNS if c in train_df.columns]
    # Drop sparse all-nan columns
    feature_columns = [c for c in feature_columns if train_df[c].notna().any()]

    bundle = PriceModelBundle(feature_columns=feature_columns)
    x_train = _matrix(train_df, feature_columns)
    x_val = _matrix(val_df, feature_columns)

    for pred_name, y_col in TARGETS.items():
        if y_col not in train_df.columns:
            continue
        y_tr = train_df[y_col].astype(float)
        y_va = val_df[y_col].astype(float)
        mask_tr = y_tr.notna()
        mask_va = y_va.notna()
        model = _regressor(random_seed)
        model.fit(x_train.loc[mask_tr], y_tr.loc[mask_tr])
        pred = model.predict(x_val.loc[mask_va])
        actual = y_va.loc[mask_va].to_numpy()
        bundle.models[pred_name] = model
        bundle.metrics[pred_name] = {
            "mae": float(mean_absolute_error(actual, pred)),
            "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
            "n_val": int(mask_va.sum()),
        }
    return bundle


def band_coverage(y_high: np.ndarray, y_low: np.ndarray, y_close: np.ndarray) -> float:
    """Fraction of next closes falling inside predicted [low, high] band."""
    inside = (y_close >= y_low) & (y_close <= y_high)
    return float(inside.mean()) if len(inside) else float("nan")
