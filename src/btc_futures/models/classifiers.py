"""Train Logistic Regression, Random Forest, and XGBoost with A/B regime features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from btc_futures.config import FEATURE_COLUMNS, RANDOM_SEED
from btc_futures.models.calibrate import fit_calibrator
from btc_futures.models.evaluate import classification_report_dict


@dataclass
class TrainedModel:
    name: str
    experiment: str  # 'A' features only, 'B' features + regime
    pipeline: Any
    calibrator: Any | None = None
    feature_columns: list[str] = field(default_factory=list)
    metrics_val: dict = field(default_factory=dict)
    cv_scores: list[float] = field(default_factory=list)
    best_params: dict = field(default_factory=dict)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        model = self.calibrator if self.calibrator is not None else self.pipeline
        return model.predict_proba(x[self.feature_columns])[:, 1]

    def predict(self, x: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "TrainedModel":
        return joblib.load(path)


def _make_estimators(random_seed: int = RANDOM_SEED) -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=random_seed,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=-1,
        ),
    }


def _matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    return x.fillna(x.median(numeric_only=True))


def _cv_macro_f1(estimator, x: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> list[float]:
    from sklearn.base import clone
    from sklearn.metrics import f1_score

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for train_idx, test_idx in tscv.split(x):
        est = clone(estimator)
        est.fit(x.iloc[train_idx], y.iloc[train_idx])
        pred = est.predict(x.iloc[test_idx])
        scores.append(float(f1_score(y.iloc[test_idx], pred, average="macro", zero_division=0)))
    return scores


def train_one(
    name: str,
    estimator,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str],
    experiment: str,
) -> TrainedModel:
    x_train = _matrix(train_df, feature_columns)
    y_train = train_df["y_direction"].astype(int)
    x_val = _matrix(val_df, feature_columns)
    y_val = val_df["y_direction"].astype(int)

    cv_scores = _cv_macro_f1(estimator, x_train, y_train)
    from sklearn.base import clone

    model = clone(estimator)
    model.fit(x_train, y_train)

    # Calibrate on validation
    try:
        calibrator = fit_calibrator(model, x_val, y_val, method="isotonic")
        val_prob = calibrator.predict_proba(x_val)[:, 1]
    except Exception:
        calibrator = None
        if hasattr(model, "predict_proba"):
            val_prob = model.predict_proba(x_val)[:, 1]
        else:
            val_prob = model.decision_function(x_val)
            val_prob = 1 / (1 + np.exp(-val_prob))
    val_pred = (val_prob >= 0.5).astype(int)
    regimes = val_df["regime"].to_numpy() if "regime" in val_df.columns else None
    metrics = classification_report_dict(y_val, val_pred, val_prob, regimes=regimes)

    return TrainedModel(
        name=name,
        experiment=experiment,
        pipeline=model,
        calibrator=calibrator,
        feature_columns=feature_columns,
        metrics_val=metrics,
        cv_scores=cv_scores,
        best_params={},
    )


def train_classifier_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    random_seed: int = RANDOM_SEED,
) -> dict[str, TrainedModel]:
    """
    Train A (features only) and B (features + regime) for each classifier.
    """
    base_cols = feature_columns or list(FEATURE_COLUMNS)
    estimators = _make_estimators(random_seed)
    trained: dict[str, TrainedModel] = {}

    for exp, cols in (("A", base_cols), ("B", base_cols + ["regime"])):
        for name, est in estimators.items():
            key = f"{name}_{exp}"
            trained[key] = train_one(name, est, train_df, val_df, cols, experiment=exp)
    return trained
