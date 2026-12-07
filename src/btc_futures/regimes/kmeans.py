"""K-Means market regime detection fitted on training data only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from btc_futures.config import DEFAULT_KMEANS_K, KMEANS_K_CANDIDATES, RANDOM_SEED, REGIME_FEATURE_COLUMNS


@dataclass
class RegimeModel:
    k: int
    scaler: StandardScaler
    kmeans: KMeans
    feature_columns: list[str] = field(default_factory=lambda: list(REGIME_FEATURE_COLUMNS))
    cluster_stats: dict[str, Any] = field(default_factory=dict)
    selection_report: dict[str, Any] = field(default_factory=dict)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature_columns].astype(float)
        x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        xs = self.scaler.transform(x)
        return self.kmeans.predict(xs)

    def assign(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["regime"] = self.transform(out)
        return out

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "RegimeModel":
        return joblib.load(path)


def select_k(
    train_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    k_candidates: tuple[int, ...] = KMEANS_K_CANDIDATES,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    feature_columns = feature_columns or list(REGIME_FEATURE_COLUMNS)
    x = train_df[feature_columns].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    scaler = StandardScaler()
    xs = scaler.fit_transform(x)

    rows = []
    for k in k_candidates:
        km = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
        labels = km.fit_predict(xs)
        sil = float(silhouette_score(xs, labels)) if k > 1 and len(x) > k else float("nan")
        sizes = {int(i): int((labels == i).sum()) for i in range(k)}
        # Stability: compare two fits with different seeds via adjusted agreement rate
        km2 = KMeans(n_clusters=k, random_state=random_seed + 7, n_init=10)
        labels2 = km2.fit_predict(xs)
        # crude stability: fraction of pairs with same co-membership agreement on a sample
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(labels), size=min(2000, len(labels)), replace=False)
        agree = 0
        total = 0
        for a, b in zip(idx[::2], idx[1::2]):
            same1 = labels[a] == labels[b]
            same2 = labels2[a] == labels2[b]
            agree += int(same1 == same2)
            total += 1
        stability = agree / total if total else float("nan")
        rows.append({"k": k, "silhouette": sil, "sizes": sizes, "stability": stability, "inertia": float(km.inertia_)})

    # Prefer k with best silhouette among candidates with no tiny clusters (<3%)
    viable = []
    n = len(x)
    for r in rows:
        min_share = min(r["sizes"].values()) / n
        if min_share >= 0.03:
            viable.append(r)
    pool = viable or rows
    best = max(pool, key=lambda r: (r["silhouette"] if not np.isnan(r["silhouette"]) else -1))
    return {"candidates": rows, "selected_k": int(best["k"]), "best": best}


def fit_regime_model(
    train_df: pd.DataFrame,
    k: int | None = None,
    feature_columns: list[str] | None = None,
    random_seed: int = RANDOM_SEED,
    auto_select: bool = True,
) -> RegimeModel:
    feature_columns = feature_columns or list(REGIME_FEATURE_COLUMNS)
    selection_report: dict[str, Any] = {}
    if auto_select and k is None:
        selection_report = select_k(train_df, feature_columns=feature_columns, random_seed=random_seed)
        k = int(selection_report["selected_k"])
    k = k or DEFAULT_KMEANS_K

    x = train_df[feature_columns].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    scaler = StandardScaler()
    xs = scaler.fit_transform(x)
    kmeans = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
    labels = kmeans.fit_predict(xs)

    stats = {}
    tmp = train_df.loc[x.index].copy()
    tmp["regime"] = labels
    for regime_id, grp in tmp.groupby("regime"):
        stats[str(int(regime_id))] = {
            "n": int(len(grp)),
            "share": float(len(grp) / len(tmp)),
            "mean_ret_24h": float(grp["ret_24h"].mean()) if "ret_24h" in grp else None,
            "mean_atr_14": float(grp["atr_14"].mean()) if "atr_14" in grp else None,
            "mean_vol_roll_24": float(grp["vol_roll_24"].mean()) if "vol_roll_24" in grp else None,
            "mean_log_volume": float(grp["log_volume"].mean()) if "log_volume" in grp else None,
        }

    return RegimeModel(
        k=k,
        scaler=scaler,
        kmeans=kmeans,
        feature_columns=feature_columns,
        cluster_stats=stats,
        selection_report=selection_report,
    )
