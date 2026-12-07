"""Automated look-ahead leakage test for feature engineering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_futures.config import FEATURE_COLUMNS, ICT_FEATURE_COLUMNS
from btc_futures.features.engineering import build_features
from btc_futures.features.ict import build_ict_features


@dataclass
class LeakageTestResult:
    passed: bool
    n_compared: int
    max_abs_diff: float
    failing_columns: list[str]
    message: str


def _compare_feature_sets(
    feat_trunc: pd.DataFrame,
    feat_full: pd.DataFrame,
    columns: list[str],
    atol: float,
) -> tuple[list[str], float, int]:
    common_times = set(feat_trunc["open_time"]) & set(feat_full["open_time"])
    a = feat_trunc[feat_trunc["open_time"].isin(common_times)].set_index("open_time").sort_index()
    b = feat_full[feat_full["open_time"].isin(common_times)].set_index("open_time").sort_index()
    failing: list[str] = []
    max_diff = 0.0
    n_compared = 0
    for col in columns:
        if col not in a.columns or col not in b.columns:
            continue
        mask = a[col].notna() & b[col].notna()
        if mask.sum() == 0:
            continue
        diffs = (a.loc[mask, col].astype(float) - b.loc[mask, col].astype(float)).abs()
        col_max = float(diffs.max()) if len(diffs) else 0.0
        max_diff = max(max_diff, col_max)
        n_compared += int(mask.sum())
        if col_max > atol:
            failing.append(col)
    return failing, max_diff, n_compared


def run_leakage_test(df: pd.DataFrame, truncate_frac: float = 0.7, atol: float = 1e-10) -> LeakageTestResult:
    """
    Run classic feature code on truncated history and full history.

    Values at shared timestamps must be identical (supports RQ6).
    """
    if len(df) < 200:
        return LeakageTestResult(False, 0, np.inf, [], "Need at least 200 rows for leakage test")

    df = df.sort_values("open_time").reset_index(drop=True)
    cut = int(len(df) * truncate_frac)
    truncated = df.iloc[:cut].copy()

    feat_full = build_features(df)
    feat_trunc = build_features(truncated)
    failing, max_diff, n_compared = _compare_feature_sets(feat_trunc, feat_full, list(FEATURE_COLUMNS), atol)

    passed = len(failing) == 0
    message = (
        "Leakage test PASSED: truncated and full histories match at shared timestamps"
        if passed
        else f"Leakage test FAILED for columns: {failing}"
    )
    return LeakageTestResult(passed, n_compared, max_diff, failing, message)


def run_ict_leakage_test(df: pd.DataFrame, truncate_frac: float = 0.7, atol: float = 1e-8) -> LeakageTestResult:
    """Leakage test for ICT structure features (slightly looser atol for float paths)."""
    if len(df) < 400:
        return LeakageTestResult(False, 0, np.inf, [], "Need at least 400 rows for ICT leakage test")

    df = df.sort_values("open_time").reset_index(drop=True)
    cut = int(len(df) * truncate_frac)
    truncated = df.iloc[:cut].copy()

    # Drop swing level raw prices from strict compare if needed; compare model features
    cols = [c for c in ICT_FEATURE_COLUMNS if c not in ("swing_high", "swing_low")]
    feat_full = build_ict_features(build_features(df))
    feat_trunc = build_ict_features(build_features(truncated))
    failing, max_diff, n_compared = _compare_feature_sets(feat_trunc, feat_full, cols, atol)

    passed = len(failing) == 0
    message = (
        "ICT leakage test PASSED"
        if passed
        else f"ICT leakage test FAILED for columns: {failing}"
    )
    return LeakageTestResult(passed, n_compared, max_diff, failing, message)
