"""Significance tests for model comparison (proposal Section 4.2)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score


def binomial_accuracy_test(y_true: np.ndarray, y_pred: np.ndarray, p0: float = 0.5) -> dict[str, Any]:
    """Two-sided binomial test of accuracy against chance (default 50%)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = len(y_true)
    k = int((y_true == y_pred).sum())
    # SciPy >=1.10 uses binomtest; fall back for older versions
    try:
        res = stats.binomtest(k, n, p=p0, alternative="two-sided")
        pvalue = float(res.pvalue)
    except AttributeError:
        pvalue = float(stats.binom_test(k, n, p=p0, alternative="two-sided"))
    return {
        "n": n,
        "correct": k,
        "accuracy": k / n if n else float("nan"),
        "p0": p0,
        "pvalue": pvalue,
        "significant_at_0.05": bool(pvalue < 0.05),
    }


def paired_block_bootstrap_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_size: int = 24,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Paired block bootstrap of macro-F1(B) - macro-F1(A).

    H0: adding regime information does not improve macro-F1.
    """
    y_true = np.asarray(y_true).astype(int)
    pred_a = np.asarray(pred_a).astype(int)
    pred_b = np.asarray(pred_b).astype(int)
    n = len(y_true)
    observed = float(
        f1_score(y_true, pred_b, average="macro", zero_division=0)
        - f1_score(y_true, pred_a, average="macro", zero_division=0)
    )

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        block_ids = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([np.arange(b * block_size, min((b + 1) * block_size, n)) for b in block_ids])
        idx = idx[:n]
        diffs[i] = float(
            f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
            - f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        )

    # One-sided p-value for improvement (diff > 0)
    p_one_sided = float(np.mean(diffs <= 0))
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    return {
        "observed_diff_macro_f1": observed,
        "bootstrap_mean_diff": float(diffs.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "pvalue_one_sided_H1_improvement": p_one_sided,
        "reject_H0_at_0.05": bool(p_one_sided < alpha and observed > 0),
        "n_boot": n_boot,
        "block_size": block_size,
    }
