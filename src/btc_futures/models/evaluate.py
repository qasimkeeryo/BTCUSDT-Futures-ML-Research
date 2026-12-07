"""Shared classification metrics (macro-F1 primary)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_report_dict(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series | None = None,
    regimes: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    out["per_class"] = {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            out["roc_auc"] = None
        try:
            out["brier"] = float(brier_score_loss(y_true, y_prob))
        except ValueError:
            out["brier"] = None
    if regimes is not None:
        regimes = np.asarray(regimes)
        per_regime = {}
        for r in sorted(set(regimes.tolist())):
            mask = regimes == r
            if mask.sum() == 0:
                continue
            per_regime[str(int(r))] = {
                "n": int(mask.sum()),
                "macro_f1": float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
            }
        out["per_regime"] = per_regime
    return out
