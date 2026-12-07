"""Probability calibration fitted on the validation period only."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone


def fit_calibrator(estimator: BaseEstimator, x_val, y_val, method: str = "isotonic"):
    """
    Wrap a fitted estimator with calibration on validation data.

    Prefers CalibratedClassifierCV with FrozenEstimator (sklearn >= 1.6),
    falls back to cv='prefit', then to an uncalibrated estimator.
    """
    try:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.frozen import FrozenEstimator

        calibrator = CalibratedClassifierCV(FrozenEstimator(estimator), method=method)
        calibrator.fit(x_val, y_val)
        return calibrator
    except Exception:
        pass

    try:
        from sklearn.calibration import CalibratedClassifierCV

        calibrator = CalibratedClassifierCV(estimator, method=method, cv="prefit")
        calibrator.fit(x_val, y_val)
        return calibrator
    except Exception:
        return estimator


def calibrate_probs(calibrator, x) -> np.ndarray:
    return calibrator.predict_proba(x)[:, 1]
