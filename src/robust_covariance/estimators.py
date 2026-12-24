"""Covariance estimators compared in the pre-registered protocol."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import OAS, LedoitWolf

ESTIMATOR_NAMES = ("sample", "ledoit_wolf", "oas")


def estimate_covariance(returns: np.ndarray, method: str) -> tuple[np.ndarray, float]:
    """Estimate a covariance matrix from a (T, N) return window.

    Returns ``(covariance, shrinkage)`` where shrinkage is NaN for the sample
    estimator. The sample covariance uses ddof=1; Ledoit-Wolf and OAS use the
    scikit-learn implementations (shrinkage toward a scaled identity).
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 3:
        raise ValueError("returns must be a 2-D array with at least 3 rows")
    if not np.all(np.isfinite(x)):
        raise ValueError("returns contain NaN or infinite values")

    if method == "sample":
        cov = np.cov(x, rowvar=False, ddof=1)
        shrinkage = float("nan")
    elif method == "ledoit_wolf":
        model = LedoitWolf().fit(x)
        cov = model.covariance_
        shrinkage = float(model.shrinkage_)
    elif method == "oas":
        model = OAS().fit(x)
        cov = model.covariance_
        shrinkage = float(model.shrinkage_)
    else:
        raise ValueError(f"Unknown covariance estimator: {method!r}")

    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    cov = 0.5 * (cov + cov.T)  # exact symmetry
    return cov, shrinkage
