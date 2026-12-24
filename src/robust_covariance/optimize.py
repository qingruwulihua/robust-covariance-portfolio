"""Constrained minimum-variance portfolio construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class OptimizationResult:
    weights: np.ndarray | None
    success: bool
    message: str
    objective: float  # predicted daily variance w' Sigma w (NaN on failure)


def minimum_variance_weights(
    covariance: np.ndarray, max_weight: float = 0.10
) -> OptimizationResult:
    """Solve min w' Sigma w s.t. sum(w)=1 and 0 <= w_i <= max_weight.

    Failures are reported, never silently replaced: on failure ``weights`` is
    None and the caller records the failed period (protocol section 11).
    """
    cov = np.asarray(covariance, dtype=float)
    n = cov.shape[0]
    if cov.shape != (n, n):
        raise ValueError("covariance must be square")
    if max_weight * n < 1.0:
        raise ValueError("max_weight is infeasible: max_weight * n_assets < 1")

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov @ w)

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1.0,
            "jac": lambda w: np.ones_like(w),
        }
    ]
    bounds = [(0.0, max_weight)] * n
    x0 = np.full(n, 1.0 / n)

    result = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success:
        return OptimizationResult(
            weights=None,
            success=False,
            message=str(result.message),
            objective=float("nan"),
        )

    w = np.clip(result.x, 0.0, max_weight)
    total = w.sum()
    if total <= 0:
        return OptimizationResult(
            weights=None,
            success=False,
            message="Optimizer returned non-positive total weight",
            objective=float("nan"),
        )
    w = w / total
    # Renormalisation can push a capped weight a hair above the cap; clip and
    # redistribute the (tiny) residual onto uncapped assets.
    if w.max() > max_weight + 1e-10:
        w = np.clip(w, 0.0, max_weight)
        residual = 1.0 - w.sum()
        room = max_weight - w
        if room.sum() > 0 and residual > 0:
            w = w + room / room.sum() * residual
    return OptimizationResult(
        weights=w,
        success=True,
        message=str(result.message),
        objective=float(w @ cov @ w),
    )
