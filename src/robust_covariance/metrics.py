"""Turnover, drift, and performance/risk metrics (protocol sections 7-9)."""

from __future__ import annotations

import numpy as np


def drift_weights(start_weights: np.ndarray, holding_returns: np.ndarray) -> np.ndarray:
    """Buy-and-hold drifted weights after a holding period.

    ``holding_returns`` is a (T, N) array of daily decimal returns. Weights
    drift with relative asset growth; no intra-period rebalancing occurs.
    """
    w = np.asarray(start_weights, dtype=float)
    r = np.asarray(holding_returns, dtype=float)
    growth = np.prod(1.0 + r, axis=0)
    drifted = w * growth
    total = drifted.sum()
    if total <= 0:
        raise ValueError("Portfolio value became non-positive during holding")
    return drifted / total


def one_way_turnover(target: np.ndarray, drifted: np.ndarray) -> float:
    """One-way turnover: 0.5 * sum |target - drifted| (protocol section 7)."""
    return float(0.5 * np.sum(np.abs(np.asarray(target) - np.asarray(drifted))))


def transaction_cost(turnover: float, cost_bps: float) -> float:
    """Cost as a fraction of portfolio value: cost_rate * turnover."""
    return float(cost_bps / 10_000.0 * turnover)


def absolute_log_variance_error(
    realized_variance: float, predicted_variance: float
) -> float:
    """Primary metric: |log(realized variance / predicted variance)|."""
    if realized_variance <= 0 or predicted_variance <= 0:
        return float("nan")
    return float(abs(np.log(realized_variance / predicted_variance)))


def effective_number_of_assets(weights: np.ndarray) -> float:
    """1 / sum(w_i^2); equals N for equal weights, 1 for a single asset."""
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w**2))


def weight_concentration(weights: np.ndarray) -> float:
    """Herfindahl concentration sum(w_i^2)."""
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w**2))


def max_drawdown(daily_returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of the cumulative wealth path."""
    r = np.asarray(daily_returns, dtype=float)
    wealth = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(wealth)
    drawdowns = wealth / peaks - 1.0
    return float(drawdowns.min()) if len(drawdowns) else float("nan")


def annualized_return(daily_returns: np.ndarray, periods_per_year: int = 252) -> float:
    r = np.asarray(daily_returns, dtype=float)
    if len(r) == 0:
        return float("nan")
    total_growth = float(np.prod(1.0 + r))
    return float(total_growth ** (periods_per_year / len(r)) - 1.0)


def annualized_volatility(
    daily_returns: np.ndarray, periods_per_year: int = 252
) -> float:
    r = np.asarray(daily_returns, dtype=float)
    if len(r) < 2:
        return float("nan")
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(daily_returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio with a zero risk-free rate (secondary metric)."""
    r = np.asarray(daily_returns, dtype=float)
    if len(r) < 2 or np.std(r, ddof=1) == 0:
        return float("nan")
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(periods_per_year))
