"""Rolling out-of-sample backtest (protocol section 6).

Rules implemented exactly as pre-registered:

- Estimation window: the 252 trading days up to and including the decision
  date (the last trading day of a month, after the close).
- The new weights are held from the next trading day until the next monthly
  decision date (inclusive). No holding-period data enters estimation.
- Weights drift buy-and-hold inside the holding period; turnover at a
  rebalance is measured against the drifted weights.
- The first formation is charged as turnover = 1.0 (fully invested from
  cash) in every cost scenario; this convention is documented in the README.
- Optimizer failures are recorded as failed periods with no holding returns;
  they are counted in the summary, never silently dropped.
- The equal-weight benchmark's predicted variance uses the sample covariance
  of the estimation window (it has no estimator of its own); this is labelled
  wherever the number is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .estimators import estimate_covariance
from .metrics import (
    absolute_log_variance_error,
    drift_weights,
    effective_number_of_assets,
    one_way_turnover,
    transaction_cost,
    weight_concentration,
)
from .optimize import minimum_variance_weights

STRATEGIES = ("sample", "ledoit_wolf", "oas", "equal_weight")


@dataclass
class BacktestResult:
    periods: pd.DataFrame  # one row per strategy x holding period
    daily_gross: pd.DataFrame  # daily gross returns, one column per strategy
    daily_net: dict[int, pd.DataFrame]  # cost_bps -> daily net returns
    weights: dict[str, pd.DataFrame] = field(default_factory=dict)


def month_end_decision_dates(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Last available trading day of each calendar month in ``index``."""
    series = pd.Series(index, index=index)
    grouped = series.groupby([index.year, index.month]).max()
    return list(grouped)


def run_backtest(
    returns: pd.DataFrame,
    estimation_window: int = 252,
    max_weight: float = 0.10,
    cost_bps_list: tuple[int, ...] = (0, 5, 10),
    strategies: tuple[str, ...] = STRATEGIES,
) -> BacktestResult:
    if returns.isna().any().any():
        raise ValueError(
            "Return data contain missing values; the protocol forbids "
            "filling them with future information. Inspect the sample first."
        )
    values = returns.to_numpy(dtype=float)
    dates = returns.index
    n_assets = returns.shape[1]
    position = {date: i for i, date in enumerate(dates)}

    decisions = month_end_decision_dates(dates)
    # A decision is usable only with a full estimation window behind it and at
    # least one holding day after it inside the sample.
    usable: list[tuple[pd.Timestamp, int, int]] = []  # decision, dec_pos, hold_end_pos
    for k, decision in enumerate(decisions):
        dec_pos = position[decision]
        if dec_pos + 1 < estimation_window:
            continue
        if k + 1 < len(decisions):
            hold_end_pos = position[decisions[k + 1]]
        else:
            hold_end_pos = len(dates) - 1
        if hold_end_pos <= dec_pos:
            continue  # no holding days left in sample
        usable.append((decision, dec_pos, hold_end_pos))

    if not usable:
        raise ValueError("No usable rebalance dates: sample too short")

    period_rows: list[dict] = []
    gross_series: dict[str, dict[pd.Timestamp, float]] = {s: {} for s in strategies}
    net_series: dict[int, dict[str, dict[pd.Timestamp, float]]] = {
        bps: {s: {} for s in strategies} for bps in cost_bps_list
    }
    weight_frames: dict[str, dict[pd.Timestamp, np.ndarray]] = {
        s: {} for s in strategies
    }

    for strategy in strategies:
        drifted: np.ndarray | None = None  # weights just before rebalancing
        for decision, dec_pos, hold_end_pos in usable:
            window = values[dec_pos - estimation_window + 1 : dec_pos + 1]
            hold = values[dec_pos + 1 : hold_end_pos + 1]
            hold_dates = dates[dec_pos + 1 : hold_end_pos + 1]

            if strategy == "equal_weight":
                weights = np.full(n_assets, 1.0 / n_assets)
                sample_cov, _ = estimate_covariance(window, "sample")
                predicted_variance = float(weights @ sample_cov @ weights)
                shrinkage = float("nan")
                success, message = True, "equal weight (no optimization)"
            else:
                cov, shrinkage = estimate_covariance(window, strategy)
                opt = minimum_variance_weights(cov, max_weight=max_weight)
                success, message = opt.success, opt.message
                weights = opt.weights
                predicted_variance = opt.objective

            row: dict = {
                "strategy": strategy,
                "decision_date": decision,
                "holding_start": hold_dates[0],
                "holding_end": hold_dates[-1],
                "holding_days": len(hold_dates),
                "optimizer_success": success,
                "optimizer_message": message,
                "shrinkage": shrinkage,
                "predicted_variance": predicted_variance,
            }

            if not success or weights is None:
                row.update(
                    realized_variance=np.nan,
                    abs_log_variance_error=np.nan,
                    turnover=np.nan,
                    max_weight=np.nan,
                    effective_assets=np.nan,
                    concentration=np.nan,
                    n_at_cap=np.nan,
                    holding_return_gross=np.nan,
                )
                period_rows.append(row)
                drifted = None
                continue

            # Daily portfolio returns with buy-and-hold drifting weights.
            daily = np.empty(len(hold_dates))
            current = weights.copy()
            for t in range(len(hold_dates)):
                daily[t] = float(current @ hold[t])
                current = drift_weights(current, hold[t : t + 1])
            end_drifted = current

            if drifted is None:
                turnover = 1.0  # initial formation from cash
            else:
                turnover = one_way_turnover(weights, drifted)

            realized_variance = (
                float(np.var(daily, ddof=1)) if len(daily) > 1 else float("nan")
            )
            row.update(
                realized_variance=realized_variance,
                abs_log_variance_error=absolute_log_variance_error(
                    realized_variance, predicted_variance
                ),
                turnover=turnover,
                max_weight=float(weights.max()),
                effective_assets=effective_number_of_assets(weights),
                concentration=weight_concentration(weights),
                n_at_cap=int(np.sum(weights >= max_weight - 1e-8)),
                holding_return_gross=float(np.prod(1.0 + daily) - 1.0),
            )
            period_rows.append(row)
            weight_frames[strategy][decision] = weights

            for date, ret in zip(hold_dates, daily):
                gross_series[strategy][date] = float(ret)
            for bps in cost_bps_list:
                cost = transaction_cost(turnover, bps)
                net = daily.copy()
                # Cost is paid at the rebalance, before the holding period.
                net[0] = (1.0 - cost) * (1.0 + net[0]) - 1.0
                for date, ret in zip(hold_dates, net):
                    net_series[bps][strategy][date] = float(ret)

            drifted = end_drifted

    periods = pd.DataFrame(period_rows)
    daily_gross = pd.DataFrame(gross_series).sort_index()
    daily_net = {
        bps: pd.DataFrame(series).sort_index() for bps, series in net_series.items()
    }
    weights = {
        s: pd.DataFrame.from_dict(frame, orient="index", columns=returns.columns)
        for s, frame in weight_frames.items()
    }
    return BacktestResult(
        periods=periods, daily_gross=daily_gross, daily_net=daily_net, weights=weights
    )
