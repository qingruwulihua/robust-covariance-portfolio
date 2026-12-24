import numpy as np
import pytest

from robust_covariance.backtest import month_end_decision_dates, run_backtest
from robust_covariance.data import make_synthetic_returns


@pytest.fixture(scope="module")
def returns():
    # Synthetic data are used ONLY to test the pipeline mechanics.
    return make_synthetic_returns(n_days=900, n_assets=49, seed=3)


@pytest.fixture(scope="module")
def result(returns):
    return run_backtest(returns, estimation_window=252, max_weight=0.10)


def test_decision_dates_are_month_ends(returns):
    decisions = month_end_decision_dates(returns.index)
    for decision in decisions:
        same_month = returns.index[
            (returns.index.year == decision.year)
            & (returns.index.month == decision.month)
        ]
        assert decision == same_month.max()


def test_no_lookahead_weights_ignore_future_returns(returns, result):
    """Perturbing holding-period returns must not change decision weights."""
    first_decision = result.periods["decision_date"].min()
    perturbed = returns.copy()
    future = perturbed.index > first_decision
    perturbed.loc[future] = perturbed.loc[future] * -3.0 + 0.05
    rerun = run_backtest(perturbed, estimation_window=252, max_weight=0.10)
    for strategy in result.weights:
        original = result.weights[strategy].loc[first_decision].to_numpy()
        changed = rerun.weights[strategy].loc[first_decision].to_numpy()
        assert np.allclose(original, changed), strategy


def test_estimation_window_requirement(returns, result):
    first_decision = result.periods["decision_date"].min()
    position = returns.index.get_loc(first_decision)
    assert position + 1 >= 252
    # Holding starts strictly after the decision date.
    assert (result.periods["holding_start"] > result.periods["decision_date"]).all()


def test_period_records_and_cost_ordering(result):
    periods = result.periods
    assert set(periods["strategy"]) == {
        "sample",
        "ledoit_wolf",
        "oas",
        "equal_weight",
    }
    assert periods["optimizer_success"].all()
    # Higher costs can never improve cumulative net wealth.
    for strategy in periods["strategy"].unique():
        wealth = {}
        for bps in (0, 5, 10):
            daily = result.daily_net[bps][strategy].dropna()
            wealth[bps] = float(np.prod(1.0 + daily))
        assert wealth[0] >= wealth[5] >= wealth[10]
    # Initial formation turnover convention.
    first = periods.sort_values("decision_date").groupby("strategy").first()
    assert (first["turnover"] == 1.0).all()


def test_backtest_rejects_missing_values(returns):
    bad = returns.copy()
    bad.iloc[300, 0] = np.nan
    with pytest.raises(ValueError):
        run_backtest(bad)
