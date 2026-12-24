import numpy as np
import pytest

from robust_covariance.metrics import (
    absolute_log_variance_error,
    drift_weights,
    effective_number_of_assets,
    max_drawdown,
    one_way_turnover,
    transaction_cost,
    weight_concentration,
)


def test_drift_weights_buy_and_hold():
    w = np.array([0.5, 0.5])
    holding = np.array([[0.10, 0.0], [0.0, 0.0]])  # asset 1 gains 10%
    drifted = drift_weights(w, holding)
    assert drifted[0] == pytest.approx(0.55 / 1.05)
    assert drifted[1] == pytest.approx(0.50 / 1.05)
    assert drifted.sum() == pytest.approx(1.0)


def test_turnover_and_cost():
    target = np.array([0.6, 0.4])
    drifted = np.array([0.5, 0.5])
    assert one_way_turnover(target, drifted) == pytest.approx(0.10)
    assert one_way_turnover(target, target) == pytest.approx(0.0)
    # 10 bps on 10% one-way turnover = 1 bp of portfolio value.
    assert transaction_cost(0.10, 10) == pytest.approx(0.0001)
    assert transaction_cost(0.10, 0) == 0.0


def test_primary_metric():
    assert absolute_log_variance_error(0.0004, 0.0004) == pytest.approx(0.0)
    assert absolute_log_variance_error(0.0008, 0.0004) == pytest.approx(np.log(2))
    assert np.isnan(absolute_log_variance_error(0.0, 0.0004))


def test_concentration_metrics():
    equal = np.full(49, 1 / 49)
    assert effective_number_of_assets(equal) == pytest.approx(49.0)
    assert weight_concentration(equal) == pytest.approx(1 / 49)
    single = np.array([1.0, 0.0, 0.0])
    assert effective_number_of_assets(single) == pytest.approx(1.0)


def test_max_drawdown():
    returns = np.array([0.10, -0.50, 0.20])  # wealth 1.1 -> 0.55 -> 0.66
    assert max_drawdown(returns) == pytest.approx(-0.50)
