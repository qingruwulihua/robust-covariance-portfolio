import numpy as np
import pytest

from robust_covariance.estimators import estimate_covariance
from robust_covariance.optimize import minimum_variance_weights

rng = np.random.default_rng(0)
RETURNS = rng.normal(0.0, 0.01, size=(252, 20))


@pytest.mark.parametrize("method", ["sample", "ledoit_wolf", "oas"])
def test_covariance_shape_symmetry_psd(method):
    cov, shrinkage = estimate_covariance(RETURNS, method)
    assert cov.shape == (20, 20)
    assert np.allclose(cov, cov.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    assert eigenvalues.min() >= -1e-12
    if method == "sample":
        assert np.isnan(shrinkage)
    else:
        assert 0.0 <= shrinkage <= 1.0


def test_covariance_rejects_nan_and_unknown_method():
    bad = RETURNS.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        estimate_covariance(bad, "sample")
    with pytest.raises(ValueError):
        estimate_covariance(RETURNS, "not_a_method")


def test_minimum_variance_constraints():
    cov, _ = estimate_covariance(RETURNS, "ledoit_wolf")
    result = minimum_variance_weights(cov, max_weight=0.10)
    assert result.success
    w = result.weights
    assert w.sum() == pytest.approx(1.0, abs=1e-8)
    assert w.min() >= 0.0
    assert w.max() <= 0.10 + 1e-10
    # Objective must beat (or match) equal weights.
    equal = np.full(20, 1 / 20)
    assert result.objective <= float(equal @ cov @ equal) + 1e-12


def test_minimum_variance_infeasible_cap():
    cov, _ = estimate_covariance(RETURNS, "sample")
    with pytest.raises(ValueError):
        minimum_variance_weights(cov, max_weight=0.01)  # 0.01 * 20 < 1
