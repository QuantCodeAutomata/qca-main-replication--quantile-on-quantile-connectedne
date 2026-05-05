"""
Tests for bivariate QVAR estimation.
"""

import numpy as np
import pytest

from src.models.qvar import QVARResult, estimate_qvar, estimate_qvar_all_quantiles


def generate_bivariate_data(T: int = 300, seed: int = 42) -> np.ndarray:
    """Generate synthetic bivariate time series for testing."""
    np.random.seed(seed)
    data = np.zeros((T, 2))
    for t in range(1, T):
        data[t, 0] = 0.6 * data[t - 1, 0] + np.random.randn() * 2.0  # VIX-like
        data[t, 1] = -0.3 * data[t - 1, 0] + 0.4 * data[t - 1, 1] + np.random.randn()
    return data


class TestEstimateQVAR:
    """Tests for estimate_qvar function."""

    def test_returns_qvar_result(self):
        """Should return a QVARResult object."""
        data = generate_bivariate_data()
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=1)
        assert result is not None
        assert isinstance(result, QVARResult)

    def test_tau_stored_correctly(self):
        """Tau values should be stored in result."""
        data = generate_bivariate_data()
        result = estimate_qvar(data, tau_vix=0.3, tau_ret=0.7, p=1)
        assert result is not None
        assert result.tau == (0.3, 0.7)

    def test_lag_stored_correctly(self):
        """Lag p should be stored in result."""
        data = generate_bivariate_data()
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=2)
        assert result is not None
        assert result.p == 2

    def test_b_matrices_shape(self):
        """B matrices should have correct shape (K, K) = (2, 2)."""
        data = generate_bivariate_data()
        for p in [1, 2, 3]:
            result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=p)
            assert result is not None
            assert len(result.B_matrices) == p
            for B in result.B_matrices:
                assert B.shape == (2, 2), f"B matrix shape {B.shape} != (2, 2)"

    def test_mu_shape(self):
        """Intercept vector should have shape (2,)."""
        data = generate_bivariate_data()
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=1)
        assert result is not None
        assert result.mu.shape == (2,)

    def test_h_matrix_shape(self):
        """H matrix should have shape (2, 2)."""
        data = generate_bivariate_data()
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=1)
        assert result is not None
        assert result.H.shape == (2, 2)

    def test_h_matrix_positive_definite(self):
        """H matrix should be positive semi-definite."""
        data = generate_bivariate_data()
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=1)
        assert result is not None
        eigenvalues = np.linalg.eigvalsh(result.H)
        assert np.all(eigenvalues >= -1e-8), f"H not PSD: eigenvalues = {eigenvalues}"

    def test_residuals_shape(self):
        """Residuals should have shape (T-p, 2)."""
        T = 300
        data = generate_bivariate_data(T=T)
        p = 2
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=p)
        assert result is not None
        assert result.residuals.shape == (T - p, 2)

    def test_n_obs_correct(self):
        """n_obs should equal T - p."""
        T = 300
        data = generate_bivariate_data(T=T)
        p = 1
        result = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=p)
        assert result is not None
        assert result.n_obs == T - p

    def test_extreme_quantiles(self):
        """Should handle extreme quantiles (0.1, 0.9) without crashing."""
        data = generate_bivariate_data()
        for tau_vix, tau_ret in [(0.1, 0.9), (0.9, 0.1), (0.1, 0.1), (0.9, 0.9)]:
            result = estimate_qvar(data, tau_vix=tau_vix, tau_ret=tau_ret, p=1)
            # Should not raise; result may be None if convergence fails
            assert result is None or isinstance(result, QVARResult)

    def test_all_quantile_grid(self):
        """Should estimate for all 81 quantile pairs."""
        data = generate_bivariate_data(T=300)
        quantile_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        results = estimate_qvar_all_quantiles(data, quantile_grid, max_lag=2)
        assert len(results) == 81
        # At least some should succeed
        n_success = sum(1 for r in results.values() if r is not None)
        assert n_success > 50, f"Only {n_success}/81 quantile pairs succeeded"
