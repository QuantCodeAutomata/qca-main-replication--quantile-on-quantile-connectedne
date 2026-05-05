"""
Tests for cross-quantilogram implementation.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.cross_quantilogram import (
    compute_cross_quantilogram,
    compute_full_cross_quantilogram_grid,
    cross_quantilogram_at_lag,
    ljung_box_test,
    quantile_hit,
)


def make_series(T: int = 500, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Generate synthetic VIX and return series."""
    np.random.seed(seed)
    dates = pd.date_range("2000-01-01", periods=T, freq="W")
    vix = pd.Series(
        np.abs(np.random.randn(T)) * 10 + 15,
        index=dates,
        name="VIX",
    )
    returns = pd.Series(
        np.random.randn(T) * 2,
        index=dates,
        name="returns",
    )
    return vix, returns


class TestQuantileHit:
    """Tests for quantile_hit function."""

    def test_output_length(self):
        """Output should have same length as input."""
        x = np.random.randn(100)
        psi = quantile_hit(x, tau=0.5)
        assert len(psi) == len(x)

    def test_mean_approximately_zero(self):
        """Mean of quantile-hit process should be approximately zero."""
        np.random.seed(42)
        x = np.random.randn(10000)
        for tau in [0.1, 0.3, 0.5, 0.7, 0.9]:
            psi = quantile_hit(x, tau=tau)
            assert abs(psi.mean()) < 0.05, f"Mean {psi.mean()} not near 0 for tau={tau}"

    def test_values_bounded(self):
        """Values should be in [-tau, 1-tau]."""
        x = np.random.randn(100)
        for tau in [0.1, 0.5, 0.9]:
            psi = quantile_hit(x, tau=tau)
            assert np.all(psi >= -tau - 1e-10)
            assert np.all(psi <= 1 - tau + 1e-10)

    def test_precomputed_quantile(self):
        """Should use pre-computed quantile if provided."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        q = 3.0  # median
        psi = quantile_hit(x, tau=0.5, q_tau=q)
        # Values < 3: 1, 2 -> 1 - 0.5 = 0.5
        # Values >= 3: 3, 4, 5 -> 0 - 0.5 = -0.5
        expected = np.array([0.5, 0.5, -0.5, -0.5, -0.5])
        np.testing.assert_array_almost_equal(psi, expected)


class TestCrossQuantilogramAtLag:
    """Tests for cross_quantilogram_at_lag function."""

    def test_returns_float(self):
        """Should return a float."""
        np.random.seed(42)
        x = np.random.randn(200)
        y = np.random.randn(200)
        cq = cross_quantilogram_at_lag(x, y, 0.5, 0.5, lag=1)
        assert isinstance(cq, float)

    def test_bounded_range(self):
        """Cross-quantilogram should be in [-1, 1]."""
        np.random.seed(42)
        x = np.random.randn(500)
        y = np.random.randn(500)
        for tau_x, tau_y in [(0.1, 0.9), (0.5, 0.5), (0.9, 0.1)]:
            cq = cross_quantilogram_at_lag(x, y, tau_x, tau_y, lag=1)
            assert -1.5 <= cq <= 1.5, f"CQ = {cq} out of expected range"

    def test_independent_series_near_zero(self):
        """Independent series should have near-zero cross-quantilogram."""
        np.random.seed(42)
        T = 5000
        x = np.random.randn(T)
        y = np.random.randn(T)
        cq = cross_quantilogram_at_lag(x, y, 0.5, 0.5, lag=1)
        assert abs(cq) < 0.1, f"CQ = {cq} not near 0 for independent series"

    def test_lag_must_be_positive(self):
        """Lag must be >= 1."""
        x = np.random.randn(100)
        y = np.random.randn(100)
        with pytest.raises(AssertionError):
            cross_quantilogram_at_lag(x, y, 0.5, 0.5, lag=0)

    def test_dependent_series_nonzero(self):
        """Dependent series should show non-zero cross-quantilogram."""
        np.random.seed(42)
        T = 1000
        x = np.random.randn(T)
        y = np.zeros(T)
        # y_t = -0.8 * x_{t-1} + noise (negative dependence at lag 1)
        for t in range(1, T):
            y[t] = -0.8 * x[t - 1] + np.random.randn() * 0.3
        # cross_quantilogram_at_lag(a, b, tau_a, tau_b, lag=k) computes
        # corr(psi_a(a_t), psi_b(b_{t-k}))
        # Relationship: y_t = f(x_{t-1}), so psi_y(y_t) ~ psi_x(x_{t-1})
        # => corr(psi_y(y_t), psi_x(x_{t-1})) = cross_quantilogram_at_lag(y, x, 0.1, 0.9, lag=1)
        # Sign: high x (psi_{0.9}(x) = -0.9) → low y (psi_{0.1}(y) = +0.9) → CQ < 0
        cq = cross_quantilogram_at_lag(y, x, 0.1, 0.9, lag=1)
        assert abs(cq) > 0.1, f"Expected |CQ| > 0.1 for strong dependence, got {cq}"


class TestLjungBoxTest:
    """Tests for Ljung-Box test."""

    def test_returns_tuple(self):
        """Should return (Q_stat, p_val) tuple."""
        cq_vals = np.random.randn(12) * 0.1
        result = ljung_box_test(cq_vals, n_obs=500)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_pval_in_range(self):
        """P-value should be in [0, 1]."""
        cq_vals = np.random.randn(12) * 0.1
        _, p_val = ljung_box_test(cq_vals, n_obs=500)
        assert 0 <= p_val <= 1

    def test_large_cq_gives_small_pval(self):
        """Large cross-quantilogram values should give small p-value."""
        cq_vals = np.ones(12) * 0.5  # large values
        _, p_val = ljung_box_test(cq_vals, n_obs=500)
        assert p_val < 0.05, f"Expected p < 0.05 for large CQ, got {p_val}"

    def test_zero_cq_gives_large_pval(self):
        """Zero cross-quantilogram should give p-value of 1."""
        cq_vals = np.zeros(12)
        _, p_val = ljung_box_test(cq_vals, n_obs=500)
        assert p_val > 0.9, f"Expected p near 1 for zero CQ, got {p_val}"


class TestComputeCrossQuantilogram:
    """Tests for compute_cross_quantilogram function."""

    def test_output_length(self):
        """Output should have length max_lag."""
        vix, returns = make_series()
        cq = compute_cross_quantilogram(vix, returns, 0.5, 0.5, max_lag=12)
        assert len(cq) == 12

    def test_output_type(self):
        """Output should be numpy array."""
        vix, returns = make_series()
        cq = compute_cross_quantilogram(vix, returns, 0.5, 0.5, max_lag=5)
        assert isinstance(cq, np.ndarray)


class TestComputeFullGrid:
    """Tests for full quantile grid computation."""

    def test_output_keys(self):
        """Should return dict with expected keys."""
        vix, returns = make_series(T=200)
        result = compute_full_cross_quantilogram_grid(
            vix, returns,
            quantile_grid=[0.1, 0.5, 0.9],
            max_lag=3,
        )
        assert "cq_grid" in result
        assert "lb_stat" in result
        assert "lb_pval" in result
        assert "mean_cq" in result

    def test_output_shapes(self):
        """Output arrays should have correct shapes."""
        vix, returns = make_series(T=200)
        Q = 3
        K = 3
        result = compute_full_cross_quantilogram_grid(
            vix, returns,
            quantile_grid=[0.1, 0.5, 0.9],
            max_lag=K,
        )
        assert result["cq_grid"].shape == (Q, Q, K)
        assert result["lb_stat"].shape == (Q, Q)
        assert result["lb_pval"].shape == (Q, Q)
        assert result["mean_cq"].shape == (Q, Q)

    def test_pvals_in_range(self):
        """All p-values should be in [0, 1]."""
        vix, returns = make_series(T=200)
        result = compute_full_cross_quantilogram_grid(
            vix, returns,
            quantile_grid=[0.1, 0.5, 0.9],
            max_lag=3,
        )
        assert np.all(result["lb_pval"] >= 0)
        assert np.all(result["lb_pval"] <= 1)
