"""
Tests for rolling window QVAR connectedness engine.
"""

import numpy as np
import pandas as pd
import pytest

from src.connectedness.rolling_engine import (
    QUANTILE_GRID,
    run_rolling_connectedness,
)


def make_aligned_series(
    T: int = 400,
    seed: int = 42,
) -> tuple[pd.Series, pd.Series]:
    """Generate aligned VIX and return series for testing."""
    np.random.seed(seed)
    dates = pd.date_range("2000-01-01", periods=T, freq="W")
    vix = pd.Series(
        np.abs(np.random.randn(T)) * 5 + 15,
        index=dates,
        name="VIX",
    )
    returns = pd.Series(
        np.random.randn(T) * 2,
        index=dates,
        name="returns",
    )
    return vix, returns


class TestRunRollingConnectedness:
    """Tests for run_rolling_connectedness function."""

    def test_returns_dict_with_expected_keys(self):
        """Should return dict with expected surface keys."""
        vix, returns = make_aligned_series(T=200)
        surfaces = run_rolling_connectedness(
            vix, returns,
            window=50,
            quantile_grid=[0.1, 0.5, 0.9],
            forecast_horizon=4,
            max_lag=2,
            step=50,
        )
        expected_keys = {"total_spillover", "net_vix", "net_ret", "to_vix", "from_vix"}
        assert set(surfaces.keys()) == expected_keys

    def test_surface_shape(self):
        """Surfaces should have shape (Q, Q)."""
        vix, returns = make_aligned_series(T=200)
        Q = 3
        surfaces = run_rolling_connectedness(
            vix, returns,
            window=50,
            quantile_grid=[0.1, 0.5, 0.9],
            forecast_horizon=4,
            max_lag=2,
            step=50,
        )
        for key, arr in surfaces.items():
            assert arr.shape == (Q, Q), f"{key} shape {arr.shape} != ({Q}, {Q})"

    def test_total_spillover_nonnegative(self):
        """Total spillover should be non-negative."""
        vix, returns = make_aligned_series(T=200)
        surfaces = run_rolling_connectedness(
            vix, returns,
            window=50,
            quantile_grid=[0.1, 0.5, 0.9],
            forecast_horizon=4,
            max_lag=2,
            step=50,
        )
        assert np.all(surfaces["total_spillover"] >= -1e-8)

    def test_total_spillover_at_most_100(self):
        """Total spillover should be at most 100%."""
        vix, returns = make_aligned_series(T=200)
        surfaces = run_rolling_connectedness(
            vix, returns,
            window=50,
            quantile_grid=[0.1, 0.5, 0.9],
            forecast_horizon=4,
            max_lag=2,
            step=50,
        )
        assert np.all(surfaces["total_spillover"] <= 100 + 1e-8)

    def test_insufficient_data_returns_zeros(self):
        """Should return zero surfaces when data is insufficient."""
        vix, returns = make_aligned_series(T=50)
        surfaces = run_rolling_connectedness(
            vix, returns,
            window=252,  # window > T
            quantile_grid=[0.1, 0.5, 0.9],
            forecast_horizon=4,
            max_lag=2,
        )
        for arr in surfaces.values():
            np.testing.assert_array_equal(arr, np.zeros((3, 3)))

    def test_different_windows(self):
        """Should work with different window sizes."""
        vix, returns = make_aligned_series(T=300)
        for window in [50, 100]:
            surfaces = run_rolling_connectedness(
                vix, returns,
                window=window,
                quantile_grid=[0.5],
                forecast_horizon=4,
                max_lag=2,
                step=50,  # Limit windows for speed
            )
            assert surfaces["total_spillover"].shape == (1, 1)

    def test_full_quantile_grid(self):
        """Should work with full 9x9 quantile grid (small window for speed)."""
        vix, returns = make_aligned_series(T=200)
        surfaces = run_rolling_connectedness(
            vix, returns,
            window=50,
            quantile_grid=QUANTILE_GRID,
            forecast_horizon=4,
            max_lag=2,
            step=50,  # Only 3 windows for speed
        )
        assert surfaces["total_spillover"].shape == (9, 9)
