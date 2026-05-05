"""
Tests for data loading and preprocessing utilities.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.loader import (
    align_vix_country,
    compute_descriptive_stats,
    compute_log_returns,
)


class TestComputeLogReturns:
    """Tests for log return computation."""

    def test_basic_computation(self):
        """Test basic log return computation."""
        prices = pd.Series([100.0, 110.0, 99.0, 105.0])
        returns = compute_log_returns(prices, scale=1.0)
        expected = np.log(prices).diff().dropna()
        pd.testing.assert_series_equal(returns, expected)

    def test_scale_100(self):
        """Test that scale=100 multiplies returns by 100."""
        prices = pd.Series([100.0, 110.0, 99.0])
        ret_1 = compute_log_returns(prices, scale=1.0)
        ret_100 = compute_log_returns(prices, scale=100.0)
        pd.testing.assert_series_equal(ret_100, ret_1 * 100)

    def test_first_observation_dropped(self):
        """First observation (NaN) should be dropped."""
        prices = pd.Series([100.0, 110.0, 99.0, 105.0])
        returns = compute_log_returns(prices)
        assert len(returns) == len(prices) - 1

    def test_no_nan_in_output(self):
        """Output should have no NaN values."""
        prices = pd.Series([100.0, 110.0, 99.0, 105.0, 108.0])
        returns = compute_log_returns(prices)
        assert not returns.isna().any()

    def test_constant_prices_give_zero_returns(self):
        """Constant prices should give zero returns."""
        prices = pd.Series([100.0] * 10)
        returns = compute_log_returns(prices, scale=1.0)
        np.testing.assert_array_almost_equal(returns.values, np.zeros(9))

    def test_with_datetime_index(self):
        """Should work with datetime index."""
        dates = pd.date_range("2020-01-01", periods=5, freq="W")
        prices = pd.Series([100.0, 102.0, 98.0, 105.0, 103.0], index=dates)
        returns = compute_log_returns(prices)
        assert len(returns) == 4
        assert isinstance(returns.index, pd.DatetimeIndex)


class TestAlignVIXCountry:
    """Tests for VIX-country alignment."""

    def test_basic_alignment(self):
        """Test basic alignment on common dates."""
        dates1 = pd.date_range("2020-01-01", periods=10, freq="W")
        dates2 = pd.date_range("2020-01-08", periods=8, freq="W")
        vix = pd.Series(np.random.randn(10) + 20, index=dates1)
        ret = pd.Series(np.random.randn(8), index=dates2)
        vix_aligned, ret_aligned = align_vix_country(vix, ret)
        assert len(vix_aligned) == len(ret_aligned)
        assert vix_aligned.index.equals(ret_aligned.index)

    def test_no_nan_after_alignment(self):
        """Aligned series should have no NaN values."""
        dates = pd.date_range("2020-01-01", periods=20, freq="W")
        vix = pd.Series(np.random.randn(20) + 20, index=dates)
        ret = pd.Series(np.random.randn(20), index=dates)
        vix_aligned, ret_aligned = align_vix_country(vix, ret)
        assert not vix_aligned.isna().any()
        assert not ret_aligned.isna().any()

    def test_common_dates_only(self):
        """Result should only contain common dates."""
        dates1 = pd.date_range("2020-01-01", periods=10, freq="W")
        dates2 = pd.date_range("2020-03-01", periods=10, freq="W")
        vix = pd.Series(np.random.randn(10) + 20, index=dates1)
        ret = pd.Series(np.random.randn(10), index=dates2)
        vix_aligned, ret_aligned = align_vix_country(vix, ret)
        # Overlap: dates1 ends ~2020-03-04, dates2 starts 2020-03-01
        assert len(vix_aligned) <= 10
        assert len(ret_aligned) <= 10


class TestComputeDescriptiveStats:
    """Tests for descriptive statistics computation."""

    def test_returns_dataframe(self):
        """Should return a DataFrame."""
        dates = pd.date_range("2000-01-01", periods=500, freq="W")
        returns = {"Country1": pd.Series(np.random.randn(500), index=dates)}
        stats = compute_descriptive_stats(returns)
        assert isinstance(stats, pd.DataFrame)

    def test_expected_columns(self):
        """Should have expected columns."""
        dates = pd.date_range("2000-01-01", periods=500, freq="W")
        returns = {"Country1": pd.Series(np.random.randn(500), index=dates)}
        stats = compute_descriptive_stats(returns)
        expected_cols = ["Mean", "Max", "Min", "Std", "Skewness", "Kurtosis",
                         "JB_stat", "JB_pval", "ADF_stat", "ADF_pval", "N_obs"]
        for col in expected_cols:
            assert col in stats.columns, f"Missing column: {col}"

    def test_normal_data_jb_pval(self):
        """Normal data should have high JB p-value."""
        np.random.seed(42)
        dates = pd.date_range("2000-01-01", periods=1000, freq="W")
        returns = {"Normal": pd.Series(np.random.randn(1000), index=dates)}
        stats = compute_descriptive_stats(returns)
        # Normal data should not reject normality at 1% level
        assert stats.loc["Normal", "JB_pval"] > 0.01

    def test_stationary_series_adf(self):
        """Stationary series should have significant ADF test."""
        np.random.seed(42)
        dates = pd.date_range("2000-01-01", periods=500, freq="W")
        # White noise is stationary
        returns = {"WN": pd.Series(np.random.randn(500), index=dates)}
        stats = compute_descriptive_stats(returns)
        # ADF should reject unit root at 5% level
        assert stats.loc["WN", "ADF_pval"] < 0.05

    def test_std_positive(self):
        """Standard deviation should be positive."""
        dates = pd.date_range("2000-01-01", periods=100, freq="W")
        returns = {"Series": pd.Series(np.random.randn(100), index=dates)}
        stats = compute_descriptive_stats(returns)
        assert stats.loc["Series", "Std"] > 0

    def test_max_greater_than_min(self):
        """Max should be greater than min."""
        dates = pd.date_range("2000-01-01", periods=100, freq="W")
        returns = {"Series": pd.Series(np.random.randn(100), index=dates)}
        stats = compute_descriptive_stats(returns)
        assert stats.loc["Series", "Max"] > stats.loc["Series", "Min"]

    def test_multiple_countries(self):
        """Should handle multiple countries."""
        dates = pd.date_range("2000-01-01", periods=200, freq="W")
        returns = {
            f"Country{i}": pd.Series(np.random.randn(200), index=dates)
            for i in range(5)
        }
        stats = compute_descriptive_stats(returns)
        assert len(stats) == 5

    def test_with_vix_series(self):
        """Should include VIX series when provided."""
        dates = pd.date_range("2000-01-01", periods=200, freq="W")
        returns = {"Country1": pd.Series(np.random.randn(200), index=dates)}
        vix = pd.Series(np.abs(np.random.randn(200)) * 10 + 15, index=dates)
        stats = compute_descriptive_stats(returns, vix_series=vix)
        assert "VIX" in stats.index
