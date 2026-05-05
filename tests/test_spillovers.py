"""
Tests for spillover metrics computation.
"""

import numpy as np
import pytest

from src.connectedness.spillovers import (
    SpilloverMetrics,
    build_spillover_surfaces,
    compute_spillovers,
)


def make_gfevd(off_diag: float = 0.3) -> np.ndarray:
    """Create a valid 2x2 row-normalized GFEVD matrix."""
    gfevd = np.array([
        [1 - off_diag, off_diag],
        [off_diag, 1 - off_diag],
    ])
    return gfevd


class TestComputeSpillovers:
    """Tests for compute_spillovers function."""

    def test_returns_spillover_metrics(self):
        """Should return SpilloverMetrics object."""
        gfevd = make_gfevd(0.3)
        metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
        assert isinstance(metrics, SpilloverMetrics)

    def test_tau_stored(self):
        """Tau should be stored correctly."""
        gfevd = make_gfevd(0.3)
        metrics = compute_spillovers(gfevd, tau=(0.3, 0.7))
        assert metrics.tau == (0.3, 0.7)

    def test_net_vix_plus_net_ret_equals_zero(self):
        """NET_VIX + NET_ret should equal zero (bivariate system property)."""
        for off_diag in [0.1, 0.3, 0.5]:
            gfevd = make_gfevd(off_diag)
            metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
            net_sum = metrics.net_vix + metrics.net_ret
            assert abs(net_sum) < 1e-10, f"NET sum = {net_sum} for off_diag={off_diag}"

    def test_symmetric_gfevd_gives_zero_net(self):
        """Symmetric GFEVD should give zero net spillovers."""
        gfevd = make_gfevd(0.3)  # symmetric
        metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
        assert abs(metrics.net_vix) < 1e-10
        assert abs(metrics.net_ret) < 1e-10

    def test_asymmetric_gfevd_gives_nonzero_net(self):
        """Asymmetric GFEVD should give non-zero net spillovers."""
        gfevd = np.array([[0.6, 0.4], [0.2, 0.8]])  # asymmetric, rows sum to 1
        metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
        assert abs(metrics.net_vix) > 1e-10

    def test_total_spillover_range(self):
        """Total spillover should be between 0 and 100."""
        for off_diag in [0.0, 0.1, 0.3, 0.5]:
            gfevd = make_gfevd(off_diag)
            metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
            assert 0 <= metrics.total_spillover <= 100 + 1e-10, \
                f"TSI = {metrics.total_spillover} out of [0, 100]"

    def test_zero_off_diagonal_gives_zero_spillover(self):
        """Identity GFEVD should give zero total spillover."""
        gfevd = np.eye(2)
        metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
        assert abs(metrics.total_spillover) < 1e-10

    def test_to_from_relationship(self):
        """TO_VIX should equal FROM_ret and vice versa in bivariate system."""
        gfevd = np.array([[0.7, 0.3], [0.4, 0.6]])
        metrics = compute_spillovers(gfevd, tau=(0.5, 0.5))
        # In bivariate: TO_VIX = gfevd[1,0] = FROM_ret
        assert abs(metrics.to_vix - metrics.from_ret) < 1e-10
        assert abs(metrics.to_ret - metrics.from_vix) < 1e-10


class TestBuildSpilloverSurfaces:
    """Tests for build_spillover_surfaces function."""

    def test_returns_correct_keys(self):
        """Should return dict with expected keys."""
        quantile_grid = [0.1, 0.5, 0.9]
        window_spillovers = []
        surfaces = build_spillover_surfaces(window_spillovers, quantile_grid)
        expected_keys = {"total_spillover", "net_vix", "net_ret", "to_vix", "from_vix"}
        assert set(surfaces.keys()) == expected_keys

    def test_surface_shape(self):
        """Surfaces should have shape (Q, Q)."""
        quantile_grid = [0.1, 0.5, 0.9]
        Q = len(quantile_grid)
        window_spillovers = []
        surfaces = build_spillover_surfaces(window_spillovers, quantile_grid)
        for key, arr in surfaces.items():
            assert arr.shape == (Q, Q), f"{key} shape {arr.shape} != ({Q}, {Q})"

    def test_averaging_over_windows(self):
        """Surfaces should be averages over windows."""
        quantile_grid = [0.5]
        gfevd1 = make_gfevd(0.2)
        gfevd2 = make_gfevd(0.4)
        m1 = compute_spillovers(gfevd1, tau=(0.5, 0.5))
        m2 = compute_spillovers(gfevd2, tau=(0.5, 0.5))

        window_spillovers = [
            {(0.5, 0.5): m1},
            {(0.5, 0.5): m2},
        ]
        surfaces = build_spillover_surfaces(window_spillovers, quantile_grid)
        expected_ts = (m1.total_spillover + m2.total_spillover) / 2
        assert abs(surfaces["total_spillover"][0, 0] - expected_ts) < 1e-10

    def test_empty_windows_gives_zeros(self):
        """Empty window list should give zero surfaces."""
        quantile_grid = [0.1, 0.5, 0.9]
        surfaces = build_spillover_surfaces([], quantile_grid)
        for arr in surfaces.values():
            np.testing.assert_array_equal(arr, np.zeros((3, 3)))

    def test_none_metrics_skipped(self):
        """None metrics should be skipped in averaging."""
        quantile_grid = [0.5]
        gfevd = make_gfevd(0.3)
        m = compute_spillovers(gfevd, tau=(0.5, 0.5))
        window_spillovers = [
            {(0.5, 0.5): m},
            {(0.5, 0.5): None},  # None should be skipped
        ]
        surfaces = build_spillover_surfaces(window_spillovers, quantile_grid)
        # Should equal m's values (only 1 valid window)
        assert abs(surfaces["total_spillover"][0, 0] - m.total_spillover) < 1e-10
