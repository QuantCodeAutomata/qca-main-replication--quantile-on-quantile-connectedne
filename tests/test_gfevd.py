"""
Tests for Generalized Forecast Error Variance Decomposition (GFEVD).
"""

import numpy as np
import pytest

from src.connectedness.gfevd import compute_gfevd, compute_ma_coefficients
from src.models.qvar import QVARResult, estimate_qvar


def make_qvar_result(
    B1: np.ndarray = None,
    H: np.ndarray = None,
    tau: tuple = (0.5, 0.5),
) -> QVARResult:
    """Create a synthetic QVARResult for testing."""
    if B1 is None:
        B1 = np.array([[0.5, -0.1], [0.2, 0.3]])
    if H is None:
        H = np.array([[1.0, 0.2], [0.2, 0.5]])
    return QVARResult(
        tau=tau,
        p=1,
        B_matrices=[B1],
        mu=np.zeros(2),
        H=H,
        residuals=np.random.randn(100, 2),
        n_obs=100,
        converged=True,
    )


class TestComputeMACoefficients:
    """Tests for MA coefficient computation."""

    def test_a0_is_identity(self):
        """A_0 should always be the identity matrix."""
        B1 = np.array([[0.5, 0.1], [0.2, 0.3]])
        A_mats = compute_ma_coefficients([B1], F=4)
        np.testing.assert_array_almost_equal(A_mats[0], np.eye(2))

    def test_a1_equals_b1(self):
        """For VAR(1), A_1 = B_1."""
        B1 = np.array([[0.5, 0.1], [0.2, 0.3]])
        A_mats = compute_ma_coefficients([B1], F=4)
        np.testing.assert_array_almost_equal(A_mats[1], B1)

    def test_a2_for_var1(self):
        """For VAR(1), A_2 = B_1^2."""
        B1 = np.array([[0.5, 0.1], [0.2, 0.3]])
        A_mats = compute_ma_coefficients([B1], F=4)
        np.testing.assert_array_almost_equal(A_mats[2], B1 @ B1)

    def test_correct_number_of_matrices(self):
        """Should return exactly F matrices."""
        B1 = np.array([[0.3, 0.1], [0.1, 0.4]])
        for F in [1, 4, 8]:
            A_mats = compute_ma_coefficients([B1], F=F)
            assert len(A_mats) == F

    def test_var2_recursion(self):
        """Test VAR(2) MA recursion: A_2 = B_1*A_1 + B_2*A_0."""
        B1 = np.array([[0.5, 0.1], [0.2, 0.3]])
        B2 = np.array([[0.1, 0.05], [0.05, 0.1]])
        A_mats = compute_ma_coefficients([B1, B2], F=4)
        # A_2 = B_1 * A_1 + B_2 * A_0 = B_1 * B_1 + B_2 * I
        expected_A2 = B1 @ B1 + B2 @ np.eye(2)
        np.testing.assert_array_almost_equal(A_mats[2], expected_A2)


class TestComputeGFEVD:
    """Tests for GFEVD computation."""

    def test_returns_2x2_matrix(self):
        """GFEVD should return a 2x2 matrix."""
        qvar = make_qvar_result()
        gfevd = compute_gfevd(qvar, F=4)
        assert gfevd is not None
        assert gfevd.shape == (2, 2)

    def test_rows_sum_to_one(self):
        """Row-normalized GFEVD rows should sum to 1."""
        qvar = make_qvar_result()
        gfevd = compute_gfevd(qvar, F=4)
        assert gfevd is not None
        row_sums = gfevd.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(2), atol=1e-6)

    def test_all_entries_nonnegative(self):
        """All GFEVD entries should be non-negative."""
        qvar = make_qvar_result()
        gfevd = compute_gfevd(qvar, F=4)
        assert gfevd is not None
        assert np.all(gfevd >= -1e-10), f"Negative GFEVD entries: {gfevd}"

    def test_all_entries_at_most_one(self):
        """All GFEVD entries should be <= 1."""
        qvar = make_qvar_result()
        gfevd = compute_gfevd(qvar, F=4)
        assert gfevd is not None
        assert np.all(gfevd <= 1.0 + 1e-10), f"GFEVD entries > 1: {gfevd}"

    def test_none_input_returns_none(self):
        """None input should return None."""
        result = compute_gfevd(None, F=4)
        assert result is None

    def test_identity_b_matrix(self):
        """With B=0 (no dynamics), GFEVD should reflect only H structure."""
        B1 = np.zeros((2, 2))
        H = np.array([[2.0, 0.0], [0.0, 1.0]])
        qvar = make_qvar_result(B1=B1, H=H)
        gfevd = compute_gfevd(qvar, F=4)
        assert gfevd is not None
        # Rows should sum to 1
        np.testing.assert_allclose(gfevd.sum(axis=1), np.ones(2), atol=1e-6)

    def test_diagonal_h_gives_diagonal_gfevd(self):
        """With diagonal H and B=0, GFEVD should be identity (own-variance only)."""
        B1 = np.zeros((2, 2))
        H = np.diag([1.0, 1.0])
        qvar = make_qvar_result(B1=B1, H=H)
        gfevd = compute_gfevd(qvar, F=4)
        assert gfevd is not None
        # With no dynamics and diagonal H, each variable explains only itself
        np.testing.assert_allclose(gfevd, np.eye(2), atol=1e-6)

    def test_different_horizons(self):
        """GFEVD should work for different forecast horizons."""
        qvar = make_qvar_result()
        for F in [1, 2, 4, 8]:
            gfevd = compute_gfevd(qvar, F=F)
            assert gfevd is not None
            np.testing.assert_allclose(gfevd.sum(axis=1), np.ones(2), atol=1e-6)

    def test_with_real_qvar_estimate(self):
        """Test GFEVD with a real QVAR estimate."""
        np.random.seed(42)
        T = 300
        data = np.zeros((T, 2))
        for t in range(1, T):
            data[t, 0] = 0.6 * data[t - 1, 0] + np.random.randn() * 2.0
            data[t, 1] = -0.3 * data[t - 1, 0] + np.random.randn()

        qvar = estimate_qvar(data, tau_vix=0.5, tau_ret=0.5, p=1)
        if qvar is not None:
            gfevd = compute_gfevd(qvar, F=4)
            assert gfevd is not None
            np.testing.assert_allclose(gfevd.sum(axis=1), np.ones(2), atol=1e-5)
