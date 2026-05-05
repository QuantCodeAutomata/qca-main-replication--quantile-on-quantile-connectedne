"""
Bivariate Quantile VAR (QVAR) estimation.

Implements equation-by-equation quantile regression for a bivariate system:
    x_t = mu(tau) + sum_{j=1}^p B_j(tau) x_{t-j} + u_t(tau)

where x_t = (VIX_t, r_{i,t})'.

Custom implementation — Context7 found no library equivalent for QVAR
(Gabauer-Stenfors quantile-on-quantile connectedness framework).

Reference: Gabauer & Stenfors (2023), adapted from Koenker & Bassett (1978)
quantile regression applied equation-by-equation.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from statsmodels.regression.quantile_regression import QuantReg

from src.models.lag_selection import build_lag_matrix, select_lag_bic

logger = logging.getLogger(__name__)


@dataclass
class QVARResult:
    """
    Container for QVAR estimation results at a given quantile pair.

    Attributes
    ----------
    tau : tuple[float, float]
        (tau_VIX, tau_return) quantile pair.
    p : int
        Selected lag length.
    B_matrices : list[np.ndarray]
        List of p coefficient matrices B_j(tau), each shape (2, 2).
        B_matrices[j-1] corresponds to lag j.
    mu : np.ndarray
        Intercept vector, shape (2,).
    H : np.ndarray
        Quantile-dependent error covariance matrix, shape (2, 2).
    residuals : np.ndarray
        Residual matrix, shape (T-p, 2).
    n_obs : int
        Number of observations used in estimation.
    converged : bool
        Whether both equations converged.
    """

    tau: tuple[float, float]
    p: int
    B_matrices: list[np.ndarray]
    mu: np.ndarray
    H: np.ndarray
    residuals: np.ndarray
    n_obs: int
    converged: bool = True


def estimate_qvar(
    data: np.ndarray,
    tau_vix: float,
    tau_ret: float,
    p: int,
    max_iter: int = 2000,
    p_tol: float = 1e-6,
) -> Optional[QVARResult]:
    """
    Estimate a bivariate QVAR(p) at quantile pair (tau_vix, tau_ret).

    Each equation is estimated separately via quantile regression:
      - Equation 1 (VIX): quantile tau_vix
      - Equation 2 (returns): quantile tau_ret

    Parameters
    ----------
    data : np.ndarray
        Shape (T, 2) array of [VIX_levels, returns].
    tau_vix : float
        Quantile for the VIX equation (0 < tau_vix < 1).
    tau_ret : float
        Quantile for the return equation (0 < tau_ret < 1).
    p : int
        Number of lags.
    max_iter : int
        Maximum iterations for quantile regression solver.
    p_tol : float
        Convergence tolerance.

    Returns
    -------
    QVARResult or None if estimation fails.
    """
    Y, X = build_lag_matrix(data, p)
    n_obs, K = Y.shape  # K=2

    taus = [tau_vix, tau_ret]
    coeffs = []  # list of coefficient vectors, one per equation
    residuals = np.zeros_like(Y)
    converged = True

    for eq in range(K):
        y_eq = Y[:, eq]
        tau_eq = taus[eq]

        # Try primary estimation
        fitted = None
        for attempt_tol in [p_tol, 1e-5, 1e-4]:
            try:
                model = QuantReg(y_eq, X)
                result = model.fit(
                    q=tau_eq,
                    max_iter=max_iter,
                    p_tol=attempt_tol,
                    vcov="iid",
                )
                fitted = result
                break
            except Exception as exc:
                logger.debug(
                    "QVAR eq %d tau=%.1f attempt tol=%.0e failed: %s",
                    eq,
                    tau_eq,
                    attempt_tol,
                    exc,
                )

        if fitted is None:
            logger.warning(
                "QVAR estimation failed for eq %d tau=%.1f, using OLS fallback.",
                eq,
                tau_eq,
            )
            # OLS fallback
            try:
                coeffs_ols, _, _, _ = np.linalg.lstsq(X, y_eq, rcond=None)
                coeffs.append(coeffs_ols)
                residuals[:, eq] = y_eq - X @ coeffs_ols
                converged = False
            except Exception:
                return None
        else:
            coeffs.append(fitted.params)
            residuals[:, eq] = y_eq - fitted.fittedvalues

    # Parse coefficients into intercept and B matrices
    # X layout: [1, y_{t-1}[0], y_{t-1}[1], y_{t-2}[0], y_{t-2}[1], ...]
    mu = np.array([coeffs[eq][0] for eq in range(K)])

    B_matrices = []
    for lag in range(p):
        # Columns for lag (lag+1): indices 1 + lag*K to 1 + (lag+1)*K
        start_col = 1 + lag * K
        B_lag = np.zeros((K, K))
        for eq in range(K):
            B_lag[eq, :] = coeffs[eq][start_col : start_col + K]
        B_matrices.append(B_lag)

    # Compute quantile-dependent error covariance matrix H(tau)
    # H = (1/n) * residuals.T @ residuals
    H = (residuals.T @ residuals) / n_obs

    # Ensure H is positive semi-definite (add small regularization if needed)
    min_eig = np.linalg.eigvalsh(H).min()
    if min_eig < 1e-10:
        H += np.eye(K) * (abs(min_eig) + 1e-10)

    return QVARResult(
        tau=(tau_vix, tau_ret),
        p=p,
        B_matrices=B_matrices,
        mu=mu,
        H=H,
        residuals=residuals,
        n_obs=n_obs,
        converged=converged,
    )


def estimate_qvar_all_quantiles(
    data: np.ndarray,
    quantile_grid: list[float],
    max_lag: int = 4,
) -> dict[tuple[float, float], Optional[QVARResult]]:
    """
    Estimate QVAR for all quantile pairs in the grid.

    Parameters
    ----------
    data : np.ndarray
        Shape (T, 2) array of [VIX_levels, returns].
    quantile_grid : list[float]
        List of quantile values, e.g. [0.1, 0.2, ..., 0.9].
    max_lag : int
        Maximum lag for BIC selection.

    Returns
    -------
    dict mapping (tau_vix, tau_ret) -> QVARResult or None.
    """
    # Select lag once per window using reference quantile
    p_opt = select_lag_bic(data, max_lag=max_lag)

    results: dict[tuple[float, float], Optional[QVARResult]] = {}
    for tau_vix in quantile_grid:
        for tau_ret in quantile_grid:
            result = estimate_qvar(data, tau_vix, tau_ret, p=p_opt)
            results[(tau_vix, tau_ret)] = result

    return results
