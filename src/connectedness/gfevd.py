"""
Generalized Forecast Error Variance Decomposition (GFEVD) for bivariate QVAR.

Implements the standard generalized FEVD (Pesaran & Shin 1998) adapted for
the quantile setting following Gabauer & Stenfors (2023).

Formula (paper Eq. adapted):
    phi_{ij,tau}(F) = [sum_{f=0}^{F-1} (e_i' A_f(tau) H(tau) e_j)^2]
                      / [h_{jj}(tau) * sum_{f=0}^{F-1} (e_i' A_f(tau) H(tau) A_f(tau)' e_i)]

Row-normalized:
    gSOT_{ij,tau}(F) = phi_{ij,tau}(F) / sum_j phi_{ij,tau}(F)

Custom implementation — Context7 found no library equivalent for quantile GFEVD.
"""

import logging
from typing import Optional

import numpy as np

from src.models.qvar import QVARResult

logger = logging.getLogger(__name__)

FORECAST_HORIZON = 4  # F = 4 weeks as specified in the paper


def compute_ma_coefficients(
    B_matrices: list[np.ndarray],
    F: int,
) -> list[np.ndarray]:
    """
    Compute moving-average coefficient matrices A_f for f = 0, ..., F-1.

    The VAR(p) companion form recursion:
        A_0 = I
        A_f = sum_{j=1}^{min(f,p)} B_j * A_{f-j}

    Parameters
    ----------
    B_matrices : list[np.ndarray]
        List of p coefficient matrices B_j, each shape (K, K).
        B_matrices[j-1] corresponds to lag j.
    F : int
        Forecast horizon (number of MA matrices to compute: A_0, ..., A_{F-1}).

    Returns
    -------
    list[np.ndarray]
        List of F MA coefficient matrices, each shape (K, K).
    """
    K = B_matrices[0].shape[0]
    p = len(B_matrices)

    A = [np.zeros((K, K)) for _ in range(F)]
    A[0] = np.eye(K)

    for f in range(1, F):
        for j in range(1, min(f, p) + 1):
            A[f] += B_matrices[j - 1] @ A[f - j]

    return A


def compute_gfevd(
    qvar_result: QVARResult,
    F: int = FORECAST_HORIZON,
) -> Optional[np.ndarray]:
    """
    Compute the row-normalized Generalized FEVD matrix for a QVAR result.

    Parameters
    ----------
    qvar_result : QVARResult
        Estimated QVAR result containing B_matrices and H.
    F : int
        Forecast horizon in weeks.

    Returns
    -------
    np.ndarray or None
        Row-normalized GFEVD matrix of shape (K, K), or None if computation fails.
        Entry [i, j] = fraction of forecast error variance of variable i
        explained by shocks to variable j.
    """
    if qvar_result is None:
        return None

    B_matrices = qvar_result.B_matrices
    H = qvar_result.H
    K = H.shape[0]

    # Compute MA coefficients A_0, ..., A_{F-1}
    try:
        A_mats = compute_ma_coefficients(B_matrices, F)
    except Exception as exc:
        logger.warning("MA coefficient computation failed: %s", exc)
        return None

    # Compute raw GFEVD: phi_{ij}(F)
    # phi_{ij}(F) = [sum_{f=0}^{F-1} (e_i' A_f H e_j)^2]
    #               / [h_{jj} * sum_{f=0}^{F-1} (e_i' A_f H A_f' e_i)]
    phi = np.zeros((K, K))

    for i in range(K):
        e_i = np.zeros(K)
        e_i[i] = 1.0

        # Denominator: h_{jj} * sum_f (e_i' A_f H A_f' e_i)
        # Note: this is the total forecast error variance of variable i
        denom_sum = sum(
            float(e_i @ A_mats[f] @ H @ A_mats[f].T @ e_i) for f in range(F)
        )

        for j in range(K):
            e_j = np.zeros(K)
            e_j[j] = 1.0
            h_jj = H[j, j]

            # Numerator: sum_f (e_i' A_f H e_j)^2
            numer = sum(float(e_i @ A_mats[f] @ H @ e_j) ** 2 for f in range(F))

            if h_jj < 1e-15 or denom_sum < 1e-15:
                phi[i, j] = 0.0
            else:
                phi[i, j] = numer / (h_jj * denom_sum)

    # Row normalization: gSOT_{ij} = phi_{ij} / sum_j phi_{ij}
    row_sums = phi.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums < 1e-15, 1.0, row_sums)
    gfevd_normalized = phi / row_sums

    # Validation: rows should sum to 1
    row_check = gfevd_normalized.sum(axis=1)
    if not np.allclose(row_check, 1.0, atol=1e-6):
        logger.debug(
            "GFEVD row sums not exactly 1: %s (tau=%s)", row_check, qvar_result.tau
        )

    return gfevd_normalized
