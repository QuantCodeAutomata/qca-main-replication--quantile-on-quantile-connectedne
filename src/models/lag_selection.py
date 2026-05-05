"""
BIC-based lag selection for bivariate Quantile VAR.

The paper does not specify the lag search range; we use 1–4 as documented
in AGENTS.md. Lag selection is performed per rolling window at a reference
quantile (tau=0.5) to keep computation tractable.

Custom implementation — Context7 found no library equivalent for QVAR lag selection.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.regression.quantile_regression import QuantReg

logger = logging.getLogger(__name__)

MAX_LAG_DEFAULT = 4
REFERENCE_QUANTILE = 0.5  # Use median quantile for lag selection


def build_lag_matrix(
    data: np.ndarray,
    p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build lagged regressor matrix for VAR(p) estimation.

    Parameters
    ----------
    data : np.ndarray
        Shape (T, K) array of K variables over T time periods.
    p : int
        Number of lags.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - Y : shape (T-p, K) dependent variable matrix
        - X : shape (T-p, 1 + K*p) regressor matrix (intercept + lags)
    """
    T, K = data.shape
    Y = data[p:]  # (T-p, K)

    # Build X: [1, y_{t-1}, ..., y_{t-p}]
    X_cols = [np.ones((T - p, 1))]
    for lag in range(1, p + 1):
        X_cols.append(data[p - lag : T - lag])
    X = np.hstack(X_cols)  # (T-p, 1 + K*p)

    return Y, X


def compute_qvar_bic(
    data: np.ndarray,
    p: int,
    tau: float = REFERENCE_QUANTILE,
) -> float:
    """
    Compute BIC for a bivariate QVAR(p) at quantile tau.

    BIC = -2 * log_likelihood + k * log(n)
    For quantile regression, the quasi-likelihood is:
    L = -n * tau * (1-tau) * sum of check function values / n

    Parameters
    ----------
    data : np.ndarray
        Shape (T, 2) array of [VIX, returns].
    p : int
        Number of lags.
    tau : float
        Quantile level for BIC computation.

    Returns
    -------
    float
        BIC value (lower is better).
    """
    Y, X = build_lag_matrix(data, p)
    n, K = Y.shape
    k_params = X.shape[1]  # number of parameters per equation

    total_bic = 0.0
    for eq in range(K):
        y_eq = Y[:, eq]
        try:
            model = QuantReg(y_eq, X)
            result = model.fit(q=tau, max_iter=1000, p_tol=1e-5)
            resid = y_eq - result.fittedvalues
            # Quantile check function (pinball loss)
            check = np.where(resid >= 0, tau * resid, (tau - 1) * resid)
            # Quasi-log-likelihood for quantile regression
            log_lik = -n * np.log(np.sum(check) / n + 1e-10)
            bic_eq = -2 * log_lik + k_params * np.log(n)
            total_bic += bic_eq
        except Exception as exc:
            logger.debug("BIC computation failed for lag %d eq %d: %s", p, eq, exc)
            return np.inf

    return total_bic


def select_lag_bic(
    data: np.ndarray,
    max_lag: int = MAX_LAG_DEFAULT,
    tau: float = REFERENCE_QUANTILE,
    min_lag: int = 1,
) -> int:
    """
    Select optimal lag length for bivariate QVAR using BIC.

    Parameters
    ----------
    data : np.ndarray
        Shape (T, 2) array of [VIX, returns].
    max_lag : int
        Maximum lag to consider.
    tau : float
        Reference quantile for BIC computation.
    min_lag : int
        Minimum lag to consider.

    Returns
    -------
    int
        Optimal lag length (1 if all BIC computations fail).
    """
    min_obs_needed = max_lag + 10  # need enough observations
    if len(data) < min_obs_needed:
        return min_lag

    bic_values: dict[int, float] = {}
    for p in range(min_lag, max_lag + 1):
        bic_values[p] = compute_qvar_bic(data, p, tau)

    best_lag = min(bic_values, key=bic_values.get)
    return best_lag
