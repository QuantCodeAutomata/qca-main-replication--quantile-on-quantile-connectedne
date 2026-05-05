"""
Cross-Quantilogram implementation following Han, Linton, Oka & Whang (2016).

Measures directional dependence across quantiles between two time series.

For a given pair of quantiles (tau_1, tau_2) and lag k:
    psi_{tau}(y_t - q_tau) = 1[y_t < q_tau] - tau

Cross-quantilogram at lag k:
    rho_{tau_1, tau_2}(k) = corr(psi_{tau_1}(x_t - q_{tau_1}),
                                  psi_{tau_2}(y_{t-k} - q_{tau_2}))

where x_t = VIX_t and y_t = stock return_t.

Significance testing via Ljung-Box Q statistic on the sequence of
cross-quantilograms up to lag K_max.

Custom implementation — Context7 found no library equivalent for cross-quantilogram.
Reference: Han, Linton, Oka & Whang (2016), Journal of Econometrics.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

logger = logging.getLogger(__name__)

DEFAULT_MAX_LAG = 12  # K_max = 12 weekly lags (documented choice)
QUANTILE_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def quantile_hit(
    series: np.ndarray,
    tau: float,
    q_tau: Optional[float] = None,
) -> np.ndarray:
    """
    Compute the quantile-hit (demeaned indicator) process.

    psi_{tau}(y_t - q_tau) = 1[y_t < q_tau] - tau

    Parameters
    ----------
    series : np.ndarray
        Time series values.
    tau : float
        Quantile level (0 < tau < 1).
    q_tau : float, optional
        Pre-computed quantile threshold. If None, computed from series.

    Returns
    -------
    np.ndarray
        Quantile-hit process of same length as series.
    """
    if q_tau is None:
        q_tau = float(np.quantile(series, tau))
    return (series < q_tau).astype(float) - tau


def cross_quantilogram_at_lag(
    x: np.ndarray,
    y: np.ndarray,
    tau_x: float,
    tau_y: float,
    lag: int,
) -> float:
    """
    Compute cross-quantilogram between x and y at a given lag.

    Measures dependence: does x being below its tau_x quantile at time t
    predict y being below its tau_y quantile at time t-lag?

    Direction: x_t (VIX) -> y_{t-lag} (returns, lagged)
    i.e., rho(k) = corr(psi_{tau_x}(x_t), psi_{tau_y}(y_{t-k}))

    Parameters
    ----------
    x : np.ndarray
        First series (VIX levels).
    y : np.ndarray
        Second series (stock returns).
    tau_x : float
        Quantile for x.
    tau_y : float
        Quantile for y.
    lag : int
        Lag k >= 1.

    Returns
    -------
    float
        Cross-quantilogram value at lag k.
    """
    assert lag >= 1, "Lag must be >= 1"
    T = len(x)
    assert len(y) == T, "x and y must have same length"

    # Compute quantile thresholds from full sample
    q_x = float(np.quantile(x, tau_x))
    q_y = float(np.quantile(y, tau_y))

    # Quantile-hit processes
    psi_x = quantile_hit(x, tau_x, q_x)  # length T
    psi_y = quantile_hit(y, tau_y, q_y)  # length T

    # Align: psi_x[t] with psi_y[t-lag]
    # psi_x[lag:] aligned with psi_y[:T-lag]
    psi_x_aligned = psi_x[lag:]      # t = lag, ..., T-1
    psi_y_lagged = psi_y[: T - lag]  # t-lag = 0, ..., T-1-lag

    n = len(psi_x_aligned)
    if n < 10:
        return 0.0

    # Cross-quantilogram: sample correlation of hit processes
    # rho = (1/n * sum psi_x * psi_y_lag) / sqrt(tau_x*(1-tau_x) * tau_y*(1-tau_y))
    # (using the normalized version from Han et al. 2016)
    numerator = float(np.mean(psi_x_aligned * psi_y_lagged))
    denom = np.sqrt(tau_x * (1 - tau_x) * tau_y * (1 - tau_y))

    if denom < 1e-15:
        return 0.0

    return numerator / denom


def compute_cross_quantilogram(
    vix: pd.Series,
    returns: pd.Series,
    tau_vix: float,
    tau_ret: float,
    max_lag: int = DEFAULT_MAX_LAG,
) -> np.ndarray:
    """
    Compute cross-quantilogram for all lags 1..max_lag.

    Parameters
    ----------
    vix : pd.Series
        Weekly VIX level series.
    returns : pd.Series
        Weekly log return series.
    tau_vix : float
        Quantile for VIX.
    tau_ret : float
        Quantile for returns.
    max_lag : int
        Maximum lag K_max.

    Returns
    -------
    np.ndarray
        Array of cross-quantilogram values for lags 1..max_lag.
    """
    # Align on common dates
    common_idx = vix.dropna().index.intersection(returns.dropna().index)
    x = vix.loc[common_idx].values.astype(float)
    y = returns.loc[common_idx].values.astype(float)

    cq_values = np.zeros(max_lag)
    for k in range(1, max_lag + 1):
        cq_values[k - 1] = cross_quantilogram_at_lag(x, y, tau_vix, tau_ret, lag=k)

    return cq_values


def ljung_box_test(
    cq_values: np.ndarray,
    n_obs: int,
) -> tuple[float, float]:
    """
    Compute Ljung-Box Q statistic for cross-quantilogram significance.

    Q = n*(n+2) * sum_{k=1}^{K} rho_k^2 / (n-k)

    Parameters
    ----------
    cq_values : np.ndarray
        Cross-quantilogram values for lags 1..K.
    n_obs : int
        Number of observations used.

    Returns
    -------
    tuple[float, float]
        (Q_statistic, p_value) from chi-squared distribution.
    """
    from scipy import stats as scipy_stats

    K = len(cq_values)
    n = n_obs

    # Ljung-Box statistic
    lb_sum = sum(
        cq_values[k - 1] ** 2 / (n - k) for k in range(1, K + 1)
    )
    Q_stat = n * (n + 2) * lb_sum

    # p-value from chi-squared with K degrees of freedom
    p_val = float(1 - scipy_stats.chi2.cdf(Q_stat, df=K))

    return float(Q_stat), p_val


def compute_full_cross_quantilogram_grid(
    vix: pd.Series,
    returns: pd.Series,
    quantile_grid: list[float] = QUANTILE_GRID,
    max_lag: int = DEFAULT_MAX_LAG,
) -> dict[str, np.ndarray]:
    """
    Compute cross-quantilogram for all quantile pairs in the grid.

    Parameters
    ----------
    vix : pd.Series
        Weekly VIX level series.
    returns : pd.Series
        Weekly log return series.
    quantile_grid : list[float]
        Quantile values.
    max_lag : int
        Maximum lag.

    Returns
    -------
    dict with keys:
        'cq_grid': shape (Q, Q, max_lag) array of cross-quantilogram values
        'lb_stat': shape (Q, Q) array of Ljung-Box Q statistics
        'lb_pval': shape (Q, Q) array of p-values
        'mean_cq': shape (Q, Q) array of mean |cross-quantilogram| over lags
    """
    common_idx = vix.dropna().index.intersection(returns.dropna().index)
    n_obs = len(common_idx)

    Q = len(quantile_grid)
    cq_grid = np.zeros((Q, Q, max_lag))
    lb_stat = np.zeros((Q, Q))
    lb_pval = np.ones((Q, Q))

    for i, tau_vix in enumerate(quantile_grid):
        for j, tau_ret in enumerate(quantile_grid):
            cq_vals = compute_cross_quantilogram(
                vix, returns, tau_vix, tau_ret, max_lag=max_lag
            )
            cq_grid[i, j, :] = cq_vals
            q_stat, p_val = ljung_box_test(cq_vals, n_obs)
            lb_stat[i, j] = q_stat
            lb_pval[i, j] = p_val

    mean_cq = np.mean(np.abs(cq_grid), axis=2)

    return {
        "cq_grid": cq_grid,
        "lb_stat": lb_stat,
        "lb_pval": lb_pval,
        "mean_cq": mean_cq,
    }
