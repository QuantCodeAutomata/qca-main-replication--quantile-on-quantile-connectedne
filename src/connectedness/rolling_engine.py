"""
Rolling window engine for quantile-on-quantile connectedness analysis.

For each country, this module:
1. Slides a rolling window of length W over the aligned (VIX, returns) data.
2. For each window and each quantile pair (tau_vix, tau_ret), estimates a
   bivariate QVAR, computes the GFEVD, and extracts spillover metrics.
3. Averages the per-window spillover metrics across all windows to produce
   9x9 average total-spillover and net-spillover surfaces.

Custom implementation — Context7 found no library equivalent for rolling QVAR
quantile-on-quantile connectedness.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.connectedness.gfevd import FORECAST_HORIZON, compute_gfevd
from src.connectedness.spillovers import (
    SpilloverMetrics,
    build_spillover_surfaces,
    compute_spillovers,
)
from src.models.lag_selection import select_lag_bic
from src.models.qvar import estimate_qvar

logger = logging.getLogger(__name__)

QUANTILE_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_WINDOW = 252
MAX_LAG = 4


def run_rolling_connectedness(
    vix_series: pd.Series,
    return_series: pd.Series,
    window: int = DEFAULT_WINDOW,
    quantile_grid: list[float] = QUANTILE_GRID,
    forecast_horizon: int = FORECAST_HORIZON,
    max_lag: int = MAX_LAG,
    step: int = 1,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """
    Run rolling bivariate QVAR connectedness for one country.

    Parameters
    ----------
    vix_series : pd.Series
        Aligned weekly VIX level series.
    return_series : pd.Series
        Aligned weekly log return series for one country.
    window : int
        Rolling window length in observations.
    quantile_grid : list[float]
        Quantile values for the 9x9 grid.
    forecast_horizon : int
        GFEVD forecast horizon F.
    max_lag : int
        Maximum lag for BIC selection.
    step : int
        Step size for rolling window (1 = one observation at a time).
    verbose : bool
        If True, log progress.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys 'total_spillover', 'net_vix', 'net_ret',
        'to_vix', 'from_vix', each a 9x9 array averaged over all windows.
    """
    # Align series
    common_idx = vix_series.dropna().index.intersection(return_series.dropna().index)
    vix_arr = vix_series.loc[common_idx].values.astype(float)
    ret_arr = return_series.loc[common_idx].values.astype(float)
    data = np.column_stack([vix_arr, ret_arr])  # (T, 2)

    T = len(data)
    if T < window + 10:
        logger.warning(
            "Insufficient observations (%d) for window %d. Returning zeros.", T, window
        )
        Q = len(quantile_grid)
        return {k: np.zeros((Q, Q)) for k in ["total_spillover", "net_vix", "net_ret", "to_vix", "from_vix"]}

    n_windows = (T - window) // step + 1
    window_spillovers: list[dict[tuple[float, float], Optional[SpilloverMetrics]]] = []

    for w_idx in range(0, T - window + 1, step):
        window_data = data[w_idx : w_idx + window]

        if verbose and w_idx % 50 == 0:
            logger.info("  Window %d/%d", w_idx // step + 1, n_windows)

        # Select lag for this window
        p_opt = select_lag_bic(window_data, max_lag=max_lag)

        window_metrics: dict[tuple[float, float], Optional[SpilloverMetrics]] = {}

        for tau_vix in quantile_grid:
            for tau_ret in quantile_grid:
                qvar_result = estimate_qvar(
                    window_data, tau_vix, tau_ret, p=p_opt
                )
                if qvar_result is None:
                    window_metrics[(tau_vix, tau_ret)] = None
                    continue

                gfevd = compute_gfevd(qvar_result, F=forecast_horizon)
                if gfevd is None:
                    window_metrics[(tau_vix, tau_ret)] = None
                    continue

                metrics = compute_spillovers(gfevd, tau=(tau_vix, tau_ret))
                window_metrics[(tau_vix, tau_ret)] = metrics

        window_spillovers.append(window_metrics)

    surfaces = build_spillover_surfaces(window_spillovers, quantile_grid)
    return surfaces


def run_all_countries(
    vix_levels: dict[str, pd.Series],
    country_returns: dict[str, pd.Series],
    window: int = DEFAULT_WINDOW,
    quantile_grid: list[float] = QUANTILE_GRID,
    forecast_horizon: int = FORECAST_HORIZON,
    max_lag: int = MAX_LAG,
    step: int = 1,
    countries: Optional[list[str]] = None,
    n_jobs: int = 1,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Run rolling connectedness for all (or selected) countries.

    Parameters
    ----------
    vix_levels : dict[str, pd.Series]
        Per-country aligned VIX level series.
    country_returns : dict[str, pd.Series]
        Per-country aligned weekly log return series.
    window : int
        Rolling window length.
    quantile_grid : list[float]
        Quantile grid values.
    forecast_horizon : int
        GFEVD forecast horizon.
    max_lag : int
        Maximum lag for BIC selection.
    step : int
        Step size for rolling window (1 = one observation at a time).
    countries : list[str], optional
        Subset of countries to process. If None, process all.
    n_jobs : int
        Number of parallel jobs (1 = sequential).

    Returns
    -------
    dict[str, dict[str, np.ndarray]]
        Mapping country -> surfaces dict.
    """
    if countries is None:
        countries = list(country_returns.keys())

    results: dict[str, dict[str, np.ndarray]] = {}

    if n_jobs == 1:
        for i, country in enumerate(countries):
            if country not in country_returns:
                logger.warning("Country %s not in data, skipping.", country)
                continue
            logger.info(
                "Processing %s (%d/%d), window=%d, step=%d",
                country,
                i + 1,
                len(countries),
                window,
                step,
            )
            # Get per-country VIX alignment
            vix_s = vix_levels.get(country)
            if vix_s is None:
                # Fall back to any available VIX series
                vix_s = next(iter(vix_levels.values()))

            surfaces = run_rolling_connectedness(
                vix_series=vix_s,
                return_series=country_returns[country],
                window=window,
                quantile_grid=quantile_grid,
                forecast_horizon=forecast_horizon,
                max_lag=max_lag,
                step=step,
            )
            results[country] = surfaces
    else:
        from joblib import Parallel, delayed

        def _process_country(country: str) -> tuple[str, dict[str, np.ndarray]]:
            vix_s = vix_levels.get(country, next(iter(vix_levels.values())))
            surfaces = run_rolling_connectedness(
                vix_series=vix_s,
                return_series=country_returns[country],
                window=window,
                quantile_grid=quantile_grid,
                forecast_horizon=forecast_horizon,
                max_lag=max_lag,
                step=step,
            )
            return country, surfaces

        valid_countries = [c for c in countries if c in country_returns]
        job_results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(_process_country)(c) for c in valid_countries
        )
        results = dict(job_results)

    return results
