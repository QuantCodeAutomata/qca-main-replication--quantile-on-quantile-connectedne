"""
Data loading and preprocessing for VIX and global stock market indices.

Data source: Yahoo Finance (documented deviation from Refinitiv Eikon/LSEG).
Weekly closing prices are fetched directly from the vendor.

Alignment policy:
  - For each country pair (VIX, country_i), take the intersection of available
    weekly dates after downloading weekly close series.
  - Missing values within the intersection are forward-filled (max 1 period),
    then any remaining NaNs are dropped.
  - This policy is deterministic and logged.
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.data.tickers import (
    ALL_MARKETS,
    DEVELOPED_COUNTRIES,
    EMERGING_COUNTRIES,
    VIX_TICKER,
)

logger = logging.getLogger(__name__)

START_DATE = "1995-01-01"
END_DATE = "2023-10-27"  # yfinance end is exclusive
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def download_weekly_series(
    ticker: str,
    start: str = START_DATE,
    end: str = END_DATE,
    cache: bool = True,
) -> pd.Series:
    """
    Download weekly closing price series for a given ticker from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.
    start : str
        Start date in YYYY-MM-DD format.
    end : str
        End date in YYYY-MM-DD format.
    cache : bool
        If True, cache raw data to data/raw/ as pickle.

    Returns
    -------
    pd.Series
        Weekly closing prices indexed by date.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "").replace(".", "_")
    cache_path = RAW_DIR / f"{safe_name}_weekly.pkl"

    if cache and cache_path.exists():
        logger.info("Loading cached data for %s", ticker)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Downloading weekly data for %s", ticker)
    try:
        data = yf.download(
            ticker,
            start=start,
            end=end,
            interval="1wk",
            auto_adjust=True,
            progress=False,
        )
        if data.empty:
            logger.warning("No data returned for ticker %s", ticker)
            return pd.Series(dtype=float, name=ticker)

        # Handle MultiIndex columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            close = data["Close"].squeeze()
        else:
            close = data["Close"]

        close = close.squeeze()
        close.name = ticker
        close.index = pd.to_datetime(close.index).normalize()

        if cache:
            with open(cache_path, "wb") as f:
                pickle.dump(close, f)

        return close

    except Exception as exc:
        logger.error("Failed to download %s: %s", ticker, exc)
        return pd.Series(dtype=float, name=ticker)


def compute_log_returns(prices: pd.Series, scale: float = 100.0) -> pd.Series:
    """
    Compute weekly log returns from price levels.

    r_t = ln(P_t) - ln(P_{t-1})

    Parameters
    ----------
    prices : pd.Series
        Weekly closing price series.
    scale : float
        Multiplier for returns (100 for percentage scale, 1 for decimal).

    Returns
    -------
    pd.Series
        Weekly log return series (first observation is NaN and dropped).
    """
    log_ret = np.log(prices).diff() * scale
    return log_ret.dropna()


def _normalize_to_week_index(series: pd.Series) -> pd.Series:
    """
    Normalize a weekly series to a canonical Monday-of-week index.

    Different vendors label weekly bars with different days (Monday, Wednesday,
    Friday). This function maps every date to the Monday of its ISO week so
    that series from different sources can be aligned by week.

    Parameters
    ----------
    series : pd.Series
        Weekly price/return series with DatetimeIndex.

    Returns
    -------
    pd.Series
        Same values re-indexed to Monday of each ISO week.
    """
    idx = pd.to_datetime(series.index)
    # Monday of each week = date - timedelta(days=weekday)
    monday_idx = idx - pd.to_timedelta(idx.weekday, unit="D")
    result = series.copy()
    result.index = monday_idx
    # Drop duplicates (keep last if two bars fall in same week)
    result = result[~result.index.duplicated(keep="last")]
    return result.sort_index()


def align_vix_country(
    vix_levels: pd.Series,
    country_returns: pd.Series,
    max_ffill: int = 1,
) -> tuple[pd.Series, pd.Series]:
    """
    Align VIX levels and country returns on their common weekly dates.

    Alignment policy:
      1. Normalize both series to Monday-of-week index to handle different
         vendor weekly-bar labelling conventions (VIX uses Wednesday,
         European indices use Monday, etc.).
      2. Forward-fill up to max_ffill periods to handle isolated missing values.
      3. Take intersection of non-NaN dates.

    Parameters
    ----------
    vix_levels : pd.Series
        Weekly VIX closing level series.
    country_returns : pd.Series
        Weekly log return series for a country.
    max_ffill : int
        Maximum number of periods to forward-fill.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        Aligned (vix_levels, country_returns) on common Monday-of-week dates.
    """
    vix_norm = _normalize_to_week_index(vix_levels)
    ret_norm = _normalize_to_week_index(country_returns)

    vix_ff = vix_norm.ffill(limit=max_ffill)
    ret_ff = ret_norm.ffill(limit=max_ffill)

    common_idx = vix_ff.dropna().index.intersection(ret_ff.dropna().index)
    common_idx = common_idx.sort_values()

    return vix_ff.loc[common_idx], ret_ff.loc[common_idx]


def load_all_data(
    scale_returns: float = 100.0,
    cache: bool = True,
) -> tuple[pd.Series, dict[str, pd.Series], dict[str, pd.Series]]:
    """
    Download and preprocess all data: VIX levels and 40 country return series.

    Parameters
    ----------
    scale_returns : float
        Multiplier for log returns (100 for percentage scale).
    cache : bool
        Whether to cache raw downloads.

    Returns
    -------
    tuple containing:
        - vix_levels : pd.Series of weekly VIX closing levels
        - country_returns : dict mapping country name -> aligned weekly log returns
        - country_levels : dict mapping country name -> aligned weekly price levels
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Download VIX
    vix_raw = download_weekly_series(VIX_TICKER, cache=cache)
    vix_levels_full = vix_raw.dropna()

    country_returns: dict[str, pd.Series] = {}
    country_levels: dict[str, pd.Series] = {}

    for country, ticker in ALL_MARKETS.items():
        prices = download_weekly_series(ticker, cache=cache)
        if prices.empty or len(prices) < 50:
            logger.warning("Insufficient data for %s (%s), skipping.", country, ticker)
            continue

        returns = compute_log_returns(prices, scale=scale_returns)
        vix_aligned, ret_aligned = align_vix_country(vix_levels_full, returns)

        if len(vix_aligned) < 100:
            logger.warning(
                "Too few aligned observations for %s (%d), skipping.",
                country,
                len(vix_aligned),
            )
            continue

        country_returns[country] = ret_aligned
        # Align price levels to same dates as returns
        price_aligned = prices.reindex(ret_aligned.index).ffill(limit=1)
        country_levels[country] = price_aligned

        logger.info(
            "Loaded %s: %d weekly observations (%s to %s)",
            country,
            len(ret_aligned),
            ret_aligned.index[0].date(),
            ret_aligned.index[-1].date(),
        )

    # Re-align VIX to the union of all country return dates
    vix_levels: dict[str, pd.Series] = {}
    for country, ret in country_returns.items():
        vix_aligned, _ = align_vix_country(vix_levels_full, ret)
        vix_levels[country] = vix_aligned

    # Save processed data
    processed_path = PROCESSED_DIR / "weekly_data.pkl"
    with open(processed_path, "wb") as f:
        pickle.dump(
            {
                "vix_levels": vix_levels,
                "country_returns": country_returns,
                "country_levels": country_levels,
            },
            f,
        )
    logger.info("Saved processed data to %s", processed_path)

    # Return a single VIX series (using USA alignment as reference)
    ref_country = "USA" if "USA" in vix_levels else list(vix_levels.keys())[0]
    return vix_levels[ref_country], country_returns, country_levels


def load_processed_data() -> (
    tuple[pd.Series, dict[str, pd.Series], dict[str, pd.Series]]
):
    """
    Load previously processed data from disk.

    Returns
    -------
    tuple of (vix_levels, country_returns, country_levels)
    """
    processed_path = PROCESSED_DIR / "weekly_data.pkl"
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed_path}. Run load_all_data() first."
        )
    with open(processed_path, "rb") as f:
        data = pickle.load(f)

    vix_levels_dict = data["vix_levels"]
    ref_country = "USA" if "USA" in vix_levels_dict else list(vix_levels_dict.keys())[0]
    return (
        vix_levels_dict[ref_country],
        data["country_returns"],
        data["country_levels"],
    )


def compute_descriptive_stats(
    returns_dict: dict[str, pd.Series],
    vix_series: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Compute descriptive statistics for return series.

    Includes: mean, max, min, std, skewness, kurtosis, Jarque-Bera stat,
    ADF test statistic, Phillips-Perron test statistic.

    Parameters
    ----------
    returns_dict : dict[str, pd.Series]
        Dictionary of country name -> weekly log return series.
    vix_series : pd.Series, optional
        VIX level series to include in the table.

    Returns
    -------
    pd.DataFrame
        Descriptive statistics table.
    """
    from scipy import stats as scipy_stats
    from statsmodels.tsa.stattools import adfuller, kpss

    rows = []
    series_dict = dict(returns_dict)
    if vix_series is not None:
        series_dict = {"VIX": vix_series, **series_dict}

    for name, s in series_dict.items():
        s_clean = s.dropna()
        if len(s_clean) < 10:
            continue

        mean_val = float(s_clean.mean())
        max_val = float(s_clean.max())
        min_val = float(s_clean.min())
        std_val = float(s_clean.std())
        skew_val = float(scipy_stats.skew(s_clean))
        kurt_val = float(scipy_stats.kurtosis(s_clean, fisher=True))  # excess kurtosis

        # Jarque-Bera test
        jb_stat, jb_pval = scipy_stats.jarque_bera(s_clean)

        # ADF test (with constant, automatic lag selection)
        try:
            adf_result = adfuller(s_clean, autolag="BIC", regression="c")
            adf_stat = float(adf_result[0])
            adf_pval = float(adf_result[1])
        except Exception:
            adf_stat, adf_pval = np.nan, np.nan

        # Phillips-Perron approximation via ADF with no lags
        try:
            pp_result = adfuller(s_clean, maxlag=0, regression="c", autolag=None)
            pp_stat = float(pp_result[0])
            pp_pval = float(pp_result[1])
        except Exception:
            pp_stat, pp_pval = np.nan, np.nan

        rows.append(
            {
                "Series": name,
                "Mean": mean_val,
                "Max": max_val,
                "Min": min_val,
                "Std": std_val,
                "Skewness": skew_val,
                "Kurtosis": kurt_val,
                "JB_stat": jb_stat,
                "JB_pval": jb_pval,
                "ADF_stat": adf_stat,
                "ADF_pval": adf_pval,
                "PP_stat": pp_stat,
                "PP_pval": pp_pval,
                "N_obs": len(s_clean),
            }
        )

    return pd.DataFrame(rows).set_index("Series")
