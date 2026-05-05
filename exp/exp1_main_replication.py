"""
Exp 1: Main Replication — Quantile-on-Quantile Connectedness between VIX
and 40 Global Stock Markets using Rolling Bivariate QVAR.

Methodology:
- 40 independent bivariate QVAR systems (VIX, r_i)
- Rolling window: 252 observations
- Quantile grid: {0.1, ..., 0.9} x {0.1, ..., 0.9} = 81 pairs
- GFEVD at horizon F=4 weeks
- Lag selection: BIC over lags 1-4 per window
- Average spillover surfaces across all rolling windows

Replication notes:
- Data source: Yahoo Finance (deviation from Refinitiv Eikon/LSEG)
- Paper's 1054 observation count is inconsistent with weekly 1995-2023 range
- "1 year" = 252 weekly observations (paper's inconsistent labeling)
"""

import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.connectedness.rolling_engine import (
    QUANTILE_GRID,
    run_all_countries,
)
from src.data.loader import (
    compute_descriptive_stats,
    load_all_data,
    load_processed_data,
)
from src.data.tickers import (
    DEVELOPED_COUNTRIES,
    EMERGING_COUNTRIES,
)
from src.plots.heatmaps import (
    plot_all_country_heatmaps,
    plot_group_comparison,
    plot_vix_time_series,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/exp1.log"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results/exp1")
WINDOW = 252
WINDOW_LABEL = "252"


def load_or_download_data() -> tuple:
    """Load data from cache or download fresh."""
    processed_path = Path("data/processed/weekly_data.pkl")
    if processed_path.exists():
        logger.info("Loading processed data from cache.")
        return load_processed_data()
    else:
        logger.info("Downloading and processing data.")
        return load_all_data(scale_returns=100.0, cache=True)


def run_experiment(
    vix_levels: dict,
    country_returns: dict,
    n_jobs: int = 1,
) -> dict:
    """
    Run rolling QVAR connectedness for all countries.

    Parameters
    ----------
    vix_levels : dict
        Per-country aligned VIX level series.
    country_returns : dict
        Per-country aligned weekly log return series.
    n_jobs : int
        Number of parallel jobs.

    Returns
    -------
    dict
        Country -> spillover surfaces.
    """
    logger.info("Starting Exp 1: Rolling QVAR connectedness (window=%d)", WINDOW)

    # Check for cached results
    cache_path = Path("data/processed/exp1_surfaces.pkl")
    if cache_path.exists():
        logger.info("Loading cached Exp 1 results.")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    all_surfaces = run_all_countries(
        vix_levels=vix_levels,
        country_returns=country_returns,
        window=WINDOW,
        quantile_grid=QUANTILE_GRID,
        forecast_horizon=4,
        max_lag=4,
        n_jobs=n_jobs,
    )

    # Cache results
    with open(cache_path, "wb") as f:
        pickle.dump(all_surfaces, f)
    logger.info("Cached Exp 1 results to %s", cache_path)

    return all_surfaces


def generate_outputs(
    all_surfaces: dict,
    vix_series: pd.Series,
    country_returns: dict,
) -> None:
    """Generate all plots and tables for Exp 1."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. VIX time series plot
    logger.info("Plotting VIX time series...")
    plot_vix_time_series(vix_series, output_dir=RESULTS_DIR)

    # 2. Descriptive statistics
    logger.info("Computing descriptive statistics...")
    dev_returns = {c: country_returns[c] for c in DEVELOPED_COUNTRIES if c in country_returns}
    em_returns = {c: country_returns[c] for c in EMERGING_COUNTRIES if c in country_returns}

    dev_stats = compute_descriptive_stats(dev_returns, vix_series=vix_series)
    em_stats = compute_descriptive_stats(em_returns)

    dev_stats.to_csv(RESULTS_DIR / "descriptive_stats_developed.csv")
    em_stats.to_csv(RESULTS_DIR / "descriptive_stats_emerging.csv")
    logger.info("Saved descriptive statistics tables.")

    # 3. Total spillover heatmaps for all countries
    logger.info("Plotting total spillover heatmaps...")
    plot_all_country_heatmaps(
        all_surfaces,
        metric="total_spillover",
        output_dir=RESULTS_DIR / "total_spillover",
        window_label=WINDOW_LABEL,
    )

    # 4. Net VIX spillover heatmaps
    logger.info("Plotting net VIX spillover heatmaps...")
    plot_all_country_heatmaps(
        all_surfaces,
        metric="net_vix",
        output_dir=RESULTS_DIR / "net_spillover",
        cmap="RdBu_r",
        window_label=WINDOW_LABEL,
    )

    # 5. Group comparison plots
    logger.info("Plotting group comparison heatmaps...")
    dev_surfaces = {c: all_surfaces[c] for c in DEVELOPED_COUNTRIES if c in all_surfaces}
    em_surfaces = {c: all_surfaces[c] for c in EMERGING_COUNTRIES if c in all_surfaces}

    plot_group_comparison(
        dev_surfaces,
        em_surfaces,
        metric="total_spillover",
        output_dir=RESULTS_DIR,
        window_label=WINDOW_LABEL,
    )
    plot_group_comparison(
        dev_surfaces,
        em_surfaces,
        metric="net_vix",
        output_dir=RESULTS_DIR,
        window_label=WINDOW_LABEL,
    )

    # 6. Summary statistics table
    logger.info("Computing summary spillover statistics...")
    summary_rows = []
    for country, surfaces in all_surfaces.items():
        ts = surfaces["total_spillover"]
        nv = surfaces["net_vix"]
        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"

        # Identify stress state (high VIX / low returns = top-left of heatmap)
        # tau_VIX in {0.7, 0.8, 0.9}, tau_ret in {0.1, 0.2, 0.3}
        high_vix_idx = [6, 7, 8]  # indices for 0.7, 0.8, 0.9
        low_ret_idx = [0, 1, 2]   # indices for 0.1, 0.2, 0.3
        stress_ts = ts[np.ix_(high_vix_idx, low_ret_idx)].mean()

        # Direct quantile region (diagonal-ish: low VIX/low ret + high VIX/high ret)
        low_vix_idx = [0, 1, 2]
        high_ret_idx = [6, 7, 8]
        direct_ts = (
            ts[np.ix_(low_vix_idx, low_ret_idx)].mean()
            + ts[np.ix_(high_vix_idx, high_ret_idx)].mean()
        ) / 2

        summary_rows.append({
            "Country": country,
            "Group": group,
            "Mean_TotalSpillover": float(ts.mean()),
            "Stress_TotalSpillover": float(stress_ts),
            "Direct_TotalSpillover": float(direct_ts),
            "Mean_NetVIX": float(nv.mean()),
            "Stress_NetVIX": float(nv[np.ix_(high_vix_idx, low_ret_idx)].mean()),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["Group", "Mean_TotalSpillover"], ascending=[True, False]
    )
    summary_df.to_csv(RESULTS_DIR / "spillover_summary.csv", index=False)
    logger.info("Saved spillover summary to %s", RESULTS_DIR / "spillover_summary.csv")

    return summary_df


def main() -> None:
    """Main entry point for Exp 1."""
    Path("logs").mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    vix_ref, country_returns, country_levels = load_or_download_data()

    # Build per-country VIX alignment
    from src.data.loader import load_all_data as _lad
    processed_path = Path("data/processed/weekly_data.pkl")
    with open(processed_path, "rb") as f:
        raw = pickle.load(f)
    vix_levels = raw["vix_levels"]

    logger.info(
        "Data loaded: %d countries, VIX from %s to %s",
        len(country_returns),
        vix_ref.index[0].date() if len(vix_ref) > 0 else "N/A",
        vix_ref.index[-1].date() if len(vix_ref) > 0 else "N/A",
    )
    logger.info(
        "NOTE: Paper reports 1054 observations; actual weekly count is ~%d",
        len(vix_ref),
    )

    # Run experiment
    all_surfaces = run_experiment(vix_levels, country_returns, n_jobs=1)

    # Generate outputs
    summary_df = generate_outputs(all_surfaces, vix_ref, country_returns)

    # Print summary
    print("\n" + "=" * 60)
    print("EXP 1 SUMMARY: Top 10 Countries by Mean Total Spillover")
    print("=" * 60)
    print(summary_df[["Country", "Group", "Mean_TotalSpillover", "Stress_TotalSpillover"]].head(10).to_string(index=False))

    print("\n" + "=" * 60)
    print("Developed vs Emerging: Average Total Spillover")
    print("=" * 60)
    group_avg = summary_df.groupby("Group")["Mean_TotalSpillover"].agg(["mean", "std"])
    print(group_avg.to_string())

    logger.info("Exp 1 completed. Results saved to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
