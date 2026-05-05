"""
Exp 3: Sensitivity — Re-estimation with 504-Observation Rolling Window.

Methodology:
- Identical to Exp 1 but with rolling window = 504 observations
- Paper labels this as "2 years" (inconsistent with weekly frequency)
- All other parameters unchanged: same quantile grid, F=4, BIC lag selection

Replication notes:
- Window = 504 (paper's numerical value, not "2 years")
- Fewer rolling windows available due to longer window
- Results compared qualitatively to Exp 1 baseline
"""

import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.connectedness.rolling_engine import (
    QUANTILE_GRID,
    run_all_countries,
)
from src.data.tickers import DEVELOPED_COUNTRIES, EMERGING_COUNTRIES
from src.plots.heatmaps import (
    plot_all_country_heatmaps,
    plot_group_comparison,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/exp3.log"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results/exp3")
WINDOW = 504
WINDOW_LABEL = "504"


def run_experiment(
    vix_levels: dict,
    country_returns: dict,
    n_jobs: int = 1,
) -> dict:
    """
    Run rolling QVAR connectedness with 504-observation window.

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
    logger.info("Starting Exp 3: Rolling QVAR connectedness (window=%d)", WINDOW)

    cache_path = Path("data/processed/exp3_surfaces.pkl")
    if cache_path.exists():
        logger.info("Loading cached Exp 3 results.")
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

    with open(cache_path, "wb") as f:
        pickle.dump(all_surfaces, f)
    logger.info("Cached Exp 3 results to %s", cache_path)

    return all_surfaces


def compare_with_baseline(
    surfaces_252: dict,
    surfaces_504: dict,
) -> pd.DataFrame:
    """
    Compare spillover surfaces between 252 and 504 window specifications.

    Parameters
    ----------
    surfaces_252 : dict
        Exp 1 (baseline) surfaces.
    surfaces_504 : dict
        Exp 3 (sensitivity) surfaces.

    Returns
    -------
    pd.DataFrame
        Comparison table.
    """
    rows = []
    common_countries = set(surfaces_252.keys()) & set(surfaces_504.keys())

    for country in sorted(common_countries):
        ts_252 = surfaces_252[country]["total_spillover"].mean()
        ts_504 = surfaces_504[country]["total_spillover"].mean()
        nv_252 = surfaces_252[country]["net_vix"].mean()
        nv_504 = surfaces_504[country]["net_vix"].mean()

        # Stress region comparison
        high_vix_idx = [6, 7, 8]
        low_ret_idx = [0, 1, 2]
        stress_252 = surfaces_252[country]["total_spillover"][
            np.ix_(high_vix_idx, low_ret_idx)
        ].mean()
        stress_504 = surfaces_504[country]["total_spillover"][
            np.ix_(high_vix_idx, low_ret_idx)
        ].mean()

        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"
        rows.append({
            "Country": country,
            "Group": group,
            "MeanTS_252": float(ts_252),
            "MeanTS_504": float(ts_504),
            "Delta_MeanTS": float(ts_504 - ts_252),
            "StressTS_252": float(stress_252),
            "StressTS_504": float(stress_504),
            "MeanNetVIX_252": float(nv_252),
            "MeanNetVIX_504": float(nv_504),
        })

    return pd.DataFrame(rows).sort_values(["Group", "MeanTS_504"], ascending=[True, False])


def generate_outputs(
    all_surfaces: dict,
    surfaces_252: dict = None,
) -> pd.DataFrame:
    """Generate plots and tables for Exp 3."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Total spillover heatmaps
    logger.info("Plotting total spillover heatmaps (window=504)...")
    plot_all_country_heatmaps(
        all_surfaces,
        metric="total_spillover",
        output_dir=RESULTS_DIR / "total_spillover",
        window_label=WINDOW_LABEL,
    )

    # Net VIX spillover heatmaps
    logger.info("Plotting net VIX spillover heatmaps (window=504)...")
    plot_all_country_heatmaps(
        all_surfaces,
        metric="net_vix",
        output_dir=RESULTS_DIR / "net_spillover",
        cmap="RdBu_r",
        window_label=WINDOW_LABEL,
    )

    # Group comparison
    dev_surfaces = {c: all_surfaces[c] for c in DEVELOPED_COUNTRIES if c in all_surfaces}
    em_surfaces = {c: all_surfaces[c] for c in EMERGING_COUNTRIES if c in all_surfaces}

    plot_group_comparison(
        dev_surfaces,
        em_surfaces,
        metric="total_spillover",
        output_dir=RESULTS_DIR,
        window_label=WINDOW_LABEL,
    )

    # Summary table
    summary_rows = []
    for country, surfaces in all_surfaces.items():
        ts = surfaces["total_spillover"]
        nv = surfaces["net_vix"]
        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"

        high_vix_idx = [6, 7, 8]
        low_ret_idx = [0, 1, 2]
        stress_ts = ts[np.ix_(high_vix_idx, low_ret_idx)].mean()

        summary_rows.append({
            "Country": country,
            "Group": group,
            "Mean_TotalSpillover": float(ts.mean()),
            "Stress_TotalSpillover": float(stress_ts),
            "Mean_NetVIX": float(nv.mean()),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["Group", "Mean_TotalSpillover"], ascending=[True, False]
    )
    summary_df.to_csv(RESULTS_DIR / "spillover_summary_504.csv", index=False)

    # Comparison with baseline if available
    if surfaces_252 is not None:
        comparison_df = compare_with_baseline(surfaces_252, all_surfaces)
        comparison_df.to_csv(RESULTS_DIR / "comparison_252_vs_504.csv", index=False)
        logger.info("Saved comparison table.")
        return summary_df, comparison_df

    return summary_df, None


def main() -> None:
    """Main entry point for Exp 3."""
    Path("logs").mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    processed_path = Path("data/processed/weekly_data.pkl")
    if not processed_path.exists():
        logger.error("Processed data not found. Run exp1 first.")
        sys.exit(1)

    with open(processed_path, "rb") as f:
        raw = pickle.load(f)
    vix_levels = raw["vix_levels"]
    country_returns = raw["country_returns"]

    # Run experiment
    all_surfaces = run_experiment(vix_levels, country_returns, n_jobs=1)

    # Load baseline for comparison
    baseline_path = Path("data/processed/exp1_surfaces.pkl")
    surfaces_252 = None
    if baseline_path.exists():
        with open(baseline_path, "rb") as f:
            surfaces_252 = pickle.load(f)

    # Generate outputs
    summary_df, comparison_df = generate_outputs(all_surfaces, surfaces_252)

    # Print summary
    print("\n" + "=" * 60)
    print("EXP 3 SUMMARY: Sensitivity (Window=504) Top 10 Countries")
    print("=" * 60)
    print(summary_df[["Country", "Group", "Mean_TotalSpillover", "Stress_TotalSpillover"]].head(10).to_string(index=False))

    if comparison_df is not None:
        print("\n" + "=" * 60)
        print("Comparison: 252 vs 504 Window (Mean Total Spillover)")
        print("=" * 60)
        print(comparison_df[["Country", "Group", "MeanTS_252", "MeanTS_504", "Delta_MeanTS"]].head(10).to_string(index=False))

    logger.info("Exp 3 completed. Results saved to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
