"""
Exp 2: Robustness — Cross-Quantilogram Dependence between VIX and
Selected Stock Markets.

Methodology:
- Cross-quantilogram following Han et al. (2016)
- Country selection: top-5 developed + top-5 emerging by |correlation| with VIX
- Quantile grid: {0.1, ..., 0.9} x {0.1, ..., 0.9}
- Lags: 1 to 12 weekly
- Significance: Ljung-Box Q statistic

Replication notes:
- Country selection rule: top-5 per group by |Pearson correlation| with VIX
- K_max = 12 weekly lags (documented choice)
- Full-sample quantile thresholds used
"""

import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import load_processed_data
from src.data.tickers import DEVELOPED_COUNTRIES, EMERGING_COUNTRIES
from src.models.cross_quantilogram import (
    QUANTILE_GRID,
    compute_full_cross_quantilogram_grid,
)
from src.plots.heatmaps import plot_cross_quantilogram_heatmap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/exp2.log"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results/exp2")
MAX_LAG = 12
TOP_N = 5  # Top N countries per group


def select_countries(
    vix_levels: dict,
    country_returns: dict,
    top_n: int = TOP_N,
) -> list[str]:
    """
    Select top-N countries per group by absolute Pearson correlation with VIX.

    Parameters
    ----------
    vix_levels : dict
        Per-country aligned VIX level series.
    country_returns : dict
        Per-country aligned weekly log return series.
    top_n : int
        Number of countries to select per group.

    Returns
    -------
    list[str]
        Selected country names.
    """
    correlations = {}
    for country, ret in country_returns.items():
        vix_s = vix_levels.get(country)
        if vix_s is None:
            continue
        common_idx = vix_s.dropna().index.intersection(ret.dropna().index)
        if len(common_idx) < 50:
            continue
        corr = float(np.corrcoef(
            vix_s.loc[common_idx].values,
            ret.loc[common_idx].values,
        )[0, 1])
        correlations[country] = abs(corr)

    # Select top-N per group
    dev_corrs = {c: v for c, v in correlations.items() if c in DEVELOPED_COUNTRIES}
    em_corrs = {c: v for c, v in correlations.items() if c in EMERGING_COUNTRIES}

    dev_selected = sorted(dev_corrs, key=dev_corrs.get, reverse=True)[:top_n]
    em_selected = sorted(em_corrs, key=em_corrs.get, reverse=True)[:top_n]

    selected = dev_selected + em_selected
    logger.info("Selected countries for Exp 2:")
    logger.info("  Developed: %s", dev_selected)
    logger.info("  Emerging: %s", em_selected)

    # Log correlations
    for c in selected:
        logger.info("  %s: |corr| = %.4f", c, correlations.get(c, np.nan))

    return selected


def run_experiment(
    vix_levels: dict,
    country_returns: dict,
    selected_countries: list[str],
) -> dict:
    """
    Run cross-quantilogram analysis for selected countries.

    Parameters
    ----------
    vix_levels : dict
        Per-country aligned VIX level series.
    country_returns : dict
        Per-country aligned weekly log return series.
    selected_countries : list[str]
        Countries to analyze.

    Returns
    -------
    dict
        Country -> cross-quantilogram results.
    """
    cache_path = Path("data/processed/exp2_cq_results.pkl")
    if cache_path.exists():
        logger.info("Loading cached Exp 2 results.")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    results = {}
    for i, country in enumerate(selected_countries):
        if country not in country_returns:
            logger.warning("Country %s not in data, skipping.", country)
            continue

        logger.info(
            "Computing cross-quantilogram for %s (%d/%d)",
            country,
            i + 1,
            len(selected_countries),
        )

        vix_s = vix_levels.get(country)
        if vix_s is None:
            vix_s = next(iter(vix_levels.values()))

        cq_results = compute_full_cross_quantilogram_grid(
            vix=vix_s,
            returns=country_returns[country],
            quantile_grid=QUANTILE_GRID,
            max_lag=MAX_LAG,
        )
        results[country] = cq_results
        logger.info(
            "  %s: max |CQ| = %.4f, min LB p-val = %.4f",
            country,
            float(cq_results["mean_cq"].max()),
            float(cq_results["lb_pval"].min()),
        )

    with open(cache_path, "wb") as f:
        pickle.dump(results, f)
    logger.info("Cached Exp 2 results.")

    return results


def generate_outputs(
    cq_results: dict,
    vix_levels: dict,
    country_returns: dict,
) -> pd.DataFrame:
    """Generate plots and summary table for Exp 2."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for country, res in cq_results.items():
        # Plot cross-quantilogram heatmap
        plot_cross_quantilogram_heatmap(
            mean_cq=res["mean_cq"],
            lb_pval=res["lb_pval"],
            country=country,
            output_dir=RESULTS_DIR,
        )

        # Identify stress region: high VIX (rows 6-8) / low returns (cols 0-2)
        high_vix_idx = [6, 7, 8]
        low_ret_idx = [0, 1, 2]
        stress_cq = res["mean_cq"][np.ix_(high_vix_idx, low_ret_idx)].mean()
        stress_sig = (res["lb_pval"][np.ix_(high_vix_idx, low_ret_idx)] < 0.05).mean()

        # Direct region: low VIX/low ret + high VIX/high ret
        low_vix_idx = [0, 1, 2]
        high_ret_idx = [6, 7, 8]
        direct_cq = (
            res["mean_cq"][np.ix_(low_vix_idx, low_ret_idx)].mean()
            + res["mean_cq"][np.ix_(high_vix_idx, high_ret_idx)].mean()
        ) / 2

        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"
        summary_rows.append({
            "Country": country,
            "Group": group,
            "Mean_CQ": float(res["mean_cq"].mean()),
            "Stress_CQ": float(stress_cq),
            "Direct_CQ": float(direct_cq),
            "Stress_Sig_Frac": float(stress_sig),
            "N_Sig_Cells": int((res["lb_pval"] < 0.05).sum()),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "Mean_CQ", ascending=False
    )
    summary_df.to_csv(RESULTS_DIR / "cross_quantilogram_summary.csv", index=False)
    logger.info("Saved cross-quantilogram summary.")

    return summary_df


def main() -> None:
    """Main entry point for Exp 2."""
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

    # Select countries
    selected_countries = select_countries(vix_levels, country_returns, top_n=TOP_N)

    # Run experiment
    cq_results = run_experiment(vix_levels, country_returns, selected_countries)

    # Generate outputs
    summary_df = generate_outputs(cq_results, vix_levels, country_returns)

    # Print summary
    print("\n" + "=" * 60)
    print("EXP 2 SUMMARY: Cross-Quantilogram Results")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    print("\nKey finding: Stress region (high VIX / low returns) CQ vs Direct CQ")
    for _, row in summary_df.iterrows():
        ratio = row["Stress_CQ"] / (row["Direct_CQ"] + 1e-10)
        print(f"  {row['Country']}: Stress={row['Stress_CQ']:.4f}, Direct={row['Direct_CQ']:.4f}, Ratio={ratio:.2f}")

    logger.info("Exp 2 completed. Results saved to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
