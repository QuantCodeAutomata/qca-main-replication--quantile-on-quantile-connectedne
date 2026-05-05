"""
Main pipeline: Run all three experiments sequentially.

Usage:
    python exp/run_all.py [--fast]

Options:
    --fast    Use reduced quantile grid (3x3) and step=10 for quick validation.
              Full run uses 9x9 grid and step=1 (very slow for 40 countries).
"""

import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.connectedness.rolling_engine import QUANTILE_GRID, run_all_countries
from src.data.loader import compute_descriptive_stats, load_all_data
from src.data.tickers import DEVELOPED_COUNTRIES, EMERGING_COUNTRIES
from src.models.cross_quantilogram import (
    QUANTILE_GRID as CQ_GRID,
    compute_full_cross_quantilogram_grid,
)
from src.plots.heatmaps import (
    plot_all_country_heatmaps,
    plot_cross_quantilogram_heatmap,
    plot_group_comparison,
    plot_vix_time_series,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/run_all.log"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all QQ-connectedness experiments")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced grid and step for quick validation",
    )
    parser.add_argument(
        "--countries",
        nargs="+",
        default=None,
        help="Subset of countries to process (default: all)",
    )
    return parser.parse_args()


def load_data() -> dict:
    """Load or download all data."""
    processed_path = Path("data/processed/weekly_data.pkl")
    if processed_path.exists():
        logger.info("Loading cached processed data.")
        with open(processed_path, "rb") as f:
            return pickle.load(f)
    else:
        logger.info("Downloading data from Yahoo Finance...")
        load_all_data(scale_returns=100.0, cache=True)
        with open(processed_path, "rb") as f:
            return pickle.load(f)


def run_exp1(
    raw: dict,
    quantile_grid: list,
    window: int,
    step: int,
    countries: list = None,
) -> dict:
    """Run Exp 1: Main replication (window=252)."""
    logger.info("=" * 60)
    logger.info("EXP 1: Main Replication (window=%d)", window)
    logger.info("=" * 60)

    cache_path = Path(f"data/processed/exp1_surfaces_w{window}.pkl")
    if cache_path.exists():
        logger.info("Loading cached Exp 1 results.")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    all_surfaces = run_all_countries(
        vix_levels=raw["vix_levels"],
        country_returns=raw["country_returns"],
        window=window,
        quantile_grid=quantile_grid,
        forecast_horizon=4,
        max_lag=4,
        step=step,
        countries=countries,
        n_jobs=1,
    )
    elapsed = time.time() - t0
    logger.info("Exp 1 completed in %.1f seconds.", elapsed)

    with open(cache_path, "wb") as f:
        pickle.dump(all_surfaces, f)

    return all_surfaces


def run_exp2(
    raw: dict,
    quantile_grid: list,
    max_lag: int = 12,
    top_n: int = 5,
) -> dict:
    """Run Exp 2: Cross-quantilogram robustness."""
    logger.info("=" * 60)
    logger.info("EXP 2: Cross-Quantilogram Robustness")
    logger.info("=" * 60)

    cache_path = Path("data/processed/exp2_cq_results.pkl")
    if cache_path.exists():
        logger.info("Loading cached Exp 2 results.")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    # Select countries by |correlation| with VIX
    correlations = {}
    for country, ret in raw["country_returns"].items():
        vix_s = raw["vix_levels"].get(country)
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

    dev_corrs = {c: v for c, v in correlations.items() if c in DEVELOPED_COUNTRIES}
    em_corrs = {c: v for c, v in correlations.items() if c in EMERGING_COUNTRIES}
    dev_sel = sorted(dev_corrs, key=dev_corrs.get, reverse=True)[:top_n]
    em_sel = sorted(em_corrs, key=em_corrs.get, reverse=True)[:top_n]
    selected = dev_sel + em_sel

    logger.info("Selected countries: %s", selected)

    results = {}
    for i, country in enumerate(selected):
        if country not in raw["country_returns"]:
            continue
        logger.info("CQ for %s (%d/%d)", country, i + 1, len(selected))
        vix_s = raw["vix_levels"].get(country, next(iter(raw["vix_levels"].values())))
        cq_res = compute_full_cross_quantilogram_grid(
            vix=vix_s,
            returns=raw["country_returns"][country],
            quantile_grid=quantile_grid,
            max_lag=max_lag,
        )
        results[country] = cq_res

    with open(cache_path, "wb") as f:
        pickle.dump(results, f)

    return results


def run_exp3(
    raw: dict,
    quantile_grid: list,
    window: int,
    step: int,
    countries: list = None,
) -> dict:
    """Run Exp 3: Sensitivity (window=504)."""
    logger.info("=" * 60)
    logger.info("EXP 3: Sensitivity (window=%d)", window)
    logger.info("=" * 60)

    cache_path = Path(f"data/processed/exp3_surfaces_w{window}.pkl")
    if cache_path.exists():
        logger.info("Loading cached Exp 3 results.")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    all_surfaces = run_all_countries(
        vix_levels=raw["vix_levels"],
        country_returns=raw["country_returns"],
        window=window,
        quantile_grid=quantile_grid,
        forecast_horizon=4,
        max_lag=4,
        step=step,
        countries=countries,
        n_jobs=1,
    )
    elapsed = time.time() - t0
    logger.info("Exp 3 completed in %.1f seconds.", elapsed)

    with open(cache_path, "wb") as f:
        pickle.dump(all_surfaces, f)

    return all_surfaces


def generate_exp1_outputs(
    all_surfaces: dict,
    raw: dict,
    window_label: str,
) -> pd.DataFrame:
    """Generate all Exp 1 outputs."""
    results_dir = Path(f"results/exp1")
    results_dir.mkdir(parents=True, exist_ok=True)

    # VIX time series
    ref_country = "USA" if "USA" in raw["vix_levels"] else list(raw["vix_levels"].keys())[0]
    vix_series = raw["vix_levels"][ref_country]
    plot_vix_time_series(vix_series, output_dir=results_dir)

    # Descriptive statistics
    dev_ret = {c: raw["country_returns"][c] for c in DEVELOPED_COUNTRIES if c in raw["country_returns"]}
    em_ret = {c: raw["country_returns"][c] for c in EMERGING_COUNTRIES if c in raw["country_returns"]}
    dev_stats = compute_descriptive_stats(dev_ret, vix_series=vix_series)
    em_stats = compute_descriptive_stats(em_ret)
    dev_stats.to_csv(results_dir / "descriptive_stats_developed.csv")
    em_stats.to_csv(results_dir / "descriptive_stats_emerging.csv")

    # Heatmaps
    plot_all_country_heatmaps(all_surfaces, "total_spillover",
                               output_dir=results_dir / "total_spillover",
                               window_label=window_label)
    plot_all_country_heatmaps(all_surfaces, "net_vix",
                               output_dir=results_dir / "net_spillover",
                               cmap="RdBu_r", window_label=window_label)

    # Group comparison
    dev_surf = {c: all_surfaces[c] for c in DEVELOPED_COUNTRIES if c in all_surfaces}
    em_surf = {c: all_surfaces[c] for c in EMERGING_COUNTRIES if c in all_surfaces}
    plot_group_comparison(dev_surf, em_surf, "total_spillover",
                          output_dir=results_dir, window_label=window_label)
    plot_group_comparison(dev_surf, em_surf, "net_vix",
                          output_dir=results_dir, window_label=window_label)

    # Summary table
    rows = []
    for country, surfaces in all_surfaces.items():
        ts = surfaces["total_spillover"]
        nv = surfaces["net_vix"]
        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"
        Q = ts.shape[0]
        n_tail = max(1, Q // 3)
        hi = list(range(Q - n_tail, Q))
        lo = list(range(0, n_tail))
        rows.append({
            "Country": country, "Group": group,
            "Mean_TS": float(ts.mean()),
            "Stress_TS": float(ts[np.ix_(hi, lo)].mean()),
            "Direct_TS": float((ts[np.ix_(lo, lo)].mean() + ts[np.ix_(hi, hi)].mean()) / 2),
            "Mean_NetVIX": float(nv.mean()),
        })
    summary = pd.DataFrame(rows).sort_values(["Group", "Mean_TS"], ascending=[True, False])
    summary.to_csv(results_dir / "spillover_summary.csv", index=False)
    return summary


def generate_exp2_outputs(cq_results: dict) -> pd.DataFrame:
    """Generate all Exp 2 outputs."""
    results_dir = Path("results/exp2")
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for country, res in cq_results.items():
        plot_cross_quantilogram_heatmap(
            mean_cq=res["mean_cq"],
            lb_pval=res["lb_pval"],
            country=country,
            output_dir=results_dir,
        )
        Q = res["mean_cq"].shape[0]
        n_tail = max(1, Q // 3)
        hi = list(range(Q - n_tail, Q))
        lo = list(range(0, n_tail))
        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"
        rows.append({
            "Country": country, "Group": group,
            "Mean_CQ": float(res["mean_cq"].mean()),
            "Stress_CQ": float(res["mean_cq"][np.ix_(hi, lo)].mean()),
            "N_Sig": int((res["lb_pval"] < 0.05).sum()),
        })
    summary = pd.DataFrame(rows).sort_values("Mean_CQ", ascending=False)
    summary.to_csv(results_dir / "cross_quantilogram_summary.csv", index=False)
    return summary


def generate_exp3_outputs(
    all_surfaces: dict,
    surfaces_252: dict,
    window_label: str,
) -> tuple:
    """Generate all Exp 3 outputs."""
    results_dir = Path("results/exp3")
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_all_country_heatmaps(all_surfaces, "total_spillover",
                               output_dir=results_dir / "total_spillover",
                               window_label=window_label)
    plot_all_country_heatmaps(all_surfaces, "net_vix",
                               output_dir=results_dir / "net_spillover",
                               cmap="RdBu_r", window_label=window_label)

    dev_surf = {c: all_surfaces[c] for c in DEVELOPED_COUNTRIES if c in all_surfaces}
    em_surf = {c: all_surfaces[c] for c in EMERGING_COUNTRIES if c in all_surfaces}
    plot_group_comparison(dev_surf, em_surf, "total_spillover",
                          output_dir=results_dir, window_label=window_label)

    rows = []
    for country, surfaces in all_surfaces.items():
        ts = surfaces["total_spillover"]
        nv = surfaces["net_vix"]
        group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"
        Q = ts.shape[0]
        n_tail = max(1, Q // 3)
        hi = list(range(Q - n_tail, Q))
        lo = list(range(0, n_tail))
        rows.append({
            "Country": country, "Group": group,
            "Mean_TS_504": float(ts.mean()),
            "Stress_TS_504": float(ts[np.ix_(hi, lo)].mean()),
            "Mean_NetVIX_504": float(nv.mean()),
        })
    summary = pd.DataFrame(rows).sort_values(["Group", "Mean_TS_504"], ascending=[True, False])
    summary.to_csv(results_dir / "spillover_summary_504.csv", index=False)

    # Comparison
    if surfaces_252:
        comp_rows = []
        for country in set(all_surfaces.keys()) & set(surfaces_252.keys()):
            ts_252 = surfaces_252[country]["total_spillover"].mean()
            ts_504 = all_surfaces[country]["total_spillover"].mean()
            group = "Developed" if country in DEVELOPED_COUNTRIES else "Emerging"
            comp_rows.append({
                "Country": country, "Group": group,
                "MeanTS_252": float(ts_252),
                "MeanTS_504": float(ts_504),
                "Delta": float(ts_504 - ts_252),
            })
        comp_df = pd.DataFrame(comp_rows).sort_values(["Group", "MeanTS_504"], ascending=[True, False])
        comp_df.to_csv(results_dir / "comparison_252_vs_504.csv", index=False)
        return summary, comp_df

    return summary, None


def update_results_md(
    summary1: pd.DataFrame,
    summary2: pd.DataFrame,
    summary3: pd.DataFrame,
    comp_df: pd.DataFrame = None,
) -> None:
    """Update RESULTS.md with actual computed metrics."""
    results_path = Path("results/RESULTS.md")

    dev1 = summary1[summary1["Group"] == "Developed"]["Mean_TS"].mean()
    em1 = summary1[summary1["Group"] == "Emerging"]["Mean_TS"].mean()

    lines = [
        "# Results: Quantile-on-Quantile Connectedness — VIX and Global Stock Markets\n",
        "\n## Overview\n",
        "Replication of quantile-on-quantile connectedness analysis between the CBOE VIX\n",
        "and 40 global stock markets using rolling bivariate QVAR.\n",
        "\n---\n",
        "\n## Experiment 1: Main Replication (Rolling Window = 252)\n",
        "\n### Key Metrics\n",
        f"- **Developed markets avg total spillover**: {dev1:.2f}%\n",
        f"- **Emerging markets avg total spillover**: {em1:.2f}%\n",
        f"- **Developed > Emerging**: {'YES' if dev1 > em1 else 'NO'}\n",
        "\n### Top 10 Countries by Mean Total Spillover\n",
        "```\n",
        summary1[["Country", "Group", "Mean_TS", "Stress_TS"]].head(10).to_string(index=False),
        "\n```\n",
        "\n### Stress vs Direct Quantile Spillovers\n",
        "```\n",
        summary1[["Country", "Group", "Stress_TS", "Direct_TS"]].head(10).to_string(index=False),
        "\n```\n",
        "\n---\n",
        "\n## Experiment 2: Cross-Quantilogram Robustness\n",
        "\n### Selected Countries and Results\n",
        "```\n",
        summary2.to_string(index=False),
        "\n```\n",
        "\n---\n",
        "\n## Experiment 3: Sensitivity (Rolling Window = 504)\n",
        "\n### Key Metrics\n",
    ]

    if summary3 is not None:
        dev3 = summary3[summary3["Group"] == "Developed"]["Mean_TS_504"].mean()
        em3 = summary3[summary3["Group"] == "Emerging"]["Mean_TS_504"].mean()
        lines += [
            f"- **Developed markets avg total spillover (504)**: {dev3:.2f}%\n",
            f"- **Emerging markets avg total spillover (504)**: {em3:.2f}%\n",
        ]

    if comp_df is not None:
        lines += [
            "\n### Comparison 252 vs 504 Window\n",
            "```\n",
            comp_df.head(10).to_string(index=False),
            "\n```\n",
        ]

    lines += [
        "\n---\n",
        "\n## Replication Notes\n",
        "| Issue | Resolution |\n",
        "|-------|------------|\n",
        "| Paper reports 1054 obs | Inconsistency documented; actual count used |\n",
        "| '1 year' = 252 weekly obs | Numerical value 252 used |\n",
        "| '2 years' = 504 weekly obs | Numerical value 504 used |\n",
        "| Data source | Yahoo Finance (deviation from Refinitiv Eikon/LSEG) |\n",
        "| Lag search range | BIC over lags 1–4 per window |\n",
        "| Country subset for Exp 2 | Top-5 per group by |correlation| with VIX |\n",
        "| K_max for cross-quantilogram | 12 weekly lags |\n",
    ]

    with open(results_path, "w") as f:
        f.writelines(lines)
    logger.info("Updated RESULTS.md")


def main() -> None:
    """Main pipeline entry point."""
    Path("logs").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    args = parse_args()

    # Configuration
    if args.fast:
        quantile_grid = [0.1, 0.3, 0.5, 0.7, 0.9]  # 5x5 = 25 pairs
        step_252 = 20
        step_504 = 20
        max_lag_cq = 5
        logger.info("FAST MODE: 5x5 grid, step=20")
    else:
        quantile_grid = QUANTILE_GRID  # 9x9 = 81 pairs
        step_252 = 1
        step_504 = 1
        max_lag_cq = 12
        logger.info("FULL MODE: 9x9 grid, step=1")

    # Load data
    raw = load_data()
    logger.info(
        "Data loaded: %d countries",
        len(raw["country_returns"]),
    )

    countries = args.countries

    # Exp 1
    surfaces_252 = run_exp1(raw, quantile_grid, window=252, step=step_252, countries=countries)
    summary1 = generate_exp1_outputs(surfaces_252, raw, window_label="252")

    # Exp 2
    cq_results = run_exp2(raw, quantile_grid, max_lag=max_lag_cq)
    summary2 = generate_exp2_outputs(cq_results)

    # Exp 3
    surfaces_504 = run_exp3(raw, quantile_grid, window=504, step=step_504, countries=countries)
    summary3, comp_df = generate_exp3_outputs(surfaces_504, surfaces_252, window_label="504")

    # Update RESULTS.md
    update_results_md(summary1, summary2, summary3, comp_df)

    # Final summary
    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 70)
    print(f"\nExp 1 — Countries processed: {len(surfaces_252)}")
    print(f"Exp 2 — Countries analyzed: {len(cq_results)}")
    print(f"Exp 3 — Countries processed: {len(surfaces_504)}")
    print(f"\nResults saved to: results/")
    print(f"RESULTS.md updated.")


if __name__ == "__main__":
    main()
