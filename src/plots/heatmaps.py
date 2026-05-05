"""
Heatmap and visualization utilities for quantile-on-quantile connectedness.

Produces 9x9 heatmaps for average total spillover and net spillover surfaces.
Heatmap orientation follows the paper's convention:
  - Rows (y-axis): tau_VIX (bottom = 0.1, top = 0.9)
  - Columns (x-axis): tau_return (left = 0.1, right = 0.9)
  - Bottom-left = low VIX / low returns (directly related)
  - Top-right = high VIX / high returns (directly related)
  - Top-left = high VIX / low returns (indirectly related, stress state)
  - Bottom-right = low VIX / high returns (indirectly related)
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

QUANTILE_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
RESULTS_DIR = Path("results")


def plot_spillover_heatmap(
    surface: np.ndarray,
    title: str,
    country: str,
    metric: str,
    output_dir: Path = RESULTS_DIR,
    cmap: str = "YlOrRd",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    fmt: str = ".2f",
    figsize: tuple[float, float] = (8, 6),
    save: bool = True,
    show: bool = False,
) -> plt.Figure:
    """
    Plot a 9x9 quantile-on-quantile spillover heatmap.

    Parameters
    ----------
    surface : np.ndarray
        9x9 array of spillover values. Row i = tau_VIX[i], Col j = tau_ret[j].
    title : str
        Plot title.
    country : str
        Country name for labeling.
    metric : str
        Metric name (e.g., 'total_spillover', 'net_vix').
    output_dir : Path
        Directory to save the figure.
    cmap : str
        Colormap name.
    vmin, vmax : float, optional
        Color scale limits.
    fmt : str
        Number format for annotations.
    figsize : tuple
        Figure size.
    save : bool
        Whether to save the figure.
    show : bool
        Whether to display the figure.

    Returns
    -------
    plt.Figure
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Flip rows so that tau_VIX=0.9 is at the top (paper convention)
    surface_plot = surface[::-1, :]

    fig, ax = plt.subplots(figsize=figsize)

    Q = surface_plot.shape[0]
    q_labels = [f"{q:.1f}" for q in np.linspace(0.1, 0.9, Q)]
    sns.heatmap(
        surface_plot,
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        annot=True,
        fmt=fmt,
        linewidths=0.3,
        linecolor="gray",
        xticklabels=q_labels,
        yticklabels=q_labels[::-1],
        cbar_kws={"shrink": 0.8},
    )

    ax.set_xlabel("Quantile of Stock Returns (τ₂)", fontsize=11)
    ax.set_ylabel("Quantile of VIX (τ₁)", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    plt.tight_layout()

    if save:
        safe_country = country.replace(" ", "_").replace("/", "_")
        fname = output_dir / f"{safe_country}_{metric}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        logger.info("Saved heatmap: %s", fname)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_all_country_heatmaps(
    all_surfaces: dict[str, dict[str, np.ndarray]],
    metric: str,
    output_dir: Path = RESULTS_DIR,
    cmap: str = "YlOrRd",
    window_label: str = "252",
) -> None:
    """
    Plot heatmaps for all countries for a given metric.

    Parameters
    ----------
    all_surfaces : dict[str, dict[str, np.ndarray]]
        Mapping country -> surfaces dict.
    metric : str
        Which surface to plot ('total_spillover', 'net_vix', etc.).
    output_dir : Path
        Output directory.
    cmap : str
        Colormap.
    window_label : str
        Window size label for titles.
    """
    metric_titles = {
        "total_spillover": "Average Total Spillover Index (%)",
        "net_vix": "Average Net VIX Spillover",
        "net_ret": "Average Net Return Spillover",
        "to_vix": "Average TO VIX Spillover",
        "from_vix": "Average FROM VIX Spillover",
    }
    title_base = metric_titles.get(metric, metric)

    # Determine global color scale
    all_vals = []
    for country, surfaces in all_surfaces.items():
        if metric in surfaces:
            all_vals.extend(surfaces[metric].flatten())

    if all_vals:
        vmin = float(np.percentile(all_vals, 2))
        vmax = float(np.percentile(all_vals, 98))
    else:
        vmin, vmax = None, None

    # Use diverging colormap for net spillovers
    if "net" in metric:
        cmap = "RdBu_r"
        abs_max = max(abs(vmin or 0), abs(vmax or 0))
        vmin, vmax = -abs_max, abs_max

    for country, surfaces in all_surfaces.items():
        if metric not in surfaces:
            continue
        title = f"{country}: {title_base}\n(Window={window_label} obs)"
        plot_spillover_heatmap(
            surface=surfaces[metric],
            title=title,
            country=country,
            metric=f"w{window_label}_{metric}",
            output_dir=output_dir,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )


def plot_vix_time_series(
    vix_series,
    output_dir: Path = RESULTS_DIR,
    show: bool = False,
) -> plt.Figure:
    """
    Plot VIX time series with crisis annotations.

    Parameters
    ----------
    vix_series : pd.Series
        Weekly VIX closing level series.
    output_dir : Path
        Output directory.
    show : bool
        Whether to display the figure.

    Returns
    -------
    plt.Figure
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(vix_series.index, vix_series.values, color="steelblue", linewidth=0.8)
    ax.fill_between(
        vix_series.index, vix_series.values, alpha=0.2, color="steelblue"
    )

    # Crisis annotations
    crises = {
        "Asian Crisis\n(1997)": "1997-07-01",
        "GFC\n(2008)": "2008-09-15",
        "COVID-19\n(2020)": "2020-03-16",
    }
    for label, date in crises.items():
        try:
            import pandas as pd
            d = pd.Timestamp(date)
            if d in vix_series.index or (
                vix_series.index.min() <= d <= vix_series.index.max()
            ):
                ax.axvline(d, color="red", linestyle="--", alpha=0.6, linewidth=1)
                ax.text(
                    d,
                    vix_series.max() * 0.95,
                    label,
                    fontsize=7,
                    color="red",
                    ha="center",
                )
        except Exception:
            pass

    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("VIX Level", fontsize=11)
    ax.set_title("CBOE VIX Index — Weekly Closing Level (1995–2023)", fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = output_dir / "vix_time_series.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    logger.info("Saved VIX time series: %s", fname)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_group_comparison(
    developed_surfaces: dict[str, dict[str, np.ndarray]],
    emerging_surfaces: dict[str, dict[str, np.ndarray]],
    metric: str = "total_spillover",
    output_dir: Path = RESULTS_DIR,
    window_label: str = "252",
) -> plt.Figure:
    """
    Plot average heatmaps for developed vs emerging market groups.

    Parameters
    ----------
    developed_surfaces : dict
        Surfaces for developed market countries.
    emerging_surfaces : dict
        Surfaces for emerging market countries.
    metric : str
        Metric to compare.
    output_dir : Path
        Output directory.
    window_label : str
        Window size label.

    Returns
    -------
    plt.Figure
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    def _group_average(surfaces_dict: dict) -> np.ndarray:
        arrays = [
            s[metric] for s in surfaces_dict.values() if metric in s
        ]
        if not arrays:
            return np.zeros((9, 9))
        return np.mean(arrays, axis=0)

    dev_avg = _group_average(developed_surfaces)
    em_avg = _group_average(emerging_surfaces)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, data, group_name in zip(
        axes,
        [dev_avg, em_avg],
        ["Developed Markets", "Emerging Markets"],
    ):
        data_plot = data[::-1, :]
        Q = data_plot.shape[0]
        q_labels = [f"{q:.1f}" for q in np.linspace(0.1, 0.9, Q)]
        sns.heatmap(
            data_plot,
            ax=ax,
            cmap="YlOrRd",
            annot=True,
            fmt=".2f",
            linewidths=0.3,
            linecolor="gray",
            xticklabels=q_labels,
            yticklabels=q_labels[::-1],
            cbar_kws={"shrink": 0.8},
        )
        ax.set_xlabel("Quantile of Stock Returns (τ₂)", fontsize=10)
        ax.set_ylabel("Quantile of VIX (τ₁)", fontsize=10)
        ax.set_title(
            f"{group_name}: Avg {metric.replace('_', ' ').title()}\n(Window={window_label})",
            fontsize=11,
            fontweight="bold",
        )

    plt.tight_layout()
    fname = output_dir / f"group_comparison_{metric}_w{window_label}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    logger.info("Saved group comparison: %s", fname)
    plt.close(fig)
    return fig


def plot_cross_quantilogram_heatmap(
    mean_cq: np.ndarray,
    lb_pval: np.ndarray,
    country: str,
    output_dir: Path = RESULTS_DIR,
    show: bool = False,
) -> plt.Figure:
    """
    Plot cross-quantilogram mean absolute values with significance overlay.

    Parameters
    ----------
    mean_cq : np.ndarray
        9x9 array of mean |cross-quantilogram| over lags.
    lb_pval : np.ndarray
        9x9 array of Ljung-Box p-values.
    country : str
        Country name.
    output_dir : Path
        Output directory.
    show : bool
        Whether to display.

    Returns
    -------
    plt.Figure
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Flip for paper orientation
    cq_plot = mean_cq[::-1, :]
    pval_plot = lb_pval[::-1, :]

    fig, ax = plt.subplots(figsize=(8, 6))

    Q = cq_plot.shape[0]
    q_labels = [f"{q:.1f}" for q in np.linspace(0.1, 0.9, Q)]

    sns.heatmap(
        cq_plot,
        ax=ax,
        cmap="Blues",
        annot=True,
        fmt=".3f",
        linewidths=0.3,
        linecolor="gray",
        xticklabels=q_labels,
        yticklabels=q_labels[::-1],
        cbar_kws={"shrink": 0.8},
    )

    # Overlay significance markers
    for i in range(Q):
        for j in range(Q):
            if pval_plot[i, j] < 0.05:
                ax.add_patch(
                    plt.Rectangle(
                        (j, i), 1, 1,
                        fill=False,
                        edgecolor="red",
                        linewidth=1.5,
                    )
                )

    ax.set_xlabel("Quantile of Stock Returns (τ₂)", fontsize=11)
    ax.set_ylabel("Quantile of VIX (τ₁)", fontsize=11)
    ax.set_title(
        f"{country}: Mean |Cross-Quantilogram|\n(Red border = significant at 5%)",
        fontsize=11,
        fontweight="bold",
    )

    plt.tight_layout()
    safe_country = country.replace(" ", "_").replace("/", "_")
    fname = output_dir / f"{safe_country}_cross_quantilogram.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    logger.info("Saved cross-quantilogram: %s", fname)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
