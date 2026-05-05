"""
Spillover metrics from row-normalized GFEVD for bivariate QVAR systems.

For a bivariate system x_t = (VIX_t, r_{i,t})', the 2x2 normalized GFEVD
matrix gSOT has entries:
    gSOT[0,0] = VIX -> VIX (own)
    gSOT[0,1] = returns -> VIX (FROM returns TO VIX)
    gSOT[1,0] = VIX -> returns (FROM VIX TO returns)
    gSOT[1,1] = returns -> returns (own)

Directional spillovers:
    TO_VIX   = gSOT[1,0]  (spillover FROM returns TO VIX)
    FROM_VIX = gSOT[0,1]  (spillover FROM VIX TO returns)
    NET_VIX  = TO_VIX - FROM_VIX

    TO_ret   = gSOT[0,1]  (spillover FROM VIX TO returns)
    FROM_ret = gSOT[1,0]  (spillover FROM returns TO VIX)
    NET_ret  = TO_ret - FROM_ret

Total Spillover Index (adjusted, K=2):
    TSI = (sum_{i!=j} gSOT[i,j]) / K * 100

Custom implementation — Context7 found no library equivalent for quantile connectedness.
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpilloverMetrics:
    """
    Spillover metrics for a bivariate QVAR at a given quantile pair.

    Attributes
    ----------
    tau : tuple[float, float]
        (tau_VIX, tau_return) quantile pair.
    to_vix : float
        Spillover TO VIX (from returns).
    from_vix : float
        Spillover FROM VIX (to returns).
    net_vix : float
        Net spillover of VIX = TO_VIX - FROM_VIX.
    to_ret : float
        Spillover TO returns (from VIX).
    from_ret : float
        Spillover FROM returns (to VIX).
    net_ret : float
        Net spillover of returns = TO_ret - FROM_ret.
    total_spillover : float
        Adjusted Total Spillover Index (%).
    gfevd : np.ndarray
        The 2x2 normalized GFEVD matrix.
    """

    tau: tuple[float, float]
    to_vix: float
    from_vix: float
    net_vix: float
    to_ret: float
    from_ret: float
    net_ret: float
    total_spillover: float
    gfevd: np.ndarray


def compute_spillovers(
    gfevd: np.ndarray,
    tau: tuple[float, float],
) -> SpilloverMetrics:
    """
    Compute directional and total spillover metrics from a 2x2 GFEVD matrix.

    Parameters
    ----------
    gfevd : np.ndarray
        Row-normalized 2x2 GFEVD matrix.
        gfevd[i,j] = fraction of variable i's forecast error variance
                     explained by shocks to variable j.
    tau : tuple[float, float]
        (tau_VIX, tau_return) quantile pair.

    Returns
    -------
    SpilloverMetrics
        Computed spillover metrics.
    """
    # Variable 0 = VIX, Variable 1 = returns
    # gfevd[i,j]: variable i's variance explained by variable j

    # TO variable i = sum_{j != i} gfevd[j, i]  (others' variance explained by i)
    # FROM variable i = sum_{j != i} gfevd[i, j]  (i's variance explained by others)

    # TO_VIX: how much VIX contributes to others' forecast error variance
    to_vix = float(gfevd[1, 0])  # returns' variance explained by VIX

    # FROM_VIX: how much of VIX's variance is explained by others
    from_vix = float(gfevd[0, 1])  # VIX's variance explained by returns

    net_vix = to_vix - from_vix

    # TO_ret: how much returns contribute to others' forecast error variance
    to_ret = float(gfevd[0, 1])  # VIX's variance explained by returns

    # FROM_ret: how much of returns' variance is explained by others
    from_ret = float(gfevd[1, 0])  # returns' variance explained by VIX

    net_ret = to_ret - from_ret

    # Validation: NET_VIX + NET_ret should equal 0
    net_sum = net_vix + net_ret
    if abs(net_sum) > 1e-8:
        logger.debug("NET sum not zero: %.2e (tau=%s)", net_sum, tau)

    # Adjusted Total Spillover Index for K=2
    # TSI = (off-diagonal sum) / K * 100
    K = 2
    off_diag_sum = gfevd[0, 1] + gfevd[1, 0]
    total_spillover = (off_diag_sum / K) * 100.0

    return SpilloverMetrics(
        tau=tau,
        to_vix=to_vix,
        from_vix=from_vix,
        net_vix=net_vix,
        to_ret=to_ret,
        from_ret=from_ret,
        net_ret=net_ret,
        total_spillover=total_spillover,
        gfevd=gfevd,
    )


def build_spillover_surfaces(
    window_spillovers: list[dict[tuple[float, float], SpilloverMetrics]],
    quantile_grid: list[float],
) -> dict[str, np.ndarray]:
    """
    Average spillover metrics across rolling windows to produce 9x9 surfaces.

    Parameters
    ----------
    window_spillovers : list[dict]
        List of per-window spillover dictionaries, each mapping
        (tau_vix, tau_ret) -> SpilloverMetrics.
    quantile_grid : list[float]
        Ordered list of quantile values, e.g. [0.1, ..., 0.9].

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys 'total_spillover', 'net_vix', 'net_ret',
        'to_vix', 'from_vix', each a 9x9 array indexed by
        (tau_vix_row, tau_ret_col).
    """
    Q = len(quantile_grid)
    surfaces = {
        "total_spillover": np.zeros((Q, Q)),
        "net_vix": np.zeros((Q, Q)),
        "net_ret": np.zeros((Q, Q)),
        "to_vix": np.zeros((Q, Q)),
        "from_vix": np.zeros((Q, Q)),
    }
    counts = np.zeros((Q, Q))

    for window_dict in window_spillovers:
        for (tau_vix, tau_ret), metrics in window_dict.items():
            if metrics is None:
                continue
            i = quantile_grid.index(tau_vix)
            j = quantile_grid.index(tau_ret)
            surfaces["total_spillover"][i, j] += metrics.total_spillover
            surfaces["net_vix"][i, j] += metrics.net_vix
            surfaces["net_ret"][i, j] += metrics.net_ret
            surfaces["to_vix"][i, j] += metrics.to_vix
            surfaces["from_vix"][i, j] += metrics.from_vix
            counts[i, j] += 1

    # Average over windows
    valid = counts > 0
    for key in surfaces:
        surfaces[key][valid] /= counts[valid]

    return surfaces
