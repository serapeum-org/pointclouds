"""Ground-point classification (bare-earth extraction). (Phase 4 - migrated from digital-rivers).

Separates the points that lie on the terrain from everything standing on it (buildings, vegetation, noise). The
one method implemented is Zhang 2003's morphological top-hat filter: the cloud is reduced to a lowest-point-per-cell
grid, that grid is morphologically *opened* (eroded then dilated) with a structuring element a few cells wide, and a
point is called non-ground when it rises more than ``slope_threshold`` above the opening at its cell - the opening
being, in effect, the terrain with anything narrower than the window shaved off.

The core is numpy + ``scipy.ndimage`` alone, so it stays inside the package's GDAL-free dependency set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pointclouds.geometry import GridGeometry

if TYPE_CHECKING:
    from pointclouds.points import PointCloud

__all__ = ["classify_ground"]

#: ASPRS class codes this filter assigns.
_GROUND = 2
_NON_GROUND = 1  # "unclassified" in ASPRS; used here for everything that is not bare earth


def classify_ground(
    cloud: PointCloud,
    *,
    method: str = "zhang",
    cell_size: float = 1.0,
    window_cells: int = 5,
    slope_threshold: float = 1.0,
) -> np.ndarray:
    """Classify each point of ``cloud`` as ground or non-ground.

    Two algorithm families are named; only the first is implemented:

    * ``"zhang"`` (Zhang 2003) - a morphological top-hat filter on a lowest-point-per-cell grid. The grid is
      opened with a single ``window_cells``-wide structuring element (the original paper's multi-scale stack is
      not reproduced), and a point is non-ground when its elevation exceeds the opening at its cell by more than
      ``slope_threshold``. Fast, and good on relatively flat terrain.
    * ``"axelsson"`` (Axelsson 2000, progressive TIN densification) - declared for API parity with the upstream
      implementation but not yet written; it raises :class:`NotImplementedError`.

    Args:
        cloud: the cloud to classify; its records are loaded if they are not in memory yet.
        method: ``"zhang"`` (the default) or ``"axelsson"``.
        cell_size: the edge length, in CRS units, of the intermediate lowest-point grid. Smaller cells capture
            finer ground detail at the cost of memory. Zhang only.
        window_cells: the side length, in cells, of the square structuring element used for the morphological
            opening. Zhang only.
        slope_threshold: the elevation (in z units) a point may rise above the opening at its cell and still be
            ground; anything higher is non-ground. Zhang only.

    Returns:
        An ``(N,)`` uint8 array of ASPRS class codes parallel to the cloud's points - ``2`` (ground) or ``1``
        (non-ground). An empty cloud yields an empty uint8 array.

    Raises:
        ValueError: when ``method`` is neither ``"zhang"`` nor ``"axelsson"``; when ``cell_size`` is not
            positive; when ``window_cells`` is below ``1``; or when ``slope_threshold`` is negative.
        NotImplementedError: when ``method="axelsson"`` is requested.

    Examples:
        >>> import numpy as np
        >>> from pointclouds import PointCloud
        >>> # A flat ground plus one point standing 50 units above it.
        >>> gx, gy = np.meshgrid(np.arange(3.0), np.arange(3.0))
        >>> cloud = PointCloud(
        ...     x=np.append(gx.ravel(), 1.0), y=np.append(gy.ravel(), 1.0), z=np.append(np.zeros(9), 50.0)
        ... )
        >>> classify_ground(cloud, cell_size=1.0, window_cells=3).tolist()
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 1]
    """
    if method not in ("zhang", "axelsson"):
        raise ValueError(f"method must be 'zhang' or 'axelsson'; got {method!r}")
    if method == "axelsson":
        raise NotImplementedError(
            "the Axelsson 2000 TIN-progressive ground filter is not implemented; use method='zhang' for the "
            "morphological top-hat filter, or pre-classify the cloud with PDAL / lasground"
        )
    if cell_size <= 0:
        raise ValueError(f"cell_size must be positive; got {cell_size!r}")
    if window_cells < 1:
        raise ValueError(f"window_cells must be >= 1; got {window_cells!r}")
    if slope_threshold < 0:
        raise ValueError(f"slope_threshold must be non-negative; got {slope_threshold!r}")

    from scipy.ndimage import grey_opening

    x, y, z = cloud.x, cloud.y, cloud.z
    if x.size == 0:
        return np.empty(0, dtype=np.uint8)

    # The working grid covers the cloud's own extent. A strip of points sharing one x or one y has no area, so a
    # degenerate grid (at least one row and one column) is asked for rather than refused.
    extent = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
    grid = GridGeometry.from_extent(extent, cell_size, allow_degenerate=True)
    row, col = grid.cell_index(x, y)

    # Lowest z per cell. Empty cells stay +inf, then take the global minimum so the opening kernel has a finite
    # surface to work on rather than propagating inf into its neighbours.
    min_grid = np.full(grid.shape, np.inf, dtype=np.float64)
    np.minimum.at(min_grid, (row, col), z)
    finite = np.isfinite(min_grid)
    if not finite.any():
        return np.full(x.size, _NON_GROUND, dtype=np.uint8)
    min_grid = np.where(finite, min_grid, float(np.min(min_grid[finite])))

    opened = grey_opening(min_grid, size=int(window_cells))
    is_ground = (z - opened[row, col]) <= slope_threshold
    return np.where(is_ground, _GROUND, _NON_GROUND).astype(np.uint8)
