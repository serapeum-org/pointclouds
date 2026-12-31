"""Find individual trees on a canopy height model.

:class:`TreeDetector` does the search and :func:`detect_trees` is the same as a function. The canopy height model
(typically a surface model minus a terrain model) is a plain array with its transform, and the result plain arrays
(:class:`TreeTops`), so this needs no GDAL. Turning the tops into features is a step for the `[gis]` extra.

References:
    Popescu, S. C. & Wynne, R. H. (2004). "Seeing the trees in the forest: Using LIDAR and multispectral data
    fusion with local filtering and variable window size for estimating tree height." *Photogrammetric
    Engineering & Remote Sensing* 70(5): 589-604.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from pyproj import CRS

from pointclouds._crs import as_crs
from pointclouds.geometry import Surface

__all__ = ["TreeDetector", "TreeTops", "detect_trees"]


class TreeTops(NamedTuple):
    """The tree tops found by :func:`detect_trees`, as parallel arrays.

    Index ``k`` is the k-th tree top across every field, so ``row``/``col`` locate it in the CHM raster and
    ``x``/``y`` give the same cell's centre in map coordinates.

    Attributes:
        row: ``(K,)`` int64 raster row of each top (row 0 is the CHM's first row).
        col: ``(K,)`` int64 raster column of each top.
        height: ``(K,)`` float64 canopy height at each top (the CHM value there).
        x: ``(K,)`` float64 x/easting of each top's cell centre, in ``crs``.
        y: ``(K,)`` float64 y/northing of each top's cell centre, in ``crs``.
        crs: the CRS ``x``/``y`` are expressed in, as passed to :func:`detect_trees`, or ``None``.
    """

    row: np.ndarray
    col: np.ndarray
    height: np.ndarray
    x: np.ndarray
    y: np.ndarray
    crs: CRS | None


@dataclass(frozen=True)
class TreeDetector:
    """Finds tree tops on a canopy height model by a search for local maxima.

    A cell is a top when it is the highest within a square window centred on it, and the window grows with the cell's
    height, because a tall crown is wider than a short one (Popescu and Wynne 2004).

    Attributes:
        min_height: the lowest canopy height that can be a top.
        radius_fn: a callable mapping a cell's height to the half-width of its window, in map units. `None` is their
            rule for conifers, `0.5 + 0.05 * height`.

    Examples:
        - One peak on a small canopy model:
            ```python
            >>> import numpy as np
            >>> canopy = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
            >>> tops = TreeDetector().detect(Surface(canopy, (0.0, 1.0, 0.0, 3.0, 0.0, -1.0), None))
            >>> tops.x.tolist(), tops.y.tolist(), tops.height.tolist()
            ([1.5], [1.5], [10.0])

            ```
    """

    min_height: float = 2.0
    radius_fn: Callable[[float], float] | None = None

    def radius(self, height: float) -> float:
        """Return the half-width of the window around a cell, in map units.

        Args:
            height: the cell's height.

        Returns:
            The half-width.

        Examples:
            - The default rule for a 20 m tree:
                ```python
                >>> TreeDetector().radius(20.0)
                1.5

                ```
        """
        return 0.5 + 0.05 * height if self.radius_fn is None else self.radius_fn(height)

    def detect(self, surface: Surface) -> TreeTops:
        """Find the tops on a canopy height model.

        Args:
            surface: the canopy heights, empty cells `NaN`, as :meth:`~pointclouds.points.PointCloud.to_grid`
                returns them. An empty cell is never a top and never hides one.

        Returns:
            The tops, in row order; none when no cell reaches `min_height`.

        Raises:
            ValueError: when the surface's array is not two-dimensional.
        """
        heights, transform, crs = surface
        heights = np.asarray(heights, dtype=np.float64)
        if heights.ndim != 2:
            raise ValueError(f"chm must be a 2-D (rows, cols) array; got shape {heights.shape}")
        cell_size = abs(float(transform[1]))
        tops = []
        for row, col in np.argwhere(heights >= self.min_height):  # NaN fails the comparison
            height = float(heights[row, col])
            half = max(1, int(self.radius(height) / cell_size)) if cell_size else 1
            window = heights[max(0, row - half) : row + half + 1, max(0, col - half) : col + half + 1]
            if height >= np.nanmax(window):
                tops.append((row, col))
        at = np.array(tops, dtype=np.int64).reshape(-1, 2)
        row, col = at[:, 0], at[:, 1]
        return TreeTops(
            row=row,
            col=col,
            height=heights[row, col],
            x=transform[0] + (col + 0.5) * transform[1],
            y=transform[3] + (row + 0.5) * transform[5],
            crs=as_crs(crs),
        )


def detect_trees(
    chm: np.ndarray | Surface,
    transform: tuple[float, float, float, float, float, float] | None = None,
    *,
    crs: CRS | str | int | None = None,
    min_height: float = 2.0,
    radius_fn: Callable[[float], float] | None = None,
) -> TreeTops:
    """Detect individual tree tops on a canopy height model.

    For every cell whose height is at least `min_height`, a square window is scanned whose half-width is
    `radius_fn(height)` map units (rounded to at least one cell); the cell is reported as a tree top when its
    height is the maximum within that window. Non-finite (`NaN`) cells are never candidates and are skipped when
    taking a window's maximum, so a nodata hole neither seeds a spurious top nor suppresses a real neighbour.

    Args:
        chm: the canopy height model, in height units (e.g. metres), with nodata marked as `NaN`. Either a
            `(rows, cols)` array, or a :class:`~pointclouds.geometry.Surface` - what
            :meth:`~pointclouds.points.PointCloud.to_grid` returns - which brings its own transform and CRS.
        transform: the CHM's GDAL-style affine 6-tuple `(x_origin, pixel_width, 0, y_origin, 0, -pixel_height)`.
            Required when `chm` is an array; taken from the surface when `chm` is a `Surface`. The cell size
            used to convert the window half-width from map units to cells is `abs(pixel_width)`.
        crs: the CRS the CHM (and so the returned `x`/`y`) is in, as anything :class:`pyproj.CRS` accepts, or
            `None`. It is carried onto the result unchanged; it does not affect which cells are tops. When
            `chm` is a `Surface` and this is `None`, the surface's own CRS is used.
        min_height: the minimum canopy height for a cell to be a candidate tree top.
        radius_fn: a callable mapping a cell's height to the window half-width in map units; defaults to
            `0.5 + 0.05 * height` (Popescu & Wynne 2004).

    Returns:
        A :class:`TreeTops` of parallel arrays - row, col, height, x, y - plus the `crs`. Empty (every array of
        length `0`) when no cell clears `min_height` as a window maximum.

    Raises:
        ValueError: when `chm` is not two-dimensional, or is an array and no `transform` is given.

    Examples:
        >>> import numpy as np
        >>> chm = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
        >>> transform = (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)
        >>> tops = detect_trees(chm, transform, min_height=2.0)
        >>> tops.row.tolist(), tops.col.tolist(), tops.height.tolist()
        ([1], [1], [10.0])

        A gridded surface is passed as it is, with no transform to repeat:

        >>> from pointclouds.geometry import Surface
        >>> detect_trees(Surface(chm, transform, None), min_height=2.0).x.tolist()
        [1.5]
    """
    if isinstance(chm, Surface):
        # A Surface is itself a 3-tuple, so it must be taken apart before np.asarray sees it.
        transform = chm.transform if transform is None else transform
        crs = chm.crs if crs is None else crs
        chm = chm.array
    if transform is None:
        raise ValueError("transform is required when chm is an array; pass the CHM's geotransform, or a Surface")
    return TreeDetector(min_height, radius_fn).detect(Surface(chm, transform, as_crs(crs)))
