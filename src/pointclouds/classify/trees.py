"""Individual tree-top detection on a canopy height model. (Phase 4 - migrated from digital-rivers).

Finds the individual tree tops in a canopy height model (CHM, typically a DSM minus a DTM) by Popescu & Wynne's
(2004) variable-window local-maxima search: a cell is a tree top when it is the highest cell in a square window
centred on it, and the window half-width grows with the cell's height, because a tall crown is wider than a short
one and a single fixed window would either split big crowns or merge small ones.

Reshaped from the digital-rivers original, which took a pyramids ``Dataset`` and returned a ``geopandas``
``GeoDataFrame``: this core takes the CHM as a plain ``(rows, cols)`` array plus its affine ``transform`` (and an
optional ``crs`` carried onto the result), and returns plain arrays - :class:`TreeTops`. That keeps it inside the
GDAL-free, geopandas-free core; turning the tops into a pyramids/``GeoDataFrame`` feature set is the separate
``[gis]`` step, alongside :mod:`pointclouds.convert`.

References:
    Popescu, S. C. & Wynne, R. H. (2004). "Seeing the trees in the forest: Using LIDAR and multispectral data
    fusion with local filtering and variable window size for estimating tree height." *Photogrammetric
    Engineering & Remote Sensing* 70(5): 589-604.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from pyproj import CRS

__all__ = ["TreeTops", "detect_trees"]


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


def _default_radius(height: float) -> float:
    """Popescu & Wynne's conifer rule of thumb for the window half-width: ``0.5 + 0.05 * height`` map units.

    About 5% of canopy height plus a small absolute floor, so dense low canopy still gets a usable window.
    """
    return 0.5 + 0.05 * height


def detect_trees(
    chm: np.ndarray,
    transform: tuple[float, float, float, float, float, float],
    *,
    crs: CRS | str | int | None = None,
    min_height: float = 2.0,
    radius_fn: Callable[[float], float] | None = None,
) -> TreeTops:
    """Detect individual tree tops on a canopy height model.

    For every cell whose height is at least ``min_height``, a square window is scanned whose half-width is
    ``radius_fn(height)`` map units (rounded to at least one cell); the cell is reported as a tree top when its
    height is the maximum within that window. Non-finite (``NaN``) cells are never candidates and are skipped when
    taking a window's maximum, so a nodata hole neither seeds a spurious top nor suppresses a real neighbour.

    Args:
        chm: the canopy height model as a ``(rows, cols)`` array, in height units (e.g. metres). Mark nodata as
            ``NaN`` before calling.
        transform: the CHM's GDAL-style affine 6-tuple ``(x_origin, pixel_width, 0, y_origin, 0, -pixel_height)``
            - the same shape :func:`pointclouds.ops.grid.to_grid` returns. The cell size used to convert the
            window half-width from map units to cells is ``abs(pixel_width)``.
        crs: the CRS the CHM (and so the returned ``x``/``y``) is in, as anything :class:`pyproj.CRS` accepts, or
            ``None``. It is carried onto the result unchanged; it does not affect which cells are tops.
        min_height: the minimum canopy height for a cell to be a candidate tree top.
        radius_fn: a callable mapping a cell's height to the window half-width in map units; defaults to
            ``0.5 + 0.05 * height`` (Popescu & Wynne 2004).

    Returns:
        A :class:`TreeTops` of parallel arrays - row, col, height, x, y - plus the ``crs``. Empty (every array of
        length ``0``) when no cell clears ``min_height`` as a window maximum.

    Raises:
        ValueError: when ``chm`` is not two-dimensional.

    Examples:
        >>> import numpy as np
        >>> chm = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
        >>> transform = (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)
        >>> tops = detect_trees(chm, transform, min_height=2.0)
        >>> tops.row.tolist(), tops.col.tolist(), tops.height.tolist()
        ([1], [1], [10.0])
    """
    chm = np.asarray(chm, dtype=np.float64)
    if chm.ndim != 2:
        raise ValueError(f"chm must be a 2-D (rows, cols) array; got shape {chm.shape}")
    radius_fn = _default_radius if radius_fn is None else radius_fn
    resolved_crs = CRS.from_user_input(crs) if crs is not None else None

    rows, cols = chm.shape
    cell_size = abs(float(transform[1]))
    candidates = np.argwhere(chm >= min_height)  # a NaN cell fails the comparison, so it is never a candidate

    top_rows: list[int] = []
    top_cols: list[int] = []
    top_heights: list[float] = []
    for r, c in candidates:
        height = float(chm[r, c])
        half = max(1, int(radius_fn(height) / cell_size)) if cell_size else 1
        window = chm[max(0, r - half) : min(rows, r + half + 1), max(0, c - half) : min(cols, c + half + 1)]
        if not np.isfinite(window).any():  # pragma: no cover - the window always holds the finite candidate cell
            continue
        if height >= float(np.nanmax(window)):
            top_rows.append(int(r))
            top_cols.append(int(c))
            top_heights.append(height)

    row = np.asarray(top_rows, dtype=np.int64)
    col = np.asarray(top_cols, dtype=np.int64)
    heights = np.asarray(top_heights, dtype=np.float64)
    x = transform[0] + (col + 0.5) * transform[1]
    y = transform[3] + (row + 0.5) * transform[5]
    return TreeTops(row=row, col=col, height=heights, x=x, y=y, crs=resolved_crs)
