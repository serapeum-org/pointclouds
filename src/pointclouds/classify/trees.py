"""Find individual trees.

:class:`TreeDetector` finds the tops on a canopy height model, and :func:`detect_trees` is the same as a function.
:class:`TreeSegmenter` goes on from the tops and gives every point of a cloud its tree. The canopy height model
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
from heapq import heapify, heappop, heappush
from typing import NamedTuple

import numpy as np
from pyproj import CRS

from pointclouds._crs import as_crs
from pointclouds.geometry import GridGeometry, Surface
from pointclouds.ops.aggregate import Max
from pointclouds.ops.base import Annotator, require_positive
from pointclouds.ops.grid import Gridder
from pointclouds.records import PointRecords

__all__ = ["TreeDetector", "TreeSegmenter", "TreeTops", "detect_trees"]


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


@dataclass(frozen=True)
class TreeSegmenter(Annotator, kind="segment.trees"):
    """Adds `tree_id`: which tree each point belongs to.

    The heights are gridded to a canopy surface, :class:`TreeDetector` finds the tops on it, and each crown is grown
    down from its top, the highest cells first, until it meets another crown, a gap, or its largest allowed radius. A
    point belongs to the crown it is under. Trees are numbered from 1; `0` is a point in no tree.

    It needs the height of each point above the ground, so apply
    :class:`~pointclouds.classify.height.HeightAboveGround` first.

    Attributes:
        cell_size: the canopy grid's cell size, in CRS units. It should not be smaller than the point spacing, or a
            crown falls apart into gaps.
        min_height: the lowest a point can be and still belong to a tree.
        max_radius: the farthest a crown may reach from its top, in CRS units.
        top_spacing: the half-width of the window a top has to be the highest in, in CRS units. `None` lets it grow
            with the height, as :class:`TreeDetector` does; give a number when one crown is split into several.
        dimension: the column holding the heights.

    Examples:
        - Two trees 10 apart, and the ground between them:
            ```python
            >>> import numpy as np
            >>> x = np.array([0.0, 1.0, 2.0, 5.0, 9.0, 10.0, 11.0])
            >>> above = np.array([5.0, 8.0, 5.0, 0.0, 7.0, 9.0, 7.0])
            >>> records = PointRecords(x, np.zeros(7), above, {"height_above_ground": above})
            >>> TreeSegmenter(cell_size=1.0).apply(records).column("tree_id").tolist()
            [1, 1, 1, 0, 2, 2, 2]

            ```
    """

    cell_size: float = 0.5
    min_height: float = 2.0
    max_radius: float = 10.0
    top_spacing: float | None = None
    dimension: str = "height_above_ground"

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when a length is given and is not a positive, finite number.
        """
        for name in ("cell_size", "min_height", "max_radius", "top_spacing"):
            if name != "top_spacing" or self.top_spacing is not None:
                object.__setattr__(self, name, require_positive(name, getattr(self, name)))

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the tree of each point, as `int32`.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            MissingDimensionError: when `dimension` is a standard dimension the points do not carry.
            UnknownDimensionError: when the points have no such column.
            ValueError: when a point of the canopy has an x or y that is not finite.
        """
        trees = np.zeros(len(records), dtype=np.int32)
        if len(records):
            tall = records.column(self.dimension) >= self.min_height
            if tall.any():
                trees[tall] = self._crowns(records.take(tall))
        return {"tree_id": trees}

    def _crowns(self, canopy: PointRecords) -> np.ndarray:
        """Return the tree of each point of the canopy: the crown its cell is in."""
        canopy.require_finite(("x", "y"))
        grid = GridGeometry.from_extent(canopy.bounds, self.cell_size, allow_degenerate=True)
        surface = Gridder(Max(), dimension=self.dimension).grid(canopy, grid)
        spacing = self.top_spacing
        detector = TreeDetector(self.min_height, None if spacing is None else lambda height: spacing)
        crowns = self._grow(surface.array, detector.detect(surface))
        return crowns[grid.cell_index(canopy.x, canopy.y)]

    def _grow(self, heights: np.ndarray, tops: TreeTops) -> np.ndarray:
        """Grow every crown at once, always from the highest cell reached so far.

        Args:
            heights: the canopy surface, `NaN` where there is none.
            tops: the cells to start from.

        Returns:
            An int array of the surface's shape: the number of the crown each cell is in, or 0.
        """
        from scipy.ndimage import label

        # Neighbouring cells of one height can all be tops; they are one tree.
        is_top = np.zeros(heights.shape, dtype=bool)
        is_top[tops.row, tops.col] = True
        numbered, _ = label(is_top, structure=np.ones((3, 3)))
        crowns = np.zeros(heights.shape, dtype=np.int32)
        reach = (self.max_radius / self.cell_size) ** 2
        waiting = [(-heights[r, c], int(r), int(c), int(r), int(c)) for r, c in np.argwhere(is_top)]
        for _, row, col, _, _ in waiting:
            crowns[row, col] = numbered[row, col]
        heapify(waiting)
        while waiting:
            _, row, col, top_row, top_col = heappop(waiting)
            for r in range(max(0, row - 1), min(heights.shape[0], row + 2)):
                for c in range(max(0, col - 1), min(heights.shape[1], col + 2)):
                    near = (r - top_row) ** 2 + (c - top_col) ** 2 <= reach
                    if near and not crowns[r, c] and not np.isnan(heights[r, c]):
                        crowns[r, c] = crowns[row, col]
                        heappush(waiting, (-heights[r, c], r, c, top_row, top_col))
        return crowns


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
