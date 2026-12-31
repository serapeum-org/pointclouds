"""Grid a cloud to a raster surface (``to_grid``). (Phase 2 - T-11).

NumPy binning plus a k-d tree (:class:`~pointclouds.index.SpatialIndex`) for the radius window, no GDAL. The
aggregation names follow PDAL's ``writers.gdal`` vocabulary - ``min``, ``max``, ``mean``, ``count``, ``stdev``,
``median``, ``idw`` and ``p<n>`` - so a reader arriving from PDAL meets the same words.

Alongside those block/window reductions there are three **spatial interpolators** - ``nn`` (nearest neighbour),
``tin`` (barycentric interpolation on the Delaunay triangulation) and ``rbf`` (radial basis function) - ported
from digital-rivers (issue #25). They are a different shape of operation: instead of reducing the points that
fall in (or near) a cell, they evaluate a surface fitted to *every* point at each cell centre, so they fill cells
no point lands in - ``tin`` within the convex hull, ``nn`` and ``rbf`` everywhere. They draw on all points
regardless of cell membership, so ``mode`` does not apply to them. All three use ``scipy`` alone.

Decision - the default window is ``mode="bin"`` (the §6/§9 open question, settled here).
    PDAL defaults to a radius window with a ``binmode`` opt-in; this package does the opposite, because a DSM/DTM
    caller almost always means "the points that fall in this pixel", and digital-rivers' bare-earth path only
    ever uses bin mode. The choice is made explicit in the signature rather than implied: pass ``mode="radius"``
    for PDAL's behaviour, where every point within ``radius`` of a cell centre contributes.

Cost: bin mode is a single vectorised pass over the points. Radius mode issues one KD-tree ball query per cell,
so its cost grows with the number of cells - prefer bin mode for a large grid unless the radius window is needed.

The result is ``(array, transform, crs)``: a plain NumPy array, a GDAL-style affine 6-tuple
``(x_origin, cell_size, 0, y_origin, 0, -cell_size)``, and the cloud's :class:`pyproj.CRS` (or ``None``) - never a
GDAL object. Turning that into a pyramids ``Dataset`` is the separate ``[gis]`` step in
:mod:`pointclouds.convert` (T-12).
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import numpy as np

from pointclouds.geometry import GridGeometry, Surface
from pointclouds.index import SpatialIndex

if TYPE_CHECKING:
    from pointclouds.points import PointCloud

__all__ = ["to_grid"]

#: Matches a percentile aggregate such as ``p95`` or ``p99.5`` and captures the percentile.
_PERCENTILE = re.compile(r"^p(\d{1,3}(?:\.\d+)?)$")

#: Aggregates that need no per-point distance, so the plain reducers serve them.
_SIMPLE = frozenset({"min", "max", "mean", "count", "stdev"})

#: Spatial interpolators: they fit a surface to every point and evaluate it at each cell centre, so they ignore
#: ``mode`` and take a separate path from the block/window reducers below.
_INTERPOLATION = frozenset({"nn", "tin", "rbf"})

#: Floor on the point-to-centre distance used by ``idw``, so a point sitting on a cell centre does not blow up.
_IDW_EPS = 1e-12


def to_grid(
    cloud: PointCloud,
    *,
    cell_size: float,
    aggregate: str = "mean",
    mode: str = "bin",
    radius: float | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    nodata: float = np.nan,
    rbf_kernel: str = "thin_plate_spline",
    rbf_smoothing: float = 0.0,
) -> Surface:
    """Bin or interpolate the cloud onto a regular grid.

    Args:
        cloud: the cloud to grid; its records are loaded if they are not in memory yet.
        cell_size: the pixel edge length in CRS units; must be positive.
        aggregate: how each cell's value is formed. A **block/window reduction** of the z-values in (or near) a
            cell - one of ``min``, ``max``, ``mean``, ``count``, ``stdev``, ``median``, ``idw``, or a percentile
            ``p<n>`` such as ``p95`` - or a **spatial interpolation** of a surface fitted to every point,
            evaluated at each cell centre: ``nn`` (nearest neighbour), ``tin`` (barycentric interpolation on the
            Delaunay triangulation) or ``rbf`` (radial basis function).
        mode: ``"bin"`` (the default) counts only points inside the pixel; ``"radius"`` counts every point within
            ``radius`` of the pixel centre. Applies to the block/window reductions only; ``nn``/``tin``/``rbf``
            always draw on every point and ignore it.
        radius: the search radius for ``mode="radius"``; defaults to ``cell_size * sqrt(2)`` (PDAL's default)
            when ``None``. Ignored in bin mode and by the interpolators.
        bounds: ``(xmin, ymin, xmax, ymax)`` extent to grid; defaults to the cloud's own bounds. When its width
            or height is not a whole multiple of ``cell_size``, the grid is rounded up to whole cells and so
            extends past ``bounds``; points within that physical extent are kept, not dropped.
        nodata: the value written to empty cells. The default ``NaN`` forces a float grid. ``count`` is the one
            exception - an empty cell counts ``0``, not ``nodata``. For ``tin`` it also fills cells outside the
            convex hull (linear interpolation does not extrapolate). ``nn`` reaches every cell, so it writes
            ``nodata`` only for a point-less cloud; ``rbf`` too, except that a singular system (e.g. coincident
            xy under the default exact smoothing) yields an all-``nodata`` grid, and any one cell the kernel
            evaluates to a non-finite value is likewise written ``nodata``.
        rbf_kernel: the kernel passed to :class:`scipy.interpolate.RBFInterpolator` for ``aggregate="rbf"``.
            Only the shape-parameter-free kernels are available - ``"thin_plate_spline"`` (the default),
            ``"linear"``, ``"cubic"`` and ``"quintic"`` - because no ``epsilon`` is exposed; a kernel that needs
            one (``"gaussian"``, ``"multiquadric"``, ...) raises ``ValueError`` from scipy. Ignored otherwise.
        rbf_smoothing: the smoothing parameter for the rbf kernel; ``0.0`` (the default) interpolates exactly.
            Ignored unless ``aggregate="rbf"``.

    Returns:
        A :class:`~pointclouds.geometry.Surface`, which unpacks as ``(array, transform, crs)``: an
        ``(nrows, ncols)`` float64 array (row 0 is the northernmost), a GDAL-style affine 6-tuple
        ``(xmin, cell_size, 0, ymax, 0, -cell_size)``, and the cloud's CRS.

    Raises:
        ValueError: when ``cell_size`` is not positive; when the extent has a non-positive area - either a
            ``bounds`` with ``xmax <= xmin`` or ``ymax <= ymin``, or the default extent of a flat cloud whose
            points share a single x or a single y; when ``mode`` is neither ``"bin"`` nor ``"radius"``; or when
            ``aggregate`` is not a recognised name.

    Examples:
        >>> import numpy as np
        >>> from pointclouds import PointCloud
        >>> cloud = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))
        >>> array, transform, _ = cloud.to_grid(cell_size=1.0, aggregate="min", bounds=(0, 0, 2, 1))
        >>> array.tolist()
        [[10.0, 20.0]]
        >>> transform
        (0.0, 1.0, 0.0, 1.0, 0.0, -1.0)
    """
    if cell_size <= 0:
        raise ValueError(f"cell_size must be positive; got {cell_size}")
    if mode not in ("bin", "radius"):
        raise ValueError(f"unknown mode {mode!r}; expected 'bin' or 'radius'")
    # Validate the aggregate before any heavy work. The interpolators are validated by membership here; the
    # reducers by building their reducer (which also range-checks a percentile).
    reducer = None if aggregate in _INTERPOLATION else _reducer(aggregate)

    xmin, ymin, xmax, ymax = cloud.bounds if bounds is None else bounds
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"to_grid needs a positive-area bounds; got {(xmin, ymin, xmax, ymax)}")
    grid = GridGeometry.from_extent((xmin, ymin, xmax, ymax), cell_size)

    x, y, z = cloud.x, cloud.y, cloud.z
    if reducer is None:  # an interpolator (nn/tin/rbf): a surface sampled at cell centres, not a cell reduction
        flat = _interpolate(aggregate, x, y, z, grid, nodata, rbf_kernel, rbf_smoothing)
    else:
        if mode == "bin":
            cell, values, distance = _bin_contributions(x, y, z, grid)
        else:
            default_radius = cell_size * math.sqrt(2)
            cell, values, distance = _radius_contributions(
                x, y, z, grid, radius if radius is not None else default_radius
            )
        flat = reducer(cell, values, distance, grid.ncells, nodata)

    return Surface(flat.reshape(grid.shape), grid.transform, cloud.crs)


def _bin_contributions(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, grid: GridGeometry
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each point to the one cell it falls in, dropping points outside the grid.

    The grid spans whole cells, so the area it covers (:attr:`GridGeometry.extent`) reaches past a ``bounds`` that
    is not a whole multiple of the cell size. Membership is that covered area, and the cell index is then clamped
    into the grid, so a point on any edge - the ceil-rounded overhang as well as the max-x / min-y edge of the
    default extent (where ``bounds`` is the data's own min/max) - folds into the cell that visually covers it
    (the closed-last-edge rule ``np.histogram2d`` uses) instead of being discarded.

    Args:
        x: ``(N,)`` x-coordinates.
        y: ``(N,)`` y-coordinates.
        z: ``(N,)`` values to grid.
        grid: the grid to bin into.

    Returns:
        ``(cell, values, distance)``: the flat cell index, the z-value and the distance to that cell's centre,
        one entry per kept point.
    """
    inside = grid.extent.contains(x, y)
    xi, yi, zi = x[inside], y[inside], z[inside]
    row, col = grid.cell_index(xi, yi)
    centre_x, centre_y = grid.cell_centre(row, col)
    distance = np.hypot(xi - centre_x, yi - centre_y)
    return row * grid.ncols + col, zi, distance


def _radius_contributions(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, grid: GridGeometry, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Let every point within ``radius`` of a cell centre contribute to that cell.

    A point can land in several cells.

    Args:
        x: ``(N,)`` x-coordinates.
        y: ``(N,)`` y-coordinates.
        z: ``(N,)`` values to grid.
        grid: the grid whose cell centres are searched around.
        radius: the search radius, in CRS units.

    Returns:
        ``(cell, values, distance)``: the flat cell index, the z-value and the point-to-centre distance, one
        entry per (cell, point) pair.
    """
    ncells = grid.ncells
    centre_x, centre_y = grid.centres()

    index = SpatialIndex(np.column_stack([x, y]))
    neighbours = index.within(np.column_stack([centre_x, centre_y]), radius)

    counts = np.fromiter((len(n) for n in neighbours), dtype=np.int64, count=ncells)
    cell = np.repeat(np.arange(ncells), counts)
    points = np.fromiter((p for n in neighbours for p in n), dtype=np.int64, count=int(counts.sum()))
    distance = np.hypot(x[points] - centre_x[cell], y[points] - centre_y[cell])
    return cell, z[points], distance


def _reducer(aggregate: str):
    """Return the reducer for an aggregate name, or raise when the name is not recognised."""
    if aggregate in _SIMPLE:
        return lambda cell, values, distance, ncells, nodata: _reduce_simple(aggregate, cell, values, ncells, nodata)
    if aggregate == "median":
        # The median is the 50th percentile; reuse the percentile reducer rather than a second bucketing path.
        return lambda cell, values, distance, ncells, nodata: _reduce_percentile(50.0, cell, values, ncells, nodata)
    if aggregate == "idw":
        return _reduce_idw
    match = _PERCENTILE.match(aggregate)
    if match:
        percentile = float(match.group(1))
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile out of range in {aggregate!r}; expected p0..p100")
        return lambda cell, values, distance, ncells, nodata: _reduce_percentile(
            percentile, cell, values, ncells, nodata
        )
    raise ValueError(
        f"unknown aggregate {aggregate!r}; expected one of min, max, mean, count, stdev, median, idw, nn, tin, "
        "rbf, or a percentile like p95"
    )


def _reduce_simple(aggregate: str, cell: np.ndarray, values: np.ndarray, ncells: int, nodata: float) -> np.ndarray:
    """Reduce with one of the count-based aggregates (``count``/``mean``/``min``/``max``/``stdev``)."""
    count = np.bincount(cell, minlength=ncells)
    if aggregate == "count":
        return count.astype(np.float64)  # an empty cell honestly holds zero points, not nodata

    grid = np.full(ncells, float(nodata), dtype=np.float64)
    occupied = count > 0
    if aggregate in ("mean", "stdev"):
        total = np.bincount(cell, weights=values, minlength=ncells)
        mean = np.zeros(ncells)
        mean[occupied] = total[occupied] / count[occupied]
        if aggregate == "mean":
            grid[occupied] = mean[occupied]
        else:
            # Two-pass variance about the per-cell mean. Stable where the one-pass sum-of-squares minus
            # mean-squared catastrophically cancels for large-magnitude z (e.g. projected elevations near 1e9),
            # and non-negative by construction, so no clip-to-zero is needed.
            deviation = values - mean[cell]
            sum_sq = np.bincount(cell, weights=deviation * deviation, minlength=ncells)
            grid[occupied] = np.sqrt(sum_sq[occupied] / count[occupied])
    elif aggregate == "min":
        reduced = np.full(ncells, np.inf)
        np.minimum.at(reduced, cell, values)
        grid[occupied] = reduced[occupied]
    else:  # max
        reduced = np.full(ncells, -np.inf)
        np.maximum.at(reduced, cell, values)
        grid[occupied] = reduced[occupied]
    return grid


def _reduce_idw(cell: np.ndarray, values: np.ndarray, distance: np.ndarray, ncells: int, nodata: float) -> np.ndarray:
    """Reduce by inverse-distance weighting, each contribution weighted by ``1 / distance`` to the cell centre."""
    grid = np.full(ncells, float(nodata), dtype=np.float64)
    weight = 1.0 / np.maximum(distance, _IDW_EPS)
    weight_sum = np.bincount(cell, weights=weight, minlength=ncells)
    weighted = np.bincount(cell, weights=weight * values, minlength=ncells)
    occupied = weight_sum > 0
    grid[occupied] = weighted[occupied] / weight_sum[occupied]
    return grid


def _reduce_percentile(
    percentile: float, cell: np.ndarray, values: np.ndarray, ncells: int, nodata: float
) -> np.ndarray:
    """Reduce to a per-cell percentile, looping over occupied cells only."""
    grid = np.full(ncells, float(nodata), dtype=np.float64)
    if cell.size == 0:
        return grid
    order = np.argsort(cell, kind="stable")
    sorted_cells, sorted_values = cell[order], values[order]
    occupied, starts = np.unique(sorted_cells, return_index=True)
    bounds = np.append(starts, sorted_cells.size)
    for k, index in enumerate(occupied):
        grid[index] = np.percentile(sorted_values[bounds[k] : bounds[k + 1]], percentile)
    return grid


def _interpolate(
    aggregate: str,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    grid: GridGeometry,
    nodata: float,
    rbf_kernel: str,
    rbf_smoothing: float,
) -> np.ndarray:
    """Fit a surface to every point and sample it at each cell centre (``nn`` / ``tin`` / ``rbf``).

    These do not bin: each cell centre is evaluated against a surface built from all points, so they fill cells
    that hold no point. ``nn`` takes the nearest point's z everywhere; ``tin`` interpolates linearly within the
    Delaunay hull and leaves ``nodata`` outside it; ``rbf`` fits a radial-basis surface over the whole plane.

    An empty cloud has no surface to sample, so every cell is ``nodata``. A ``tin`` whose points cannot be
    triangulated (fewer than three, or all collinear) is likewise all ``nodata`` rather than a Qhull error.

    The cell centres come from :meth:`GridGeometry.centres`, the same anchoring the binning path uses, so an
    interpolated grid lines up with a binned one over the same bounds.

    Args:
        aggregate: ``"nn"``, ``"tin"`` or ``"rbf"``.
        x: ``(N,)`` x-coordinates.
        y: ``(N,)`` y-coordinates.
        z: ``(N,)`` values to interpolate.
        grid: the grid whose cell centres are sampled.
        nodata: the value for cells the surface does not reach.
        rbf_kernel: the kernel for ``rbf``.
        rbf_smoothing: the smoothing parameter for ``rbf``.

    Returns:
        The flat ``(ncells,)`` float64 grid, ready to reshape.
    """
    surface = np.full(grid.ncells, float(nodata), dtype=np.float64)
    if x.size == 0:
        return surface

    points = np.column_stack([x, y])
    target = np.column_stack(grid.centres())

    if aggregate == "nn":
        _, nearest = SpatialIndex(points).nearest(target)
        return z[nearest].astype(np.float64, copy=False)

    if aggregate == "tin":
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import QhullError

        try:
            interpolator = LinearNDInterpolator(points, z, fill_value=float(nodata))
        except QhullError:
            return surface  # fewer than three non-collinear points - no triangulation to interpolate on
        return interpolator(target)

    # rbf
    from numpy.linalg import LinAlgError
    from scipy.interpolate import RBFInterpolator

    try:
        interpolator = RBFInterpolator(points, z, kernel=rbf_kernel, smoothing=rbf_smoothing)
    except LinAlgError:
        # Exact rbf (smoothing 0) over coincident xy - routine in real LAS/LAZ - gives a singular system that
        # scipy refuses to solve. Fall back to nodata, as tin does on an un-triangulable set, rather than crash.
        return surface
    sampled = interpolator(target)
    # A solved kernel can still evaluate to a non-finite value; fold those back to nodata.
    return np.where(np.isfinite(sampled), sampled, float(nodata))
