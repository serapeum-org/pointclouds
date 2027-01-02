"""Grid a cloud to a raster surface.

:class:`Gridder` puts three choices together: which points count towards a cell (a
:class:`~pointclouds.ops.windows.CellWindow`), how they become one number (an
:class:`~pointclouds.ops.aggregate.Aggregator`), and which column is gridded. Each can be replaced on its own.
:meth:`Gridder.parse` builds one from the keywords :meth:`~pointclouds.points.PointCloud.to_grid` takes.

The default window is the cell itself, where PDAL's is a radius around its centre. A caller who wants a surface model
almost always means "the points that fall in this pixel"; `mode="radius"` gives PDAL's behaviour.

Cost: binning is one vectorised pass over the points. A radius window asks a k-d tree one question per cell, so its
cost grows with the number of cells.

The result is a :class:`~pointclouds.geometry.Surface`: a NumPy array, a GDAL-style affine 6-tuple and a CRS, never a
GDAL or pyramids object. NumPy and SciPy only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from pointclouds.geometry import GridGeometry, Surface
from pointclouds.ops.aggregate import Aggregator, Mean, MergeableReducer
from pointclouds.ops.windows import BinWindow, CellWindow, Contributions
from pointclouds.records import PointRecords

__all__ = ["Gridder"]


@dataclass(frozen=True, eq=False)
class Gridder:
    """Rasterises one column of a point table.

    Attributes:
        aggregator: how each cell's value is formed.
        window: which points count towards each cell. An interpolator, which draws on every point, ignores it.
        nodata: what an empty cell holds. A count is the exception: an empty cell counts zero.
        dimension: the column to grid.

    Examples:
        - The highest point of each cell:
            ```python
            >>> import numpy as np
            >>> from pointclouds.ops.aggregate import Max
            >>> records = PointRecords(np.array([0.5, 0.6, 1.5]), np.full(3, 0.5), np.array([3.0, 8.0, 5.0]))
            >>> grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)
            >>> Gridder(Max()).grid(records, grid).array.tolist()
            [[8.0, 5.0]]

            ```
        - The mean of another column than the height:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.5, 0.6]), np.full(2, 0.5), np.zeros(2), {"intensity": [100, 300]})
            >>> grid = GridGeometry.from_extent((0, 0, 1, 1), cell_size=1.0)
            >>> Gridder(dimension="intensity").grid(records, grid).array.tolist()
            [[200.0]]

            ```
    """

    aggregator: Aggregator = field(default_factory=Mean)
    window: CellWindow = field(default_factory=BinWindow)
    nodata: float = np.nan
    dimension: str = "z"

    def __post_init__(self) -> None:
        """Hold the empty value as a float and the column name in lower case."""
        object.__setattr__(self, "nodata", float(self.nodata))
        object.__setattr__(self, "dimension", self.dimension.lower())

    def _settings(self) -> tuple[Aggregator, CellWindow, float | None, str]:
        """Return the settings in a form that compares: `NaN`, the usual empty value, does not equal itself."""
        return self.aggregator, self.window, None if np.isnan(self.nodata) else self.nodata, self.dimension

    def __eq__(self, other: object) -> bool:
        """Two gridders are equal when their settings are, an empty value of `NaN` included."""
        return self._settings() == other._settings() if isinstance(other, Gridder) else NotImplemented

    def __hash__(self) -> int:
        """Equal gridders have equal hashes."""
        return hash(self._settings())

    @staticmethod
    def parse(
        aggregate: str | Aggregator = "mean",
        *,
        mode: str = "bin",
        radius: float | None = None,
        nodata: float = np.nan,
        dimension: str = "z",
        rbf_kernel: str = "thin_plate_spline",
        rbf_smoothing: float = 0.0,
    ) -> Gridder:
        """Build the gridder a caller described by keyword.

        Args:
            aggregate: the name of an aggregate, or an :class:`~pointclouds.ops.aggregate.Aggregator`.
            mode: `"bin"` or `"radius"`.
            radius: the radius of the window when `mode="radius"`.
            nodata: what an empty cell holds.
            dimension: the column to grid.
            rbf_kernel: the kernel for `aggregate="rbf"`; ignored otherwise.
            rbf_smoothing: the smoothing for `aggregate="rbf"`; ignored otherwise.

        Returns:
            The gridder.

        Raises:
            ValueError: when the aggregate or the mode is not known, or the radius is not positive.

        Examples:
            - The words of `to_grid`, as an object:
                ```python
                >>> Gridder.parse("p95", mode="radius", radius=2, nodata=-9999)
                Gridder(aggregator=Percentile(q=95.0), window=RadiusWindow(radius=2.0), nodata=-9999.0, dimension='z')

                ```
        """
        aggregator = Aggregator.parse(aggregate, kernel=rbf_kernel, smoothing=rbf_smoothing)
        return Gridder(aggregator, CellWindow.parse(mode, radius=radius), nodata, dimension)

    def grid(self, records: PointRecords, geometry: GridGeometry) -> Surface:
        """Rasterise a table of points.

        Args:
            records: the points.
            geometry: the grid to fill.

        Returns:
            The surface: a float64 array of the grid's shape, row 0 northernmost, with the grid's transform and the
            points' CRS.

        Raises:
            MissingDimensionError: when the points do not carry the column.
            UnknownDimensionError: when the column is neither one of the table's nor a standard dimension.
            ValueError: when the column holds several values per point.

        Examples:
            - A cell no point falls in is empty:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.array([0.5]), np.array([0.5]), np.array([4.0]))
                >>> surface = Gridder(nodata=-1).grid(records, GridGeometry.from_extent((0, 0, 2, 1), 1.0))
                >>> surface.array.tolist(), surface.transform
                ([[4.0, -1.0]], (0.0, 1.0, 0.0, 1.0, 0.0, -1.0))

                ```
        """
        flat = self.aggregator.fill(records, self._values(records), geometry, self.window, self.nodata)
        return Surface(flat.reshape(geometry.shape), geometry.transform, records.crs)

    def grid_chunks(self, chunks: Iterable[PointRecords], geometry: GridGeometry) -> Surface:
        """Rasterise a cloud that arrives in parts, so it never has to be in memory at once.

        Args:
            chunks: the points in parts, such as the records of
                :meth:`~pointclouds.points.PointCloud.iter_chunks`. They are taken one at a time.
            geometry: the grid to fill. The extent in a file's header gives it without reading a point.

        Returns:
            The surface :meth:`grid` returns for all the points together. A count, a minimum and a maximum are the
            same to the last bit; a mean is a sum taken in another order, so its last digits can differ.

        Raises:
            ValueError: when the aggregate needs all the values of a cell at once (a percentile, a standard deviation,
                an interpolation), or the chunks are not in one CRS.

        Examples:
            - Three chunks of a line of points:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.aggregate import Count
                >>> records = PointRecords(np.arange(6.0), np.zeros(6), np.zeros(6))
                >>> grid = GridGeometry.from_extent((0, 0, 6, 3), cell_size=3.0)
                >>> Gridder(Count()).grid_chunks(records.chunks(2), grid).array.tolist()
                [[3.0, 3.0]]

                ```
        """
        reducer = self.aggregator
        if not isinstance(reducer, MergeableReducer):
            raise ValueError(f"{reducer!r} needs all the points at once; it cannot be worked out chunk by chunk")
        state = reducer.partial(Contributions(np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)), geometry.ncells)
        crs, started = None, False
        for chunk in chunks:
            if started and chunk.crs != crs:
                raise ValueError(f"the chunks are not in one CRS: {crs} and {chunk.crs}")
            crs, started = chunk.crs, True
            contributions = self.window.contributions(chunk, self._values(chunk), geometry)
            state = reducer.combine(state, reducer.partial(contributions, geometry.ncells))
        return Surface(reducer.finalize(state, self.nodata).reshape(geometry.shape), geometry.transform, crs)

    def _values(self, records: PointRecords) -> np.ndarray:
        """Return the column to grid as floats; a table with no points needs none.

        Args:
            records: the points.

        Returns:
            `(N,)` float64 array.

        Raises:
            ValueError: when the column holds several values per point.
        """
        if not len(records):
            return np.empty(0)
        values = records.column(self.dimension)
        if values.ndim != 1:
            raise ValueError(f"cannot grid {self.dimension!r}: it holds {values.shape[1:]} values per point, not one")
        return values.astype(np.float64, copy=False)
