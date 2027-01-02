"""Spatial value objects: the extent of a cloud, a raster grid, and the surface a cloud is gridded to.

These are the small, immutable types the rest of the package passes around instead of loose tuples and runs of
positional arguments. Each one owns its data and the handful of operations that follow from it, so a rule such as
"a bounding box is four numbers with min <= max, none of them `NaN`" or "row 0 is the northernmost" lives in one
place.

- :class:`BBox` - a validated 2-D extent `(xmin, ymin, xmax, ymax)`.
- :class:`GridGeometry` - a north-up raster grid: where it sits, how big its cells are, and how many it has.
- :class:`Surface` - a gridded result: the array, its geotransform and its CRS.
- :class:`Mesh` - a triangulated result: vertices, faces and a CRS.

They are value objects handed across the package and, through :mod:`pointclouds.convert`, to pyramids. They do not
grow raster or vector operations: raster algebra, resampling and writing belong to pyramids' `Dataset`.

Pure NumPy. This module imports nothing from the engine or facade layers, so every one of them may import it.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from pyproj import CRS

__all__ = ["BBox", "GridGeometry", "Mesh", "Surface"]


@dataclass(frozen=True)
class BBox:
    """A validated, axis-aligned 2-D extent in the cloud's CRS.

    The four corners are checked once, on construction, so a `BBox` that exists is always usable: no corner is
    `NaN` and neither axis is inverted. A zero-width or zero-height box is allowed - it is what a point query
    uses - and so is an infinite edge, which leaves that side open.

    It iterates as `(xmin, ymin, xmax, ymax)`, so it unpacks and converts to a tuple like the 4-tuple it replaces.

    Attributes:
        xmin: the western edge.
        ymin: the southern edge.
        xmax: the eastern edge.
        ymax: the northern edge.

    Examples:
        - Build one and read it back as a tuple:
            ```python
            >>> box = BBox(0, 0, 10, 5)
            >>> tuple(box)
            (0.0, 0.0, 10.0, 5.0)
            >>> box.width, box.height
            (10.0, 5.0)

            ```
        - An infinite edge leaves a side open, here everything east of `x = 5`:
            ```python
            >>> import numpy as np
            >>> east = BBox(5, -np.inf, np.inf, np.inf)
            >>> east.contains(np.array([4.0, 5.0, 900.0]), np.array([0.0, -70.0, 3.0])).tolist()
            [False, True, True]

            ```
        - An inverted box is refused when it is built, not when it is first used:
            ```python
            >>> BBox(10, 0, 0, 5)
            Traceback (most recent call last):
                ...
            ValueError: bbox is inverted: (xmin, ymin, xmax, ymax) = (10.0, 0.0, 0.0, 5.0)

            ```
        - So is a `NaN` corner, which would otherwise slip past an inversion test:
            ```python
            >>> BBox(float("nan"), 0, 1, 1)
            Traceback (most recent call last):
                ...
            ValueError: bbox corners must not be NaN; got (xmin, ymin, xmax, ymax) = (nan, 0.0, 1.0, 1.0)

            ```
    """

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self) -> None:
        """Convert the corners to floats and reject a box that is not a number or is inverted.

        Raises:
            ValueError: when a corner is `NaN`, or when `xmin > xmax` or `ymin > ymax`.
        """
        corners = tuple(float(value) for value in (self.xmin, self.ymin, self.xmax, self.ymax))
        # nan slips the inversion test below (nan > nan is False), so it is rejected explicitly first.
        if any(math.isnan(value) for value in corners):
            raise ValueError(f"bbox corners must not be NaN; got (xmin, ymin, xmax, ymax) = {corners!r}")
        xmin, ymin, xmax, ymax = corners
        if xmin > xmax or ymin > ymax:
            raise ValueError(f"bbox is inverted: (xmin, ymin, xmax, ymax) = {corners!r}")
        # The class is frozen, so the normalised floats are stored through object.__setattr__ - once, here.
        for name, value in zip(("xmin", "ymin", "xmax", "ymax"), corners, strict=True):
            object.__setattr__(self, name, value)

    @classmethod
    def of(cls, value: BBox | Sequence[float], *, finite: bool = False) -> BBox:
        """Coerce a box given as a `BBox` or as four numbers.

        This is what a public function calls on its `bbox` argument, so callers may keep passing a tuple.

        Args:
            value: a `BBox`, or a sequence `(xmin, ymin, xmax, ymax)`.
            finite: when `True`, refuse an infinite edge too. A reader asks for this, because it has to turn the
                box into coordinates of the file.

        Returns:
            The `BBox`. One passed in is returned as is.

        Raises:
            ValueError: when `value` does not hold exactly four numbers, holds a `NaN` (or, with `finite`,
                an infinity), or is inverted.

        Examples:
            - A tuple and a `BBox` are both accepted:
                ```python
                >>> BBox.of((0, 0, 2, 1)) == BBox(0, 0, 2, 1)
                True
                >>> box = BBox(0, 0, 2, 1)
                >>> BBox.of(box) is box
                True

                ```
            - The wrong number of values says how many arrived:
                ```python
                >>> BBox.of((0, 0, 1))
                Traceback (most recent call last):
                    ...
                ValueError: bbox must be (xmin, ymin, xmax, ymax); got 3 value(s): (0, 0, 1)

                ```
        """
        if not isinstance(value, BBox) and len(value) != 4:
            raise ValueError(f"bbox must be (xmin, ymin, xmax, ymax); got {len(value)} value(s): {value!r}")
        corners = tuple(float(corner) for corner in value)
        if finite and not all(math.isfinite(corner) for corner in corners):
            raise ValueError(f"bbox corners must be finite; got (xmin, ymin, xmax, ymax) = {corners!r}")
        return value if isinstance(value, BBox) else cls(*corners)

    def __iter__(self) -> Iterator[float]:
        """Iterate over `(xmin, ymin, xmax, ymax)`, so the box unpacks like a 4-tuple."""
        return iter((self.xmin, self.ymin, self.xmax, self.ymax))

    @property
    def width(self) -> float:
        """The extent along x, `xmax - xmin`."""
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        """The extent along y, `ymax - ymin`."""
        return self.ymax - self.ymin

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the mask of points inside the box, edges included.

        **Every edge is inclusive** (`xmin <= x <= xmax`), so a point exactly on a boundary is kept - which is what
        a zero-width point-query box needs. The consequence for tiling: two boxes that share an edge each contain
        the points on it, so a caller stitching adjacent tiles must de-duplicate or make its own boxes half-open.

        Args:
            x: `(N,)` x-coordinates.
            y: `(N,)` y-coordinates.

        Returns:
            `(N,)` boolean mask, `True` where the point falls within the box.

        Examples:
            - A point on an edge counts as inside:
                ```python
                >>> import numpy as np
                >>> box = BBox(4.0, -1.0, 10.0, 1.0)
                >>> box.contains(np.array([0.0, 4.0, 9.0, 11.0]), np.zeros(4)).tolist()
                [False, True, True, False]

                ```
        """
        return (x >= self.xmin) & (x <= self.xmax) & (y >= self.ymin) & (y <= self.ymax)

    def intersects(self, other: BBox | Sequence[float]) -> bool:
        """Whether this box and another share any area, edge or corner.

        Args:
            other: a `BBox`, or `(xmin, ymin, xmax, ymax)`.

        Returns:
            `True` when the two overlap; boxes that only touch along an edge count as overlapping, in keeping
            with :meth:`contains`.

        Examples:
            - Touching edges intersect; a gap does not:
                ```python
                >>> BBox(0, 0, 1, 1).intersects((1, 0, 2, 1))
                True
                >>> BBox(0, 0, 1, 1).intersects((1.5, 0, 2, 1))
                False

                ```
        """
        other = BBox.of(other)
        return not (
            self.xmax < other.xmin or self.xmin > other.xmax or self.ymax < other.ymin or self.ymin > other.ymax
        )


@dataclass(frozen=True)
class GridGeometry:
    """A north-up raster grid of square cells: its origin, its cell size and its shape.

    The grid is anchored at its top-left corner `(xmin, ymax)`. Columns run east and rows run south, so **row 0 is
    the northernmost** and cell `(row, col)` covers `x` in `[xmin + col*cell_size, xmin + (col+1)*cell_size]` and
    `y` in `[ymax - (row+1)*cell_size, ymax - row*cell_size]`. That is the layout a GDAL geotransform with a
    negative y step describes, which is what :attr:`transform` returns.

    Every piece of gridding arithmetic - which cell a point falls in, where a cell's centre is, what the
    geotransform is - is a method here, so a binned grid, an interpolated grid and a classifier's working grid
    over the same extent line up cell for cell.

    Attributes:
        xmin: the x-coordinate of the grid's western edge.
        ymax: the y-coordinate of the grid's northern edge.
        cell_size: the edge length of a cell, in CRS units.
        ncols: the number of columns.
        nrows: the number of rows.

    Examples:
        - A 2 x 1 extent at unit cell size is one row of two cells:
            ```python
            >>> grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)
            >>> grid.shape, grid.ncells
            ((1, 2), 2)
            >>> grid.transform
            (0.0, 1.0, 0.0, 1.0, 0.0, -1.0)

            ```
        - Each point is assigned the cell that covers it:
            ```python
            >>> import numpy as np
            >>> grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)
            >>> row, col = grid.cell_index(np.array([0.5, 1.5]), np.array([0.5, 0.5]))
            >>> row.tolist(), col.tolist()
            ([0, 0], [0, 1])

            ```
    """

    xmin: float
    ymax: float
    cell_size: float
    ncols: int
    nrows: int

    @classmethod
    def from_extent(
        cls,
        extent: BBox | Sequence[float],
        cell_size: float,
        *,
        allow_degenerate: bool = False,
    ) -> GridGeometry:
        """Build the grid that covers an extent at a given cell size.

        The grid is anchored at the extent's top-left corner and spans whole cells. When the extent's width or
        height is not a whole multiple of `cell_size` the count is rounded **up**, so the grid reaches past the
        extent's east and south edges rather than leaving a strip uncovered.

        Args:
            extent: `(xmin, ymin, xmax, ymax)`, as a :class:`BBox` or four numbers.
            cell_size: the cell edge length in CRS units; must be positive.
            allow_degenerate: when `False` (the default) an extent with no area - one whose points share a single
                x or a single y - is refused, because a raster of it has no cells. When `True` such an extent
                gets at least one row and one column, which is what a classifier binning a thin strip of points
                needs.

        Returns:
            The grid covering `extent`.

        Raises:
            ValueError: when `cell_size` is not positive, or the extent has no area and `allow_degenerate` is
                `False`.

        Examples:
            - The count is rounded up to whole cells:
                ```python
                >>> GridGeometry.from_extent((0, 0, 2.5, 1.2), cell_size=1.0).shape
                (2, 3)

                ```
            - An extent with no area is refused unless a degenerate grid is asked for:
                ```python
                >>> GridGeometry.from_extent((0, 0, 0, 5), cell_size=1.0)
                Traceback (most recent call last):
                    ...
                ValueError: a grid needs a positive-area extent; got (0, 0, 0, 5)
                >>> GridGeometry.from_extent((0, 0, 0, 5), cell_size=1.0, allow_degenerate=True).shape
                (5, 1)

                ```
        """
        if cell_size <= 0:
            raise ValueError(f"cell_size must be positive; got {cell_size}")
        xmin, ymin, xmax, ymax = extent
        if not allow_degenerate and (xmax <= xmin or ymax <= ymin):
            raise ValueError(f"a grid needs a positive-area extent; got {(xmin, ymin, xmax, ymax)}")
        ncols = math.ceil((xmax - xmin) / cell_size)
        nrows = math.ceil((ymax - ymin) / cell_size)
        if allow_degenerate:
            ncols, nrows = max(1, ncols), max(1, nrows)
        return cls(xmin=float(xmin), ymax=float(ymax), cell_size=float(cell_size), ncols=ncols, nrows=nrows)

    @classmethod
    def from_transform(cls, transform: Sequence[float], shape: tuple[int, int]) -> GridGeometry:
        """Recover the grid a geotransform and an array shape describe.

        Args:
            transform: a GDAL-style affine 6-tuple `(x_origin, pixel_width, 0, y_origin, 0, -pixel_height)`.
            shape: the array's `(nrows, ncols)`.

        Returns:
            The grid.

        Raises:
            ValueError: when `transform` does not have six terms, is rotated or sheared, or does not describe
                north-up square cells - the only kind of raster this class models.

        Examples:
            - The transform `to_grid` returns turns back into its grid:
                ```python
                >>> GridGeometry.from_transform((0.0, 1.0, 0.0, 1.0, 0.0, -1.0), (1, 2))
                GridGeometry(xmin=0.0, ymax=1.0, cell_size=1.0, ncols=2, nrows=1)

                ```
        """
        if len(transform) != 6:
            raise ValueError(f"a geotransform has 6 terms; got {len(transform)}: {tuple(transform)!r}")
        x_origin, pixel_width, row_rotation, y_origin, column_rotation, pixel_height = transform
        if row_rotation != 0 or column_rotation != 0:
            raise ValueError(f"a rotated or sheared geotransform is not supported; got {tuple(transform)!r}")
        if pixel_width <= 0 or pixel_height != -pixel_width:
            raise ValueError(
                f"a grid has north-up square cells (pixel_height == -pixel_width < 0); got {tuple(transform)!r}"
            )
        nrows, ncols = shape
        return cls(xmin=float(x_origin), ymax=float(y_origin), cell_size=float(pixel_width), ncols=ncols, nrows=nrows)

    @property
    def ncells(self) -> int:
        """The number of cells, `nrows * ncols`."""
        return self.ncols * self.nrows

    @property
    def shape(self) -> tuple[int, int]:
        """The array shape of the grid, `(nrows, ncols)`."""
        return (self.nrows, self.ncols)

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """The GDAL-style affine 6-tuple `(xmin, cell_size, 0, ymax, 0, -cell_size)`."""
        return (float(self.xmin), float(self.cell_size), 0.0, float(self.ymax), 0.0, -float(self.cell_size))

    @property
    def extent(self) -> BBox:
        """The area the grid's cells actually cover, as a :class:`BBox`.

        This reaches `ncols * cell_size` east of `xmin` and `nrows * cell_size` south of `ymax`, so it is at least
        as large as the extent the grid was built from, and larger when that extent was not a whole number of
        cells.

        Examples:
            - The covered area is rounded up to whole cells:
                ```python
                >>> tuple(GridGeometry.from_extent((0, 0, 2.5, 1.5), cell_size=1.0).extent)
                (0.0, -0.5, 3.0, 1.5)

                ```
        """
        return BBox(
            self.xmin,
            self.ymax - self.nrows * self.cell_size,
            self.xmin + self.ncols * self.cell_size,
            self.ymax,
        )

    def cell_index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the `(row, col)` of the cell covering each point.

        The index is clamped into the grid, so a point exactly on the east or south edge - where the plain floor
        would give an index one past the end - folds into the last column or row, the closed-last-edge rule
        `numpy.histogram2d` uses. A point outside :attr:`extent` is therefore clamped to the nearest edge cell;
        callers that must not count such points mask with `extent.contains` first.

        Args:
            x: `(N,)` x-coordinates.
            y: `(N,)` y-coordinates.

        Returns:
            `(row, col)`: two `(N,)` int64 arrays.

        Examples:
            - A point on the east edge belongs to the last column, and one on the south edge to the last row:
                ```python
                >>> import numpy as np
                >>> grid = GridGeometry.from_extent((0, 0, 2, 2), cell_size=1.0)
                >>> row, col = grid.cell_index(np.array([2.0, 0.0]), np.array([2.0, 0.0]))
                >>> row.tolist(), col.tolist()
                ([0, 1], [1, 0])

                ```
        """
        col = np.clip(np.floor((x - self.xmin) / self.cell_size).astype(np.int64), 0, self.ncols - 1)
        row = np.clip(np.floor((self.ymax - y) / self.cell_size).astype(np.int64), 0, self.nrows - 1)
        return row, col

    def cell_centre(self, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the `(x, y)` of the centre of each given cell.

        Args:
            row: row indices.
            col: column indices, the same shape as `row`.

        Returns:
            `(x, y)`: the centre coordinates, the same shape as the inputs.

        Examples:
            - The centre of the top-left cell sits half a cell in from the origin:
                ```python
                >>> import numpy as np
                >>> grid = GridGeometry.from_extent((10, 20, 12, 22), cell_size=1.0)
                >>> x, y = grid.cell_centre(np.array([0, 1]), np.array([0, 1]))
                >>> x.tolist(), y.tolist()
                ([10.5, 11.5], [21.5, 20.5])

                ```
        """
        return self.xmin + (col + 0.5) * self.cell_size, self.ymax - (row + 0.5) * self.cell_size

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the `(x, y)` of every cell centre, in flat row-major order.

        Entry `k = row * ncols + col` is the centre of cell `(row, col)`, so the arrays line up with a grid
        flattened row by row.

        Returns:
            `(x, y)`: two `(ncells,)` arrays.

        Examples:
            - Two cells in one row:
                ```python
                >>> x, y = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0).centres()
                >>> x.tolist(), y.tolist()
                ([0.5, 1.5], [0.5, 0.5])

                ```
        """
        row, col = np.divmod(np.arange(self.ncells), self.ncols)
        return self.cell_centre(row, col)


class Surface(NamedTuple):
    """A cloud gridded to a raster: the array, its geotransform and its CRS.

    This is what :meth:`~pointclouds.points.PointCloud.to_grid` returns. It is a named tuple of exactly the three
    values that function has always returned, so it still unpacks as `array, transform, crs = cloud.to_grid(...)`
    and is still a `tuple`; the names and the two methods are additions.

    It is a hand-off type, not a raster class: it carries a finished grid to pyramids (through
    :mod:`pointclouds.convert`) or back into a point operation (through :meth:`sample`). Raster algebra,
    resampling and writing belong to pyramids' `Dataset`.

    Attributes:
        array: the `(nrows, ncols)` grid, row 0 northernmost.
        transform: the GDAL-style affine 6-tuple `(xmin, cell_size, 0, ymax, 0, -cell_size)`.
        crs: the CRS the grid is in, as a :class:`pyproj.CRS`, or `None`.

    Examples:
        - It unpacks like the tuple it replaces, and names its parts:
            ```python
            >>> import numpy as np
            >>> surface = Surface(np.array([[10.0, 20.0]]), (0.0, 1.0, 0.0, 1.0, 0.0, -1.0), None)
            >>> array, transform, crs = surface
            >>> array.tolist(), surface.transform[1], surface.crs is None
            ([[10.0, 20.0]], 1.0, True)

            ```
        - The value of the surface under a point:
            ```python
            >>> import numpy as np
            >>> surface = Surface(np.array([[10.0, 20.0]]), (0.0, 1.0, 0.0, 1.0, 0.0, -1.0), None)
            >>> surface.sample(np.array([0.2, 1.7]), np.array([0.5, 0.5])).tolist()
            [10.0, 20.0]

            ```
    """

    array: np.ndarray
    transform: tuple[float, float, float, float, float, float]
    crs: CRS | None

    @property
    def geometry(self) -> GridGeometry:
        """The grid the surface is laid out on, derived from its transform and its array's shape.

        Raises:
            ValueError: when the transform is rotated, sheared or does not describe north-up square cells.

        Examples:
            - A 1 x 2 surface at unit cell size:
                ```python
                >>> import numpy as np
                >>> Surface(np.zeros((1, 2)), (0.0, 1.0, 0.0, 1.0, 0.0, -1.0), None).geometry.shape
                (1, 2)

                ```
        """
        nrows, ncols = self.array.shape[-2:]
        return GridGeometry.from_transform(self.transform, (nrows, ncols))

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the value of the cell under each point.

        This is what lets a point operation take a raster as input - the height of a terrain model under each
        point, for instance. It reads the covering cell's value as is; it does not interpolate between cells.

        Args:
            x: `(N,)` x-coordinates, in the surface's CRS.
            y: `(N,)` y-coordinates.

        Returns:
            `(N,)` float64 values. A point outside the area the surface covers gets `NaN`.

        Raises:
            ValueError: when the transform is rotated, sheared or does not describe north-up square cells.

        Examples:
            - A point off the surface has no value:
                ```python
                >>> import numpy as np
                >>> surface = Surface(np.array([[10.0, 20.0]]), (0.0, 1.0, 0.0, 1.0, 0.0, -1.0), None)
                >>> surface.sample(np.array([0.5, 5.0]), np.array([0.5, 0.5])).tolist()
                [10.0, nan]

                ```
        """
        grid = self.geometry
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        inside = grid.extent.contains(x, y)
        row, col = grid.cell_index(x[inside], y[inside])
        values = np.full(x.shape, np.nan, dtype=np.float64)
        values[inside] = self.array[row, col]
        return values


class Mesh(NamedTuple):
    """A triangulated surface: vertex coordinates, the triangles that join them, and a CRS.

    Like :class:`Surface`, this is a hand-off type holding plain arrays. pyramids owns the mesh data model and
    everything that follows from a topology; this package only produces the arrays.

    Attributes:
        vertices: `(V, 3)` float64 `x, y, z` of each vertex.
        faces: `(F, 3)` integer vertex indices, one row per triangle.
        crs: the CRS the vertices are in, as a :class:`pyproj.CRS`, or `None`.

    Examples:
        - One triangle:
            ```python
            >>> import numpy as np
            >>> mesh = Mesh(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [0.0, 1.0, 3.0]]), np.array([[0, 1, 2]]), None)
            >>> mesh.vertices.shape, mesh.faces.tolist()
            ((3, 3), [[0, 1, 2]])

            ```
    """

    vertices: np.ndarray
    faces: np.ndarray
    crs: CRS | None
