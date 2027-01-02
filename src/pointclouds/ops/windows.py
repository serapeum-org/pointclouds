"""Which points count towards which cell of a grid.

A :class:`CellWindow` assigns points to cells; an :class:`~pointclouds.ops.aggregate.Reducer` then turns the points of
each cell into one number. The two are chosen separately: any reducer works with any window.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from pointclouds.geometry import GridGeometry
from pointclouds.ops.base import require_positive
from pointclouds.records import PointRecords

__all__ = ["BinWindow", "CellWindow", "Contributions", "RadiusWindow"]


class Contributions(NamedTuple):
    """Values sorted into groups, ready to be reduced to one number per group.

    A group is a cell when gridding. It can be anything a point belongs to: a voxel, a tree, or the whole cloud.

    Attributes:
        group: `(M,)` int array; the group each value counts towards.
        values: `(M,)` float64 array of the values.
        distance: `(M,)` float64 array of how far each point is from the centre of its group, or `None` when the
            groups have no centre. Only a distance-weighted reducer needs it.
    """

    group: np.ndarray
    values: np.ndarray
    distance: np.ndarray | None = None


class CellWindow(ABC):
    """Decides which points count towards each cell."""

    @staticmethod
    def parse(mode: str, *, radius: float | None = None) -> CellWindow:
        """Build the window a caller described by name.

        Args:
            mode: `"bin"` for :class:`BinWindow` or `"radius"` for :class:`RadiusWindow`.
            radius: the search radius of a radius window; ignored by the other.

        Returns:
            The window.

        Raises:
            ValueError: when the mode is not known, or the radius is not positive.

        Examples:
            - The mode decides the class:
                ```python
                >>> CellWindow.parse("radius", radius=2)
                RadiusWindow(radius=2.0)

                ```
        """
        if mode == "bin":
            return BinWindow()
        if mode == "radius":
            return RadiusWindow(radius)
        raise ValueError(f"unknown mode {mode!r}; expected 'bin' or 'radius'")

    @abstractmethod
    def contributions(self, records: PointRecords, values: np.ndarray, grid: GridGeometry) -> Contributions:
        """Sort the points into the cells of a grid.

        Args:
            records: the points.
            values: `(N,)` array of what to grid, one value per point.
            grid: the grid.

        Returns:
            The values by flat (row-major) cell index, each with its distance to the cell centre.

        Examples:
            - One point in the second of two cells, half a unit below its centre:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.array([1.5]), np.array([0.0]), np.array([7.0]))
                >>> grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)
                >>> group, values, distance = BinWindow().contributions(records, records.z, grid)
                >>> group.tolist(), values.tolist(), distance.tolist()
                ([1], [7.0], [0.5])

                ```
        """


@dataclass(frozen=True)
class BinWindow(CellWindow):
    """Counts a point towards the one cell it falls in, and no other.

    The grid spans whole cells, so the area it covers (:attr:`GridGeometry.extent`) can reach past the bounds it was
    asked for; a point in that overhang belongs to the cell that covers it. A point on the outer edge of the grid
    belongs to the last cell, the closed-last-edge rule `np.histogram2d` uses. Points outside the grid are dropped.

    Examples:
        - Three points over two cells; the last one is outside the grid:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.5, 1.5, 9.0]), np.full(3, 0.5), np.array([1.0, 2.0, 3.0]))
            >>> found = BinWindow().contributions(records, records.z, GridGeometry.from_extent((0, 0, 2, 1), 1.0))
            >>> found.group.tolist(), found.values.tolist()
            ([0, 1], [1.0, 2.0])

            ```
    """

    def contributions(self, records: PointRecords, values: np.ndarray, grid: GridGeometry) -> Contributions:
        """Sort the points inside the grid into the cell each falls in.

        Args:
            records: the points.
            values: `(N,)` array of what to grid.
            grid: the grid.

        Returns:
            The values by flat cell index, each with its distance to the cell centre.
        """
        inside = grid.extent.contains(records.x, records.y)
        x, y = records.x[inside], records.y[inside]
        row, col = grid.cell_index(x, y)
        centre_x, centre_y = grid.cell_centre(row, col)
        return Contributions(row * grid.ncols + col, values[inside], np.hypot(x - centre_x, y - centre_y))


@dataclass(frozen=True)
class RadiusWindow(CellWindow):
    """Counts a point towards every cell whose centre is within a radius of it.

    Attributes:
        radius: the search radius, in CRS units. `None` means the cell size times the square root of two, PDAL's
            default, which reaches every corner of the cell.

    Examples:
        - A point half way between two cell centres counts towards both:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([1.0]), np.array([0.5]), np.array([7.0]))
            >>> grid = GridGeometry.from_extent((0, 0, 2, 1), 1.0)
            >>> RadiusWindow(0.5).contributions(records, records.z, grid).group.tolist()
            [0, 1]

            ```
    """

    radius: float | None = None

    def __post_init__(self) -> None:
        """Check the radius.

        Raises:
            ValueError: when it is given and is not a positive, finite number.
        """
        if self.radius is not None:
            object.__setattr__(self, "radius", require_positive("radius", self.radius))

    def contributions(self, records: PointRecords, values: np.ndarray, grid: GridGeometry) -> Contributions:
        """Give each cell every point within the radius of its centre.

        Args:
            records: the points.
            values: `(N,)` array of what to grid.
            grid: the grid.

        Returns:
            The values by flat cell index, each with its distance to the cell centre.
        """
        radius = grid.cell_size * math.sqrt(2) if self.radius is None else self.radius
        centre_x, centre_y = grid.centres()
        neighbours = records.index(2).within(np.column_stack([centre_x, centre_y]), radius)
        counts = np.fromiter((len(found) for found in neighbours), dtype=np.int64, count=grid.ncells)
        cell = np.repeat(np.arange(grid.ncells), counts)
        points = np.fromiter((p for found in neighbours for p in found), dtype=np.int64, count=int(counts.sum()))
        distance = np.hypot(records.x[points] - centre_x[cell], records.y[points] - centre_y[cell])
        return Contributions(cell, values[points], distance)
