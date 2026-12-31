"""How points are spread over an octree, so that a part or a coarse view of them can be read alone.

A node covers a cube, and its eight children the eighths of it. Each node holds a thinned share of the points in its
cube, and what it leaves is spread over its children: reading the first few levels gives an even, coarse view, and every
further level halves the spacing. No point is in two nodes.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

__all__ = ["Octree", "OctreeNode"]


@dataclass(frozen=True, eq=False)
class OctreeNode:
    """A node and the points it holds.

    Attributes:
        key: `(level, x, y, z)`: the level, `0` for the root, and the place among the cubes of that level.
        points: the indices of its points, in the order they were given.
    """

    key: tuple[int, int, int, int]
    points: np.ndarray


@dataclass(frozen=True)
class Octree:
    """The cube an octree covers, and the rule that spreads points over its nodes.

    Attributes:
        low: the lowest corner of the cube, `(x, y, z)`.
        side: its side.
        depth: the deepest level there is.

    Examples:
        - 100,000 points on a line: the root keeps an even share, and the rest go down:
            ```python
            >>> import numpy as np
            >>> places = np.column_stack([np.arange(100_000) * 0.01, np.zeros(100_000), np.zeros(100_000)])
            >>> nodes = list(Octree.around(places, step=0.01).nodes(places))
            >>> nodes[0].key, len(nodes[0].points), max(node.key[0] for node in nodes)
            ((0, 0, 0, 0), 98, 9)
            >>> sum(len(node.points) for node in nodes)
            100000

            ```
    """

    #: A node keeps one point for every cell of a grid with this many along each edge.
    CELLS: ClassVar[int] = 128

    #: A child that would get this many points or fewer is not made: its points stay with its parent. A node costs an
    #: entry in the index and a request to a server.
    FEW: ClassVar[int] = 100

    #: The deepest level there can be. Every one doubles the number of cells along an edge.
    _DEEPEST: ClassVar[int] = 20

    #: What the place of a cell is multiplied with to number the cells of a node.
    _PLACE: ClassVar[np.ndarray] = np.array([CELLS**2, CELLS, 1])

    low: tuple[float, float, float]
    side: float
    depth: int

    @classmethod
    def around(cls, places: np.ndarray, step: float) -> Octree:
        """Return the octree for some points.

        The planes between its nodes lie half a step off the grid the x and y of the points are stored on. A point is
        therefore never on one, and a reader that works the planes out in another way still finds every point on the
        side it was put.

        Args:
            places: `(N, 3)` coordinates, as they are stored.
            step: the step of the grid x and y are stored on.

        Returns:
            An octree whose cube holds every point. Its side is a power of two times the step.
        """
        low = places.min(axis=0) if len(places) else np.zeros(3)
        extent = float((places.max(axis=0) - low).max()) if len(places) else 0.0
        cells = cls.CELLS.bit_length() - 1
        doublings = max(math.ceil(math.log2(extent / step + 1)), cells)
        x, y, z = (float(value) - step / 2 for value in low)
        # In the last level a cell of the grid is a single step, so what is left there cannot be told apart by place.
        return cls((x, y, z), step * 2**doublings, min(doublings - cells, cls._DEEPEST))

    @property
    def spacing(self) -> float:
        """About how far apart the points of the root are; every level halves it."""
        return self.side / self.CELLS

    @property
    def halfsize(self) -> float:
        """The distance from the middle of the cube to its sides."""
        return self.side / 2

    @property
    def middle(self) -> tuple[float, float, float]:
        """The middle of the cube."""
        x, y, z = self.low
        return x + self.halfsize, y + self.halfsize, z + self.halfsize

    def nodes(self, places: np.ndarray) -> Iterator[OctreeNode]:
        """Spread points over the nodes.

        Args:
            places: `(N, 3)` coordinates inside the cube.

        Returns:
            An iterator over the nodes that hold points, level by level. Every ancestor of a node comes before it.
        """
        rest = np.arange(len(places))
        # The nodes of a level are numbered: `of` says in which one each point left is, and `cubes` where that one lies.
        of, cubes = np.zeros(len(places), dtype=np.int64), np.zeros((1, 3), dtype=np.int64)
        for level in range(self.depth + 1):
            if not len(rest):
                return
            cell = np.floor((places[rest] - self.low) * ((self.CELLS << level) / self.side)).astype(np.int64)
            inside = cell - cubes[of] * self.CELLS
            in_cell = of * self.CELLS**3 + inside @ self._PLACE
            order = np.argsort(in_cell, kind="stable")
            kept = np.zeros(len(rest), dtype=bool)
            kept[order[np.flatnonzero(np.diff(in_cell[order], prepend=-1))]] = True  # the first point of every cell

            octant = inside // (self.CELLS // 2)
            child = of * 8 + octant @ np.array([1, 2, 4])
            left = np.bincount(child[~kept], minlength=8 * len(cubes))
            kept |= (left[child] <= self.FEW) | (level == self.depth)

            order = order[kept[order]]
            for number, points in enumerate(np.split(order, np.cumsum(np.bincount(of[order]))[:-1])):
                x, y, z = cubes[number].tolist()
                yield OctreeNode((level, x, y, z), np.sort(rest[points]))

            crowded = np.flatnonzero(left > self.FEW)
            numbers = np.zeros(len(left), dtype=np.int64)
            numbers[crowded] = np.arange(len(crowded))
            cubes = cubes[crowded // 8] * 2 + (crowded[:, None] >> np.array([0, 1, 2]) & 1)
            rest, of = rest[~kept], numbers[child[~kept]]
