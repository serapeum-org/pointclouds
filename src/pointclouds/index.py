"""A spatial index over a set of points, for neighbour queries.

Many point-cloud operations ask the same questions of the same points: which point is nearest to here, which
points lie within this distance, who are each point's neighbours. :class:`SpatialIndex` answers them from a
k-d tree built once, so an operation states *what* it needs and several operations on one cloud can share one
tree.

It is a thin wrapper over :class:`scipy.spatial.cKDTree`, which is already a core dependency. The wrapper exists
to give the package one small, named interface - and one place to change the structure behind it.

This module imports only NumPy and SciPy, so every layer of the package may import it.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["SpatialIndex"]


class SpatialIndex:
    """A k-d tree over `(N, d)` coordinates, queried for nearest points and for points within a radius.

    The index is built over whatever columns it is given: `(x, y)` for the 2-D neighbourhoods gridding uses, or
    `(x, y, z)` for true 3-D ones. Queries return **indices into the indexed points**, so the caller looks up
    whatever attribute it needs with them.

    The index does not watch the arrays it was built from. Build a new one after the coordinates change.

    Examples:
        - The point nearest to each target:
            ```python
            >>> import numpy as np
            >>> index = SpatialIndex(np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]))
            >>> distance, nearest = index.nearest(np.array([[1.0, 1.0], [9.0, 0.0]]))
            >>> nearest.tolist()
            [0, 1]
            >>> distance.round(3).tolist()
            [1.414, 1.0]

            ```
        - Every point within a radius of each target:
            ```python
            >>> import numpy as np
            >>> index = SpatialIndex(np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]]))
            >>> [sorted(found) for found in index.within(np.array([[0.5, 0.0]]), radius=1.0)]
            [[0, 1]]

            ```
    """

    def __init__(self, coordinates: np.ndarray) -> None:
        """Build the tree.

        Args:
            coordinates: `(N, d)` array, one row per point and one column per axis. `d` is usually 2 or 3.

        Raises:
            ValueError: when `coordinates` is not a 2-D `(N, d)` array.
        """
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.ndim != 2:
            raise ValueError(f"coordinates must be an (N, d) array; got shape {coordinates.shape}")
        self._tree = cKDTree(coordinates)

    def __len__(self) -> int:
        """How many points are indexed."""
        return int(self._tree.n)

    @property
    def dims(self) -> int:
        """How many axes the index spans: `2` for `(x, y)`, `3` for `(x, y, z)`.

        Examples:
            - A 3-D index:
                ```python
                >>> import numpy as np
                >>> SpatialIndex(np.zeros((4, 3))).dims
                3

                ```
        """
        return int(self._tree.m)

    @property
    def coordinates(self) -> np.ndarray:
        """The `(N, d)` coordinates the index was built from.

        Examples:
            - One row per indexed point:
                ```python
                >>> import numpy as np
                >>> SpatialIndex(np.array([[1.0, 2.0], [3.0, 4.0]])).coordinates.tolist()
                [[1.0, 2.0], [3.0, 4.0]]

                ```
        """
        return np.asarray(self._tree.data)

    def nearest(self, targets: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Find the `k` indexed points closest to each target.

        Args:
            targets: `(M, d)` query coordinates.
            k: how many neighbours to return for each target.

        Returns:
            `(distance, index)`. For `k == 1` each is an `(M,)` array; for larger `k` each is `(M, k)`, nearest
            first. When fewer than `k` points are indexed, the missing entries have an infinite distance and an
            index equal to `len(self)`.

        Examples:
            - The two nearest points to one target:
                ```python
                >>> import numpy as np
                >>> index = SpatialIndex(np.array([[0.0, 0.0], [3.0, 0.0], [1.0, 0.0]]))
                >>> _, found = index.nearest(np.array([[0.0, 0.0]]), k=2)
                >>> found.tolist()
                [[0, 2]]

                ```
        """
        distance, index = self._tree.query(targets, k=k)
        return distance, index

    def within(self, targets: np.ndarray, radius: float) -> np.ndarray:
        """Find every indexed point within `radius` of each target.

        Args:
            targets: `(M, d)` query coordinates.
            radius: the search distance, in the coordinates' own units. A point exactly `radius` away is included.

        Returns:
            An `(M,)` object array; entry `i` is the list of indices of the points within `radius` of target `i`,
            in no particular order. A target with no point in range has an empty list.

        Examples:
            - A target with nothing in range gets an empty list:
                ```python
                >>> import numpy as np
                >>> index = SpatialIndex(np.array([[0.0, 0.0]]))
                >>> index.within(np.array([[9.0, 9.0]]), radius=1.0).tolist()
                [[]]

                ```
        """
        return self._tree.query_ball_point(targets, r=radius)

    def crowding(self, radius: float) -> np.ndarray:
        """Count the other indexed points within `radius` of each indexed point.

        Args:
            radius: the search distance, in the coordinates' own units. A point exactly `radius` away is counted.

        Returns:
            `(N,)` int array. Points at the same place count each other; a point never counts itself.

        Examples:
            - On a line, the middle point has two others within reach:
                ```python
                >>> import numpy as np
                >>> SpatialIndex(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])).crowding(1.0).tolist()
                [1, 2, 1]

                ```
        """
        return self._tree.query_ball_point(self._tree.data, r=radius, return_length=True) - 1

    def pairs(self, radius: float) -> np.ndarray:
        """Find every two indexed points within `radius` of each other.

        Args:
            radius: the search distance, in the coordinates' own units. Points exactly `radius` apart are included.

        Returns:
            `(M, 2)` int array, each pair once, the lower index first. It grows with the number of neighbours per
            point, so keep the radius to a few times the point spacing.

        Examples:
            - On a line, only the first two are close enough:
                ```python
                >>> import numpy as np
                >>> SpatialIndex(np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])).pairs(2.0).tolist()
                [[0, 1]]

                ```
        """
        return self._tree.query_pairs(radius, output_type="ndarray")

    def neighbours(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Find each indexed point's `k` nearest neighbours, not counting the point itself.

        Args:
            k: how many neighbours to return per point.

        Returns:
            `(distance, index)`, each `(N, k)`, nearest first. When fewer than `k` other points exist, the
            missing entries have an infinite distance and an index equal to `len(self)`. Points at the same place
            are each other's neighbours, at distance zero; a point is never its own.

        Examples:
            - On a line, each point's nearest neighbour is the one beside it:
                ```python
                >>> import numpy as np
                >>> index = SpatialIndex(np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]]))
                >>> distance, found = index.neighbours(1)
                >>> found.ravel().tolist(), distance.ravel().tolist()
                ([1, 0, 1], [1.0, 1.0, 2.0])

                ```
        """
        # Each point is among its own nearest at distance zero, so ask for one more and take the point itself out.
        # It is found by its index and not by its place: where points coincide, any of them may be listed first.
        distance, index = self._tree.query(self._tree.data, k=k + 1)
        itself = index == np.arange(len(self))[:, None]
        # With more than k others at the same place the point may not be listed at all; then the last one goes.
        itself[~itself.any(axis=1), -1] = True
        shape = (len(self), k)
        return distance[~itself].reshape(shape), index[~itself].reshape(shape)
