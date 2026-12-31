"""Translate, rotate, scale or shear a cloud with a matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pointclouds.ops.base import Scope, Transform
from pointclouds.records import PointRecords

__all__ = ["AffineTransform"]


@dataclass(frozen=True)
class AffineTransform(Transform, kind="transform.affine", scope=Scope.POINT):
    """Multiplies the points by a 4 by 4 matrix.

    A point `(x, y, z)` becomes the first three entries of `matrix @ (x, y, z, 1)`: the upper left 3 by 3 block
    rotates, scales and shears, the last column translates. The CRS is kept, so a cloud moved by hand into another
    system still has to be told which.

    Attributes:
        matrix: the matrix, as a 4 by 4 array or nested sequence. Its last row must be `(0, 0, 0, 1)`: a perspective
            matrix is not an affine one.

    Examples:
        - Turn a quarter around the z axis, then move 10 along x:
            ```python
            >>> import numpy as np
            >>> turn = AffineTransform([[0, -1, 0, 10], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            >>> turn.apply(PointRecords(np.array([1.0]), np.array([0.0]), np.array([5.0]))).stack().tolist()
            [[10.0, 1.0, 5.0]]

            ```
        - The inverse matrix undoes it:
            ```python
            >>> import numpy as np
            >>> double = np.diag([2.0, 2.0, 2.0, 1.0])
            >>> records = PointRecords(np.array([1.0]), np.array([3.0]), np.array([5.0]))
            >>> there = AffineTransform(double).apply(records)
            >>> AffineTransform(np.linalg.inv(double)).apply(there).stack().tolist()
            [[1.0, 3.0, 5.0]]

            ```
    """

    matrix: Any

    def __post_init__(self) -> None:
        """Hold the matrix as nested tuples.

        Raises:
            ValueError: when it is not a finite 4 by 4 matrix with the last row of an affine one.
        """
        matrix = np.asarray(self.matrix, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"matrix must be 4 by 4 and finite; got {matrix.tolist()}")
        if matrix[3].tolist() != [0.0, 0.0, 0.0, 1.0]:
            raise ValueError(f"the last row of an affine matrix is (0, 0, 0, 1); got {tuple(matrix[3].tolist())}")
        object.__setattr__(self, "matrix", tuple(map(tuple, matrix.tolist())))

    def apply(self, records: PointRecords) -> PointRecords:
        """Return the moved points, attributes and CRS unchanged.

        Args:
            records: the points to work on; never modified.

        Returns:
            The new table.
        """
        matrix = np.asarray(self.matrix)
        moved = records.stack() @ matrix[:3, :3].T + matrix[:3, 3]
        return records.with_coordinates(*moved.T)
