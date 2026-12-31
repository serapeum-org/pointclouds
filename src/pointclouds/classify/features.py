"""Describe the shape of the surface around each point: which way it faces, and whether it is a line, a plane or a blob.

Both annotators look at the spread of the points around each one: the eigenvectors of its covariance are the directions
of most, middle and least spread, and the eigenvalues how much there is of each.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

import numpy as np

from pointclouds.index import SpatialIndex
from pointclouds.ops.base import Annotator, Scope, require_positive
from pointclouds.records import PointRecords

__all__ = ["EigenFeatures", "Normals"]

#: How many points are worked on at a time, which bounds the memory their neighbours take.
_BATCH = 50_000


@dataclass(frozen=True)
class _LocalShape(Annotator):
    """What the two annotators share: the choice of neighbours, and the spread of the points among them.

    Attributes:
        k: how many neighbours to look at, the point itself not counted; used when `radius` is not given.
        radius: look at every point within this distance instead, in CRS units.
    """

    k: int = 10
    radius: float | None = None

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when `k` is below 2, too few for a plane, or `radius` is not a positive, finite number.
        """
        if self.k < 2:
            raise ValueError(f"k must be at least 2; got {self.k!r}")
        if self.radius is not None:
            object.__setattr__(self, "radius", require_positive("radius", self.radius))

    @property
    def scope(self) -> Scope:
        """`LOCAL` with a radius. The nearest `k` points can be any distance away, which takes the whole cloud."""
        return Scope.GLOBAL if self.radius is None else Scope.LOCAL

    @property
    def halo(self) -> float:
        """The radius, when there is one."""
        return self.radius or 0.0

    def _spread(self, records: PointRecords) -> tuple[np.ndarray, np.ndarray]:
        """Return the eigenvalues and eigenvectors of the points around each one.

        Args:
            records: the points.

        Returns:
            `(N, 3)` eigenvalues, smallest first, and `(N, 3, 3)` eigenvectors in the matching columns. Both are
            `NaN` for a point whose neighbours do not span a plane: fewer than two of them, or all on one line.
        """
        values, vectors = np.full((len(records), 3), np.nan), np.full((len(records), 3, 3), np.nan)
        if len(records) < 3:
            return values, vectors
        index = records.index(3)  # once: asking for it goes through every point to see whether it still holds
        xyz = records.stack()
        # The differences between neighbours decide everything; around zero they keep all their digits.
        xyz -= xyz.mean(axis=0)
        for start in range(0, len(records), _BATCH):
            batch = slice(start, start + _BATCH)
            group, member = self._members(index, np.arange(len(records))[batch])
            size = np.bincount(group)
            points = xyz[member]
            centre = np.column_stack([np.bincount(group, weights=axis) for axis in points.T]) / size[:, None]
            apart = points - centre[group]
            covariance = np.empty((len(size), 3, 3))
            for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
                covariance[:, i, j] = np.bincount(group, weights=apart[:, i] * apart[:, j]) / size
                covariance[:, j, i] = covariance[:, i, j]
            batch_values, batch_vectors = np.linalg.eigh(covariance)
            flat = batch_values[:, 1] > 1e-9 * batch_values[:, 2]
            values[batch] = np.where(flat[:, None], np.maximum(batch_values, 0.0), np.nan)
            vectors[batch] = np.where(flat[:, None, None], batch_vectors, np.nan)
        return values, vectors

    def _members(self, index: SpatialIndex, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return who is in the neighbourhood of each point, the point itself included.

        Args:
            index: the index over the whole table.
            points: `(M,)` indices of the points asked about.

        Returns:
            `(group, member)`: two equally long arrays pairing the position in `points` with the index of a member.
        """
        if self.radius is None:
            _, nearest = index.nearest(index.coordinates[points], k=min(self.k + 1, len(index)))
            return np.repeat(np.arange(len(points)), nearest.shape[1]), nearest.ravel()
        found = index.within(index.coordinates[points], self.radius)
        sizes = np.fromiter((len(members) for members in found), dtype=np.int64, count=len(points))
        member = np.fromiter(chain.from_iterable(found), dtype=np.int64, count=int(sizes.sum()))
        return np.repeat(np.arange(len(points)), sizes), member


@dataclass(frozen=True)
class Normals(_LocalShape, kind="shape.normals"):
    """Adds `normal_x`, `normal_y` and `normal_z`: the direction the surface at each point faces.

    The normal is the direction in which the points around spread least, as a unit vector. A surface has two sides and
    the points do not say which is out, so every normal is turned to point up. It is `NaN` where the neighbours do not
    span a plane.

    Attributes:
        k: how many neighbours to look at; used when `radius` is not given.
        radius: look at every point within this distance instead, in CRS units.

    Examples:
        - Points on a slope of 45 degrees:
            ```python
            >>> import numpy as np
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(5.0), np.arange(5.0)))
            >>> out = Normals(k=8).apply(PointRecords(gx, gy, gx))
            >>> [round(float(out.column(f"normal_{axis}")[12]), 3) for axis in "xyz"]
            [-0.707, 0.0, 0.707]

            ```
    """

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the three components, as `float32`.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        _, vectors = self._spread(records)
        normal = vectors[:, :, 0]
        up = np.where(normal[:, 2] < 0, -normal.T, normal.T) + 0.0  # adding zero turns -0.0 into 0.0
        return {f"normal_{axis}": component.astype(np.float32) for axis, component in zip("xyz", up, strict=True)}


@dataclass(frozen=True)
class EigenFeatures(_LocalShape, kind="shape.features"):
    """Adds `linearity`, `planarity` and `sphericity`: what the points around each one look like.

    With the spread sorted `l1 >= l2 >= l3`, they are `(l1 - l2) / l1`, `(l2 - l3) / l1` and `l3 / l1`. They add up to
    one: a wire is near 1 in the first, a roof in the second, a tree crown is high in the third. All three are `NaN`
    where the neighbours do not span a plane; that includes points in a perfectly straight line.

    Attributes:
        k: how many neighbours to look at; used when `radius` is not given.
        radius: look at every point within this distance instead, in CRS units.

    Examples:
        - Points on a plane:
            ```python
            >>> import numpy as np
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(5.0), np.arange(5.0)))
            >>> out = EigenFeatures(k=8).apply(PointRecords(gx, gy, np.zeros(25)))
            >>> round(float(out.column("planarity")[12]), 3), round(float(out.column("sphericity")[12]), 3)
            (1.0, 0.0)

            ```
    """

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the three features, as `float32`.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        values, _ = self._spread(records)
        least, middle, most = values.T
        features = {
            "linearity": (most - middle) / most,
            "planarity": (middle - least) / most,
            "sphericity": least / most,
        }
        return {name: feature.astype(np.float32) for name, feature in features.items()}
