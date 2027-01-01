"""Thin a cloud.

- :class:`RandomSample` keeps a random share: fast, and dense areas stay dense.
- :class:`VoxelSample` keeps the first point in each cube of space: fast, and evens the density out.
- :class:`VoxelCentroid` puts one new point at the centre of the points in each cube.
- :class:`PoissonSample` keeps points no closer to each other than a distance: the most even, and slower.
- :class:`FarthestPointSample` keeps a number of points spread as widely as possible: for small numbers.

All but :class:`VoxelCentroid` are a :class:`Sampler`, a selector that answers with indices in point order, so the
thinned cloud keeps the order of the original. :meth:`Sampler.parse` picks the class for the keywords
:meth:`~pointclouds.points.PointCloud.decimate` takes. What is kept depends on the whole cloud, so none of them runs
chunk by chunk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.ops.aggregate import Count, Mean
from pointclouds.ops.base import Resampler, Selector, require_positive
from pointclouds.ops.windows import Contributions
from pointclouds.records import PointRecords
from pointclouds.schema import SPLAT, STANDARD

__all__ = ["FarthestPointSample", "PoissonSample", "RandomSample", "Sampler", "VoxelCentroid", "VoxelSample"]


class Sampler(Selector):
    """A selector that thins a cloud."""

    @staticmethod
    def parse(
        method: str = "random",
        *,
        target: int | None = None,
        fraction: float | None = None,
        voxel_size: float | None = None,
        radius: float | None = None,
        seed: int | None = None,
    ) -> Sampler | VoxelCentroid:
        """Build the operation a caller described by keyword.

        Args:
            method: `"random"`, `"voxel"`, `"voxel_centroid"`, `"poisson"` or `"farthest"`.
            target: how many points to keep; for `"random"` and `"farthest"`.
            fraction: the share of points to keep; for `"random"`.
            voxel_size: the cube's edge length; for `"voxel"` and `"voxel_centroid"`.
            radius: the least distance between two kept points; for `"poisson"`.
            seed: makes a random choice reproducible; for `"random"` and `"poisson"`.

        Returns:
            The operation.

        Raises:
            ValueError: when the method is not known, or its own arguments are missing, ambiguous or out of range.

        Examples:
            - The method decides the class:
                ```python
                >>> Sampler.parse("voxel", voxel_size=0.5)
                VoxelSample(size=0.5)

                ```
        """
        if method == "random":
            return RandomSample(target=target, fraction=fraction, seed=seed)
        if method == "voxel":
            return VoxelSample(_voxel_size(voxel_size))
        if method == "voxel_centroid":
            return VoxelCentroid(_voxel_size(voxel_size))
        if method == "poisson":
            return PoissonSample(require_positive("radius", radius), seed)
        if method == "farthest":
            if target is None:
                raise ValueError("farthest-point decimation needs a target")
            return FarthestPointSample(target)
        raise ValueError(
            f"unknown decimation method {method!r}; expected 'random', 'voxel', 'voxel_centroid', 'poisson' or "
            "'farthest'"
        )


@dataclass(frozen=True)
class RandomSample(Sampler, kind="sample.random"):
    """Keeps a uniform random sample, drawn without replacement.

    Give exactly one of `target` and `fraction`.

    Attributes:
        target: how many points to keep; a cloud with fewer keeps all it has.
        fraction: the share of points to keep, in `(0, 1]`. A cloud with any points keeps at least one.
        seed: makes the sample reproducible. `None` draws a different one every time.

    Examples:
        - The same seed gives the same points, in their original order:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.arange(100.0), np.zeros(100), np.zeros(100))
            >>> kept = RandomSample(target=5, seed=1).select(records)
            >>> len(kept), kept.tolist() == sorted(kept.tolist())
            (5, True)
            >>> (kept == RandomSample(target=5, seed=1).select(records)).all()
            np.True_

            ```
    """

    target: int | None = None
    fraction: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check the size asked for.

        Raises:
            ValueError: when neither or both of `target` and `fraction` are given, or the one given is out of range.
        """
        if (self.target is None) == (self.fraction is None):
            raise ValueError("random decimation needs exactly one of target or fraction")
        if self.target is not None and self.target < 0:
            raise ValueError(f"target must be non-negative; got {self.target}")
        if self.fraction is not None and not 0.0 < self.fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1]; got {self.fraction}")

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the sorted indices of the sample.

        Args:
            records: the points to choose from.

        Returns:
            The sorted indices of the points to keep.
        """
        n = len(records)
        if self.fraction is None:
            keep = min(int(self.target or 0), n)
        else:
            # Rounding a small share down to nothing would turn "keep some" into "keep none".
            keep = min(n, max(1, int(round(self.fraction * n))))
        chosen = np.random.default_rng(self.seed).choice(n, size=keep, replace=False)
        chosen.sort()
        return chosen


def _voxel_size(size: float | None) -> float:
    """Return a cube size as a float.

    Args:
        size: the edge length given, or `None` when it was left out.

    Returns:
        The edge length.

    Raises:
        ValueError: when it is missing or is not a positive, finite number.
    """
    if size is None or not (np.isfinite(size) and size > 0):
        raise ValueError(f"voxel decimation needs a positive voxel_size; got {size}")
    return float(size)


def _voxels(records: PointRecords, size: float) -> np.ndarray:
    """Return the cube each point is in, as `(N, 3)` whole numbers counted from the cloud's lowest corner.

    Args:
        records: the points; at least one.
        size: the cube's edge length.

    Returns:
        The cubes.

    Raises:
        ValueError: when a point has a coordinate that is not finite.
    """
    records.require_finite()
    xyz = records.stack()
    return np.floor((xyz - xyz.min(axis=0)) / size).astype(np.int64)


@dataclass(frozen=True)
class VoxelSample(Sampler, kind="sample.voxel"):
    """Keeps the first point in each occupied cube of a regular 3-D grid.

    The grid starts at the cloud's own lowest corner.

    Attributes:
        size: the cube's edge length, in CRS units.

    Examples:
        - Points half a unit apart, thinned to one per unit:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.0, 0.5, 1.0, 1.5]), np.zeros(4), np.zeros(4))
            >>> VoxelSample(1.0).select(records).tolist()
            [0, 2]

            ```
    """

    size: float

    def __post_init__(self) -> None:
        """Check the cube size.

        Raises:
            ValueError: when it is not a positive, finite number.
        """
        object.__setattr__(self, "size", _voxel_size(self.size))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the sorted indices of the first point in each occupied cube.

        Args:
            records: the points to choose from.

        Returns:
            The sorted indices of the points to keep.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        if not len(records):
            return np.empty(0, dtype=np.intp)
        _, first = np.unique(_voxels(records, self.size), axis=0, return_index=True)
        return np.sort(first)


@dataclass(frozen=True)
class VoxelCentroid(Resampler, kind="sample.voxel_centroid"):
    """Replaces the points in each occupied cube by one at their mean position.

    An attribute stored as fractions is averaged too. Not every mean makes sense: that of whole numbers would be a class
    or a return number no point has, that of the `rotation` of a splat is no rotation, and that of a vector this package
    does not know may be anything. Those are taken from the member nearest the centre. A standard dimension that is
    whole by nature counts as whole numbers when a file stored it as fractions, unless it holds some: an intensity
    between 0 and 1 is averaged. The grid is that of :class:`VoxelSample`, and the new points are listed in the order of
    the first member of each cube.

    Attributes:
        size: the cube's edge length, in CRS units.

    Examples:
        - Two points of one cube become one between them; the class is one of theirs:
            ```python
            >>> import numpy as np
            >>> x = np.array([0.0, 0.5, 3.0])
            >>> records = PointRecords(x, np.zeros(3), np.zeros(3), {"classification": [2, 2, 6]})
            >>> thinned = VoxelCentroid(1.0).apply(records)
            >>> thinned.x.tolist(), thinned.column("classification").tolist()
            ([0.25, 3.0], [2, 6])

            ```
    """

    size: float

    def __post_init__(self) -> None:
        """Check the cube size.

        Raises:
            ValueError: when it is not a positive, finite number.
        """
        object.__setattr__(self, "size", _voxel_size(self.size))

    def apply(self, records: PointRecords) -> PointRecords:
        """Return one point per occupied cube.

        Args:
            records: the points to work on; never modified.

        Returns:
            The new table.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        if not len(records):
            return records.copy()
        cubes = _voxels(records, self.size)
        _, first, member_of = np.unique(cubes, axis=0, return_index=True, return_inverse=True)
        # Number the cubes by their first point, not by their position, so the order of the cloud is kept.
        rank = np.empty(len(first), dtype=np.int64)
        rank[np.argsort(first)] = np.arange(len(first))
        cube = rank[member_of.reshape(-1)]

        def mean(values: np.ndarray) -> np.ndarray:
            return Mean().reduce(Contributions(cube, values.astype(np.float64)), len(first))

        centre = np.column_stack([mean(axis) for axis in (records.x, records.y, records.z)])
        distance = np.linalg.norm(records.stack() - centre[cube], axis=1)
        ordered = np.lexsort((distance, cube))
        sizes = Count().reduce(Contributions(cube, distance), len(first)).astype(np.int64)
        nearest = records.take(ordered[np.cumsum(sizes) - sizes])

        averaged = {}
        for name, values in records.attributes.items():
            if self._averages(name, values):
                flat = values.reshape(len(values), -1)
                means = np.column_stack([mean(component) for component in flat.T])
                averaged[name] = means.reshape(len(first), *values.shape[1:]).astype(values.dtype)
        return nearest.with_results(averaged).with_coordinates(*centre.T)

    @staticmethod
    def _averages(name: str, values: np.ndarray) -> bool:
        """Whether the mean of a column makes sense."""
        if values.dtype.kind != "f":
            return False
        if name in SPLAT:
            return SPLAT[name].averages
        if name in STANDARD and STANDARD[name].dtype.kind != "f":
            # Whole by nature. In this type they are too large for their own, or not whole: a share, such as 0.18.
            return not np.array_equal(values, np.trunc(values))
        return values.ndim == 1


@dataclass(frozen=True)
class PoissonSample(Sampler, kind="sample.poisson"):
    """Keeps points so that no two are closer than a distance, and no more could be added.

    The points are gone through in a random order, and each is kept unless one already kept is within the radius
    ("dart throwing"). The result is evenly spread without the grid pattern a voxel thinning leaves.

    Attributes:
        radius: the least distance between two kept points, measured in 3-D in CRS units.
        seed: makes the choice reproducible. `None` makes a different one every time.

    Examples:
        - Points 1 apart, thinned to at least 2.5 apart:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.arange(12.0), np.zeros(12), np.zeros(12))
            >>> kept = PoissonSample(2.5, seed=0).apply(records)
            >>> bool(np.diff(kept.x).min() >= 2.5)
            True

            ```
    """

    radius: float
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check the radius.

        Raises:
            ValueError: when it is not a positive, finite number.
        """
        object.__setattr__(self, "radius", require_positive("radius", self.radius))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the sorted indices of the points kept.

        Args:
            records: the points to choose from.

        Returns:
            The sorted indices of the points to keep.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        xyz, index = records.stack(), records.index(3)
        kept = []
        free = np.ones(len(records), dtype=bool)
        for point in np.random.default_rng(self.seed).permutation(len(records)):
            if free[point]:
                kept.append(point)
                free[index.within(xyz[point], self.radius)] = False
        return np.sort(np.array(kept, dtype=np.intp))


@dataclass(frozen=True)
class FarthestPointSample(Sampler, kind="sample.farthest"):
    """Keeps a number of points spread as widely as possible.

    It starts with the point farthest from the middle of the cloud and goes on adding the one farthest from all those
    it has. Every step looks at every point, so the cost grows with the number of points times the number kept.

    Attributes:
        target: how many points to keep; a cloud with fewer keeps all it has.

    Examples:
        - Three points of a line: an end, the other end, and the middle:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.arange(11.0), np.zeros(11), np.zeros(11))
            >>> FarthestPointSample(3).select(records).tolist()
            [0, 5, 10]

            ```
    """

    target: int

    def __post_init__(self) -> None:
        """Check the number of points.

        Raises:
            ValueError: when it is negative.
        """
        if self.target < 0:
            raise ValueError(f"target must be non-negative; got {self.target}")

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the sorted indices of the points kept.

        Args:
            records: the points to choose from.

        Returns:
            The sorted indices of the points to keep.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        keep = min(int(self.target), len(records))
        if not keep:
            return np.empty(0, dtype=np.intp)
        records.require_finite()
        xyz = records.stack()
        point = int(np.argmax(np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)))
        kept, distance = [point], np.full(len(xyz), np.inf)
        for _ in range(keep - 1):
            distance = np.minimum(distance, np.linalg.norm(xyz - xyz[point], axis=1))
            distance[point] = -1.0  # where points coincide the farthest is at distance zero; never take one twice
            point = int(np.argmax(distance))
            kept.append(point)
        return np.sort(np.array(kept, dtype=np.intp))
