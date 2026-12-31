"""Thin a cloud: keep a random share of its points, or one per cube of space.

Each method is a :class:`Sampler`, a selector that answers with indices in point order, so the thinned cloud keeps the
order of the original. :meth:`Sampler.parse` picks the class for the keywords
:meth:`~pointclouds.points.PointCloud.decimate` takes. Pure NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.ops.base import Selector
from pointclouds.records import PointRecords

__all__ = ["RandomSample", "Sampler", "VoxelSample"]


class Sampler(Selector):
    """A selector that thins a cloud. What it keeps depends on the whole cloud, so it cannot run chunk by chunk."""

    @staticmethod
    def parse(
        method: str = "random",
        *,
        target: int | None = None,
        fraction: float | None = None,
        voxel_size: float | None = None,
        seed: int | None = None,
    ) -> Sampler:
        """Build the sampler a caller described by keyword.

        Args:
            method: `"random"` for :class:`RandomSample`, `"voxel"` for :class:`VoxelSample`.
            target: how many points to keep; for `"random"`.
            fraction: the share of points to keep; for `"random"`.
            voxel_size: the cube's edge length; for `"voxel"`.
            seed: makes a random sample reproducible; for `"random"`.

        Returns:
            The sampler.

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
            return VoxelSample(voxel_size)
        raise ValueError(f"unknown decimation method {method!r}; expected 'random' or 'voxel'")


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
        """Return the sorted indices of the sample."""
        n = len(records)
        if self.fraction is None:
            keep = min(int(self.target or 0), n)
        else:
            # Rounding a small share down to nothing would turn "keep some" into "keep none".
            keep = min(n, max(1, int(round(self.fraction * n))))
        chosen = np.random.default_rng(self.seed).choice(n, size=keep, replace=False)
        chosen.sort()
        return chosen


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

    size: float | None

    def __post_init__(self) -> None:
        """Check the cube size.

        Raises:
            ValueError: when it is missing or not positive.
        """
        if self.size is None or not (np.isfinite(self.size) and self.size > 0):
            raise ValueError(f"voxel decimation needs a positive voxel_size; got {self.size}")
        object.__setattr__(self, "size", float(self.size))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the sorted indices of the first point in each occupied cube."""
        if not len(records):
            return np.empty(0, dtype=np.intp)
        xyz = records.stack()
        cube = np.floor((xyz - xyz.min(axis=0)) / self.size).astype(np.int64)
        _, first = np.unique(cube, axis=0, return_index=True)
        first.sort()
        return first
