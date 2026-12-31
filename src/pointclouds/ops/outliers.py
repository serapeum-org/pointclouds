"""Find the points that stand alone: noise from birds, dust, water and multiple reflections.

Both selectors keep the **outliers**, so what they are called is what they select. Turn one around to remove them, or
hand it to :class:`~pointclouds.classify.noise.NoiseClassifier` to label them:

```python
clean = cloud.select(~RadiusOutlier(radius=1.0, min_neighbours=4))
labelled = cloud.apply(NoiseClassifier(StatisticalOutlier()))
```

Distances are measured in 3-D, in the units of the coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.ops.base import Scope, Selector, require_positive
from pointclouds.records import PointRecords

__all__ = ["RadiusOutlier", "StatisticalOutlier"]


@dataclass(frozen=True)
class RadiusOutlier(Selector, kind="outlier.radius", scope=Scope.LOCAL):
    """Selects the points with too few others nearby.

    Attributes:
        radius: how far to look, in CRS units.
        min_neighbours: how many other points within the radius make a point an ordinary one.

    Examples:
        - Four points together and one far off:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.0, 0.1, 0.2, 0.3, 50.0]), np.zeros(5), np.zeros(5))
            >>> RadiusOutlier(radius=1.0, min_neighbours=2).select(records).tolist()
            [False, False, False, False, True]
            >>> (~RadiusOutlier(radius=1.0, min_neighbours=2)).apply(records).x.tolist()
            [0.0, 0.1, 0.2, 0.3]

            ```
    """

    radius: float
    min_neighbours: int = 2

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when `radius` is not a positive, finite number or `min_neighbours` is below 1.
        """
        object.__setattr__(self, "radius", require_positive("radius", self.radius))
        if self.min_neighbours < 1:
            raise ValueError(f"min_neighbours must be at least 1; got {self.min_neighbours!r}")

    @property
    def halo(self) -> float:
        """The radius: a point is judged by what lies within it."""
        return self.radius

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points with fewer than `min_neighbours` others within the radius.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        if not len(records):
            return np.zeros(0, dtype=bool)
        return records.index(3).crowding(self.radius) < self.min_neighbours


@dataclass(frozen=True)
class StatisticalOutlier(Selector, kind="outlier.statistical"):
    """Selects the points that are unusually far from their neighbours.

    The mean distance from each point to its nearest neighbours is compared with that of the whole cloud: a point is an
    outlier when its own exceeds the average by more than `multiplier` standard deviations. That adapts to the density
    of the cloud, but the average is taken over all of it, so the result for a part of a cloud differs from the result
    for the whole. The defaults are PDAL's.

    Attributes:
        k: how many neighbours to measure.
        multiplier: how many standard deviations above the average is too far. A smaller number selects more points.

    Examples:
        - A regular line of points and one far off:
            ```python
            >>> import numpy as np
            >>> x = np.append(np.arange(20.0), 500.0)
            >>> records = PointRecords(x, np.zeros(21), np.zeros(21))
            >>> StatisticalOutlier(k=4).apply(records).x.tolist()
            [500.0]

            ```
    """

    k: int = 8
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when `k` is below 1 or `multiplier` is not a finite number.
        """
        if self.k < 1:
            raise ValueError(f"k must be at least 1; got {self.k!r}")
        if not np.isfinite(self.multiplier):
            raise ValueError(f"multiplier must be a finite number; got {self.multiplier!r}")

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of outliers. A cloud of one point has nothing to compare it with, and so none.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        others = min(self.k, len(records) - 1)
        if others < 1:
            return np.zeros(len(records), dtype=bool)
        distance, _ = records.index(3).neighbours(others)
        reach = distance.mean(axis=1)
        return reach > reach.mean() + self.multiplier * reach.std()
