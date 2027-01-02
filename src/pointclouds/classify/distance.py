"""Compare a cloud with another one."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.ops.base import Annotator, Scope
from pointclouds.records import PointRecords

__all__ = ["CloudDistance"]


@dataclass(frozen=True, eq=False)
class CloudDistance(Annotator, scope=Scope.POINT):
    """Adds `cloud_distance`: how far each point is from the nearest point of a reference cloud, in 3-D.

    Between two surveys of one place it shows where something came or went. It is never negative and says nothing
    about direction, and it cannot be smaller than the spacing of the reference allows.

    The operation holds the reference, which has no place in a spec: it runs like any other but cannot be saved to
    JSON.

    Attributes:
        reference: the points to measure from; `cloud.records` for a :class:`~pointclouds.points.PointCloud`.

    Examples:
        - A cloud and the same cloud raised by half a unit:
            ```python
            >>> import numpy as np
            >>> before = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3))
            >>> after = before.with_coordinates(before.x, before.y, before.z + 0.5)
            >>> CloudDistance(before).apply(after).column("cloud_distance").tolist()
            [0.5, 0.5, 0.5]

            ```
    """

    reference: PointRecords

    def __post_init__(self) -> None:
        """Check the reference.

        Raises:
            ValueError: when it has no points.
        """
        if not len(self.reference):
            raise ValueError("the reference cloud has no points to measure from")

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the distances.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            ValueError: when the two clouds are in different CRSs, or a point has a coordinate that is not finite.
        """
        if self.reference.crs is not None and records.crs is not None and self.reference.crs != records.crs:
            raise ValueError(f"the reference is in {self.reference.crs} and the points are in {records.crs}")
        records.require_finite()
        distance, _ = self.reference.index(3).nearest(records.stack())
        return {"cloud_distance": distance}
