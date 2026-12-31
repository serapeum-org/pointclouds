"""Group the points that lie together."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.ops.base import Annotator, require_positive
from pointclouds.records import PointRecords

__all__ = ["ConnectedComponents", "Dbscan"]


@dataclass(frozen=True)
class Dbscan(Annotator, kind="cluster.dbscan"):
    """Adds `cluster_id` by density (Ester and others 1996).

    A point with enough others within the radius is a core point. Core points within the radius of each other are in
    one cluster, and so on along any chain of them. A point near a core point without being one belongs to the
    cluster of the nearest. What is left is noise, numbered -1.

    Clusters are numbered from 0 in the order of their first point. A chain can cross the whole cloud, so the result
    for a part says nothing about the whole.

    Attributes:
        radius: how near two points have to be, in CRS units, measured in 3-D.
        min_points: how many points within the radius, itself included, make a point a core point.

    Examples:
        - Two groups and a point on its own:
            ```python
            >>> import numpy as np
            >>> x = np.array([0.0, 0.5, 1.0, 9.0, 9.5, 10.0, 50.0])
            >>> records = PointRecords(x, np.zeros(7), np.zeros(7))
            >>> Dbscan(radius=0.6, min_points=2).apply(records).column("cluster_id").tolist()
            [0, 0, 0, 1, 1, 1, -1]

            ```
    """

    radius: float
    min_points: int = 5

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when `radius` is not a positive, finite number or `min_points` is below 1.
        """
        object.__setattr__(self, "radius", require_positive("radius", self.radius))
        if self.min_points < 1:
            raise ValueError(f"min_points must be at least 1; got {self.min_points!r}")

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the cluster of each point, as `int32`.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        n = len(records)
        if not n:
            return {"cluster_id": np.empty(0, dtype=np.int32)}
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        index = records.index(3)
        core = index.crowding(self.radius) + 1 >= self.min_points
        first, second = index.pairs(self.radius).T
        linked = core[first] & core[second]
        links = coo_matrix((np.ones(linked.sum(), dtype=bool), (first[linked], second[linked])), shape=(n, n))
        _, label = connected_components(links, directed=False)
        belongs = core.copy()

        # Points beside a cluster: each takes the cluster of the nearest core point, so their order plays no part.
        beside = np.concatenate([first[core[second] & ~core[first]], second[core[first] & ~core[second]]])
        inside = np.concatenate([second[core[second] & ~core[first]], first[core[first] & ~core[second]]])
        distance = np.linalg.norm(index.coordinates[beside] - index.coordinates[inside], axis=1)
        nearest_last = np.argsort(-distance, kind="stable")
        label[beside[nearest_last]] = label[inside[nearest_last]]
        belongs[beside] = True

        ids = np.full(n, -1, dtype=np.int32)
        _, begins, member = np.unique(label[belongs], return_index=True, return_inverse=True)
        rank = np.empty(len(begins), dtype=np.int32)
        rank[np.argsort(begins)] = np.arange(len(begins))
        ids[belongs] = rank[member]
        return {"cluster_id": ids}


@dataclass(frozen=True)
class ConnectedComponents(Annotator, kind="cluster.connected"):
    """Adds `cluster_id`: points within a distance of each other are in one cluster, and so on along any chain.

    Every point is in a cluster, if only its own. It is :class:`Dbscan` without a demand on the density, which a
    single row of points between two groups is enough to join.

    Attributes:
        radius: how near two points have to be, in CRS units, measured in 3-D.

    Examples:
        - Two groups and a point on its own:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.0, 0.5, 9.0, 9.5, 50.0]), np.zeros(5), np.zeros(5))
            >>> ConnectedComponents(radius=0.6).apply(records).column("cluster_id").tolist()
            [0, 0, 1, 1, 2]

            ```
    """

    radius: float

    def __post_init__(self) -> None:
        """Check the radius.

        Raises:
            ValueError: when it is not a positive, finite number.
        """
        object.__setattr__(self, "radius", require_positive("radius", self.radius))

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the cluster of each point, as `int32`.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        return Dbscan(self.radius, min_points=1).compute(records)
