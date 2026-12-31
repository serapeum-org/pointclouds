"""Clip a cloud to a region: a box, a polygon or a circle.

Each region is a :class:`~pointclouds.ops.base.Selector`, so it can be combined with others, stored in a pipeline and
applied chunk by chunk. :meth:`Region.parse` picks the class for the keywords
:meth:`~pointclouds.points.PointCloud.clip` takes.

Clipping stays in the pure-NumPy core: the package installs anywhere NumPy runs, so shapely is not a dependency. Left
to the `[gis]` vector path (a pyramids `FeatureCollection`) are polygons with holes, multipart polygons, and shapely
or OGR geometry objects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pointclouds.geometry import BBox
from pointclouds.ops.base import Scope, Selector, require_positive
from pointclouds.records import PointRecords

__all__ = ["InBBox", "InCircle", "InPolygon", "Region"]


class Region(Selector, scope=Scope.POINT):
    """A selector that keeps the points inside an area."""

    @staticmethod
    def parse(*, bbox: Any = None, polygon: Any = None, circle: Any = None) -> Region:
        """Build the region a caller described by keyword.

        Args:
            bbox: `(xmin, ymin, xmax, ymax)`; see :class:`InBBox`.
            polygon: an `(M, 2)` array of vertices; see :class:`InPolygon`.
            circle: `(x, y, radius)`; see :class:`InCircle`.

        Returns:
            The region.

        Raises:
            ValueError: when none or several of the keywords are given, or the one given is malformed.

        Examples:
            - The keyword decides the class:
                ```python
                >>> Region.parse(bbox=(0, 0, 1, 1))
                InBBox(bbox=BBox(xmin=0.0, ymin=0.0, xmax=1.0, ymax=1.0))

                ```
        """
        if sum(given is not None for given in (bbox, polygon, circle)) != 1:
            raise ValueError("clip needs exactly one of bbox, polygon or circle")
        if bbox is not None:
            return InBBox(bbox)
        if polygon is not None:
            return InPolygon(polygon)
        if len(circle) != 3:
            raise ValueError(f"circle must be (x, y, radius); got {circle!r}")
        return InCircle(tuple(circle[:2]), circle[2])


@dataclass(frozen=True)
class InBBox(Region, kind="crop.bbox"):
    """Keeps the points inside an axis-aligned box, edges included.

    Attributes:
        bbox: the extent, as a :class:`~pointclouds.geometry.BBox` or `(xmin, ymin, xmax, ymax)`. An infinite edge
            leaves that side open.

    Examples:
        - A point on an edge counts as inside:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.0, 5.0, 10.0]), np.zeros(3), np.zeros(3))
            >>> InBBox((5, -1, 10, 1)).select(records).tolist()
            [False, True, True]

            ```
    """

    bbox: BBox | Sequence[float]

    def __post_init__(self) -> None:
        """Hold the box as a `BBox`.

        Raises:
            ValueError: when it is not four numbers, none of them `NaN`, with `xmin <= xmax` and `ymin <= ymax`.
        """
        object.__setattr__(self, "bbox", BBox.of(self.bbox))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points inside the box.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        return BBox.of(self.bbox).contains(records.x, records.y)


@dataclass(frozen=True)
class InPolygon(Region, kind="crop.polygon"):
    """Keeps the points inside a polygon given as a single ring.

    Points are tested by even-odd ray casting, one pass over the points per edge of the ring. A point exactly on the
    boundary may fall on either side, as it always does under that rule.

    Attributes:
        ring: `(x, y)` vertices, as an `(M, 2)` array or a sequence of pairs. The ring closes itself, so the first
            vertex need not be repeated.

    Examples:
        - A triangle keeps the point inside it:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([1.0, 3.0]), np.array([1.0, 3.0]), np.zeros(2))
            >>> InPolygon([(0, 0), (4, 0), (0, 4)]).select(records).tolist()
            [True, False]

            ```
    """

    ring: Any

    def __post_init__(self) -> None:
        """Hold the ring as a tuple of vertices.

        Raises:
            ValueError: when it is not an `(M, 2)` array of at least three vertices.
        """
        ring = np.asarray(self.ring, dtype=np.float64)
        if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
            raise ValueError(f"polygon must be an (M, 2) array of at least 3 vertices; got shape {ring.shape}")
        object.__setattr__(self, "ring", tuple(map(tuple, ring.tolist())))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points inside the ring.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        x, y = records.x, records.y
        px, py = np.asarray(self.ring).T
        inside = np.zeros(len(records), dtype=bool)
        # Walk each edge (j -> i). A horizontal edge never flips the parity, since the crossing test rules it out,
        # so the division by zero it causes is silenced and its result unused.
        with np.errstate(divide="ignore", invalid="ignore"):
            j = len(px) - 1
            for i in range(len(px)):
                crosses = (py[i] > y) != (py[j] > y)
                x_at_edge = (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i]
                inside ^= crosses & (x < x_at_edge)
                j = i
        return inside


@dataclass(frozen=True)
class InCircle(Region, kind="crop.circle"):
    """Keeps the points within a distance of a centre, measured in x/y; the edge is included.

    Attributes:
        centre: `(x, y)` of the centre.
        radius: the distance, in CRS units.

    Examples:
        - A plot of radius 5; height does not count:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([0.0, 3.0, 4.0]), np.array([0.0, 4.0, 4.0]), np.array([0.0, 99.0, 0.0]))
            >>> InCircle((0, 0), 5).select(records).tolist()
            [True, True, False]

            ```
    """

    centre: tuple[float, float]
    radius: float

    def __post_init__(self) -> None:
        """Hold the centre as a pair of floats.

        Raises:
            ValueError: when the centre is not two finite numbers or the radius is not a positive, finite one.
        """
        centre = tuple(float(value) for value in self.centre)
        if len(centre) != 2 or not np.isfinite(centre).all():
            raise ValueError(f"centre must be two finite numbers (x, y); got {self.centre!r}")
        object.__setattr__(self, "centre", centre)
        object.__setattr__(self, "radius", require_positive("radius", self.radius))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points within the circle.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        return np.hypot(records.x - self.centre[0], records.y - self.centre[1]) <= self.radius
