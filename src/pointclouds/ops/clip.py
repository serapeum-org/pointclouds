"""Clip a cloud to a region: a box or a polygon.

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
from pointclouds.ops.base import Scope, Selector
from pointclouds.records import PointRecords

__all__ = ["InBBox", "InPolygon", "Region"]


class Region(Selector, scope=Scope.POINT):
    """A selector that keeps the points inside an area."""

    @staticmethod
    def parse(*, bbox: Any = None, polygon: Any = None) -> Region:
        """Build the region a caller described by keyword.

        Args:
            bbox: `(xmin, ymin, xmax, ymax)`; see :class:`InBBox`.
            polygon: an `(M, 2)` array of vertices; see :class:`InPolygon`.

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
        if (bbox is None) == (polygon is None):
            raise ValueError("clip needs exactly one of bbox or polygon")
        return InPolygon(polygon) if bbox is None else InBBox(bbox)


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
        """Return the mask of points inside the box."""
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
        """Return the mask of points inside the ring."""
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
