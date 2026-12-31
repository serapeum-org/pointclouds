"""Measure how high each point stands above the ground."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.classify.ground import GroundClassifier
from pointclouds.geometry import Surface
from pointclouds.ops.aggregate import Aggregator, Interpolator, Nearest, Tin
from pointclouds.ops.base import Annotator, Scope
from pointclouds.records import PointRecords

__all__ = ["HeightAboveGround", "HeightAboveTerrain"]


@dataclass(frozen=True)
class HeightAboveGround(Annotator, kind="height.ground"):
    """Adds `height_above_ground`, measured from the cloud's own ground points.

    The ground is the surface through the points of class 2, so classify the cloud first. It is read at the x/y of
    every point, and the height above it is what is left of z. A ground point has height zero, unless a lower one is
    at the same x/y: a surface has one height per place, and the lowest counts.

    A triangle can be as wide as the gap it spans, so a point's height may depend on ground points any distance away.

    Attributes:
        method: how the surface is interpolated: `"tin"` (triangles between the ground points; beyond their hull, the
            nearest one), `"nn"` (the nearest ground point) or `"rbf"` (a smooth surface; slow on many points).

    Examples:
        - A point 3 above sloping ground:
            ```python
            >>> import numpy as np
            >>> x, y = np.array([0.0, 10.0, 0.0, 10.0, 5.0]), np.array([0.0, 0.0, 10.0, 10.0, 5.0])
            >>> z = np.array([0.0, 1.0, 0.0, 1.0, 3.5])
            >>> records = PointRecords(x, y, z, {"classification": [2, 2, 2, 2, 5]})
            >>> HeightAboveGround().apply(records).column("height_above_ground").tolist()
            [0.0, 0.0, 0.0, 0.0, 3.0]

            ```
    """

    method: str = "tin"

    def __post_init__(self) -> None:
        """Check the method.

        Raises:
            ValueError: when it does not name an interpolator.
        """
        if not isinstance(Aggregator.parse(self.method), Interpolator):
            raise ValueError(f"method must be an interpolator, 'tin', 'nn' or 'rbf'; got {self.method!r}")

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the heights.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            MissingDimensionError: when the points have no classification.
            ValueError: when none of them is ground, a point has a coordinate that is not finite, or `"rbf"` has no
                surface through the ground points, such as points all on one line.
        """
        if not len(records):
            return {"height_above_ground": np.empty(0)}
        records.require_finite()
        ground = records.take(records.column("classification") == GroundClassifier.GROUND)
        if not len(ground):
            raise ValueError("no point is classified as ground (2), so there is nothing to measure from")
        ground = ground.take(ground.lowest_at_each_place())
        points, targets = ground.stack(("x", "y")), records.stack(("x", "y"))
        interpolator = Aggregator.parse(self.method)
        assert isinstance(interpolator, Interpolator)  # noqa: S101 - checked when this object was built
        terrain = interpolator.sample(points, ground.z, targets, np.nan)
        beyond = np.isnan(terrain)
        if beyond.any() and not isinstance(interpolator, Tin):
            raise ValueError(f"there is no {self.method!r} surface through these ground points; use 'tin' or 'nn'")
        if beyond.any():
            terrain[beyond] = Nearest().sample(points, ground.z, targets[beyond], np.nan)
        return {"height_above_ground": records.z - terrain}


@dataclass(frozen=True, eq=False)
class HeightAboveTerrain(Annotator, scope=Scope.POINT):
    """Adds `height_above_ground`, measured from a terrain model that already exists.

    Each point is compared with the cell it is in, so the heights are as fine as the model. The operation holds the
    model, which has no place in a spec: it runs like any other but cannot be saved to JSON.

    Attributes:
        terrain: the terrain heights, as :meth:`~pointclouds.points.PointCloud.to_grid` returns them. A point off
            the surface, or over an empty cell, gets `NaN`. Empty cells have to be `NaN`, which they are unless
            `to_grid` was given another `nodata`: a surface does not say which number means "empty", so -9999 would be
            taken for a height.

    Examples:
        - A flat terrain at 100, and a point outside it:
            ```python
            >>> import numpy as np
            >>> terrain = Surface(np.full((1, 2), 100.0), (0.0, 1.0, 0.0, 1.0, 0.0, -1.0), None)
            >>> records = PointRecords(np.array([0.5, 1.5, 9.0]), np.full(3, 0.5), np.array([100.0, 112.0, 101.0]))
            >>> HeightAboveTerrain(terrain).apply(records).column("height_above_ground").tolist()
            [0.0, 12.0, nan]

            ```
    """

    terrain: Surface

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the heights.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Raises:
            ValueError: when the terrain and the points are in different CRSs.
        """
        if self.terrain.crs is not None and records.crs is not None and self.terrain.crs != records.crs:
            raise ValueError(f"the terrain is in {self.terrain.crs} and the points are in {records.crs}")
        return {"height_above_ground": records.z - self.terrain.sample(records.x, records.y)}
