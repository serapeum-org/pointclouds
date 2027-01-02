"""Move a cloud from one coordinate reference system to another."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pyproj import CRS, Transformer
from pyproj.transformer import TransformerGroup

from pointclouds._crs import has_vertical_axis
from pointclouds.ops.base import Scope, Transform
from pointclouds.records import PointRecords

__all__ = ["Reprojection"]


@dataclass(frozen=True)
class Reprojection(Transform, kind="reproject", scope=Scope.POINT):
    """Reprojects the points into another CRS with pyproj.

    Coordinates are read and written as `(x, y)`, that is easting-northing or longitude-latitude, whatever axis order
    the EPSG registry gives either CRS. :meth:`~pointclouds.points.PointCloud.to_crs` explains the choices in full.

    Attributes:
        target: the CRS to move to, as anything :class:`pyproj.CRS` accepts.
        vertical: transform z as well. Both CRSs need a vertical axis then, and the most accurate operation between
            them must be installed; nothing less accurate is used in its place.
        on_invalid: what to do with a point the transformation cannot place: `"raise"`, `"mask"` (its x, y and z
            become `NaN`) or `"drop"` (the point is removed).

    Examples:
        - The table comes back in the target CRS, with its attributes:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(
            ...     np.array([155000.0]), np.array([463000.0]), np.zeros(1), {"classification": [2]}, crs="EPSG:28992"
            ... )
            >>> moved = Reprojection("EPSG:4326").apply(records)
            >>> round(float(moved.x[0]), 2), round(float(moved.y[0]), 2), moved.crs.to_epsg()
            (5.39, 52.16, 4326)
            >>> moved.column("classification").tolist()
            [2]

            ```
    """

    target: CRS | str | int
    vertical: bool = False
    on_invalid: Literal["raise", "mask", "drop"] = "raise"

    def __post_init__(self) -> None:
        """Hold the target as a `CRS`.

        Raises:
            ValueError: when `on_invalid` is not one of its three values.
            pyproj.exceptions.CRSError: when `target` is not a CRS.
        """
        if self.on_invalid not in ("raise", "mask", "drop"):
            raise ValueError(f"on_invalid must be 'raise', 'mask' or 'drop'; got {self.on_invalid!r}")
        object.__setattr__(self, "target", CRS.from_user_input(self.target))

    def apply(self, records: PointRecords) -> PointRecords:
        """Return the points in the target CRS.

        Args:
            records: the points; their CRS is the one to move from.

        Returns:
            A table in the target CRS, every attribute still in step. It has fewer points only when `on_invalid` is
            `"drop"`.

        Raises:
            ValueError: when the points have no CRS, or `vertical` is asked for and cannot be done exactly.
            pyproj.exceptions.ProjError: when a point cannot be placed and `on_invalid` is `"raise"`.
        """
        if records.crs is None:
            raise ValueError("cannot reproject a cloud whose crs is None; set a source CRS first")
        strict = self.on_invalid == "raise"
        transformer = self._transformer(records.crs)
        if self.vertical:
            x, y, z = transformer.transform(records.x, records.y, records.z, errcheck=strict)
        else:
            (x, y), z = transformer.transform(records.x, records.y, errcheck=strict), records.z
        moved = records.with_coordinates(x, y, z, crs=self.target)
        if strict:
            return moved
        placed = np.isfinite(moved.x) & np.isfinite(moved.y)
        if self.vertical:
            placed &= np.isfinite(moved.z)
        if self.on_invalid == "drop":
            return moved.take(placed)
        return moved.with_coordinates(*(np.where(placed, axis, np.nan) for axis in (moved.x, moved.y, moved.z)))

    def _transformer(self, source: CRS) -> Transformer:
        """Return the transformation from a CRS to the target.

        Args:
            source: the CRS to move from.

        Returns:
            The transformer, working in `(x, y)` order.

        Raises:
            ValueError: when `vertical` is set and either CRS has no vertical axis, or the most accurate operation
                between them needs a grid that is not installed.
        """
        target = CRS.from_user_input(self.target)
        if not self.vertical:
            return Transformer.from_crs(source, target, always_xy=True)
        between = f"{source.to_string()!r} and {target.to_string()!r}"
        if not (has_vertical_axis(source) and has_vertical_axis(target)):
            raise ValueError(
                "vertical=True needs a compound or 3-D CRS (one with a vertical axis) on both sides; "
                f"got {between}. Refusing rather than leaving z in the source datum."
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the "best unavailable" warning becomes the refusal below
            group = TransformerGroup(source, target, always_xy=True)
        if not group.best_available:
            raise ValueError(
                f"vertical=True needs the most accurate vertical operation between {between}, but its grid (e.g. a "
                "geoid model) is not installed; refusing rather than leaving z in the source datum."
            )
        return group.transformers[0]
