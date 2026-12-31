"""Tell the points on the terrain from everything standing on it.

Each method is a :class:`GroundClassifier`; :meth:`GroundClassifier.parse` picks the class for a method name, and
:func:`classify_ground` is the same as a function. NumPy and `scipy.ndimage` only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from pointclouds.classify.base import Classifier
from pointclouds.geometry import GridGeometry
from pointclouds.ops.base import Operation
from pointclouds.records import PointRecords

if TYPE_CHECKING:
    from pointclouds.points import PointCloud

__all__ = ["GroundClassifier", "ZhangGroundClassifier", "classify_ground"]


class GroundClassifier(Classifier):
    """A classifier that calls every point ground or not.

    The method name a caller uses is the last part of the operation's kind: `"zhang"` for `"classify.ground.zhang"`.
    Another package adds a method by registering an operation under that prefix.
    """

    #: ASPRS codes: `2` is ground; everything else is left "unclassified".
    GROUND: ClassVar[int] = 2
    NON_GROUND: ClassVar[int] = 1

    _PREFIX: ClassVar[str] = "classify.ground."

    @staticmethod
    def parse(method: str | GroundClassifier, **options: Any) -> GroundClassifier:
        """Build the classifier a caller named.

        Args:
            method: the method's name, or a classifier, which is returned as it is.
            **options: settings by field name. Those the named method does not have are ignored, so a caller may pass
                every setting it knows of.

        Returns:
            The classifier.

        Raises:
            ValueError: when there is no such method, or a setting is out of range.

        Examples:
            - A name and a setting:
                ```python
                >>> GroundClassifier.parse("zhang", cell_size=2.0)
                ZhangGroundClassifier(cell_size=2.0, window_cells=5, slope_threshold=1.0)

                ```
        """
        if isinstance(method, GroundClassifier):
            return method
        if method == "axelsson":
            raise NotImplementedError(
                "the Axelsson 2000 TIN-progressive ground filter is not implemented; use method='zhang' for the "
                "morphological top-hat filter, or pre-classify the cloud with PDAL / lasground"
            )
        prefix = GroundClassifier._PREFIX
        known = Operation._registry.find(f"{prefix}{method}")
        if known is None or not issubclass(known, GroundClassifier):
            names = sorted(kind.removeprefix(prefix) for kind in Operation._registry if kind.startswith(prefix))
            raise ValueError(f"method must be one of {names}; got {method!r}")
        wanted = {field.name for field in fields(known)}  # type: ignore[arg-type]  # each is a dataclass
        return known(**{name: value for name, value in options.items() if name in wanted})

    @classmethod
    def _codes(cls, is_ground: np.ndarray) -> np.ndarray:
        """Return the class codes for a mask of ground points."""
        return np.where(is_ground, cls.GROUND, cls.NON_GROUND).astype(np.uint8)


@dataclass(frozen=True)
class ZhangGroundClassifier(GroundClassifier, kind="classify.ground.zhang"):
    """A morphological filter with one window (after Zhang 2003).

    The cloud is reduced to the lowest point of each cell. That grid is opened (eroded, then dilated) with a square
    window, which shaves off whatever is narrower than the window, and a point is ground when it is not far above
    the result. Fast, and good on fairly flat terrain. The window has to be wider than the widest building.

    The grid starts at the cloud's own corner and an empty cell takes the lowest height of the whole cloud, so the
    result for one point can depend on points anywhere.

    Attributes:
        cell_size: the cell's edge length, in CRS units.
        window_cells: the window's side, in cells.
        slope_threshold: how far above the opened grid a point may be and still be ground, in the units of z.

    Examples:
        - One point 50 units above a flat plane:
            ```python
            >>> import numpy as np
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(3.0), np.arange(3.0)))
            >>> records = PointRecords(np.append(gx, 1.0), np.append(gy, 1.0), np.append(np.zeros(9), 50.0))
            >>> ZhangGroundClassifier(window_cells=3).classify(records).tolist()
            [2, 2, 2, 2, 2, 2, 2, 2, 2, 1]

            ```
    """

    cell_size: float = 1.0
    window_cells: int = 5
    slope_threshold: float = 1.0

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when `cell_size` is not positive, `window_cells` is below 1, or `slope_threshold` is negative.
        """
        if self.cell_size <= 0:
            raise ValueError(f"cell_size must be positive; got {self.cell_size!r}")
        if self.window_cells < 1:
            raise ValueError(f"window_cells must be >= 1; got {self.window_cells!r}")
        if self.slope_threshold < 0:
            raise ValueError(f"slope_threshold must be non-negative; got {self.slope_threshold!r}")

    def classify(self, records: PointRecords) -> np.ndarray:
        """Return `2` for the points on the opened surface and `1` for those above it."""
        from scipy.ndimage import grey_opening

        if not len(records):
            return np.empty(0, dtype=np.uint8)
        # Points sharing one x or one y have an extent with no area, which still gets one column or row here.
        grid = GridGeometry.from_extent(records.bounds, self.cell_size, allow_degenerate=True)
        row, col = grid.cell_index(records.x, records.y)
        lowest = np.full(grid.shape, np.inf)
        np.minimum.at(lowest, (row, col), records.z)
        filled = np.isfinite(lowest)
        if not filled.any():
            return self._codes(np.zeros(len(records), dtype=bool))
        # An empty cell takes the lowest height there is, so that the window has a finite surface to work on.
        surface = np.where(filled, lowest, lowest[filled].min())
        opened = grey_opening(surface, size=int(self.window_cells))
        return self._codes(records.z - opened[row, col] <= self.slope_threshold)


def classify_ground(
    cloud: PointCloud,
    *,
    method: str | GroundClassifier = "zhang",
    cell_size: float = 1.0,
    window_cells: int = 5,
    slope_threshold: float = 1.0,
) -> np.ndarray:
    """Classify each point of a cloud as ground or non-ground.

    The function form of :class:`GroundClassifier`. To get the cloud back with its classes attached, apply the
    classifier instead: `cloud.apply(ZhangGroundClassifier())`.

    Args:
        cloud: the cloud to classify; its records are loaded if they are not in memory yet.
        method: `"zhang"` (:class:`ZhangGroundClassifier`), or a classifier built with settings of its own, for which
            the arguments below are ignored. `"axelsson"` is not implemented.
        cell_size: the edge length, in CRS units, of the lowest-point grid. Smaller cells capture finer ground detail.
        window_cells: the side, in cells, of the window. Zhang only.
        slope_threshold: how far, in the units of z, a point may be above the opened grid and still be ground.
            Zhang only.

    Returns:
        An `(N,)` uint8 array of ASPRS class codes parallel to the cloud's points: `2` (ground) or `1` (non-ground).

    Raises:
        ValueError: when the method is not known or a setting is out of range.
        NotImplementedError: when `method="axelsson"`.

    Examples:
        - A flat plane and one point 50 units above it:
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(3.0), np.arange(3.0)))
            >>> cloud = PointCloud(x=np.append(gx, 1.0), y=np.append(gy, 1.0), z=np.append(np.zeros(9), 50.0))
            >>> classify_ground(cloud, cell_size=1.0, window_cells=3).tolist()
            [2, 2, 2, 2, 2, 2, 2, 2, 2, 1]

            ```
    """
    classifier = GroundClassifier.parse(
        method, cell_size=cell_size, window_cells=window_cells, slope_threshold=slope_threshold
    )
    return classifier.classify(cloud.records)
