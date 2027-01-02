"""Tell the points on the terrain from everything standing on it.

- :class:`PmfGroundClassifier` shaves objects off a grid of lowest points with windows of growing size. The one to try
  first: it copes with buildings of different sizes and with cliffs, and runs tile by tile. Where the terrain is
  steeper than its `slope` setting it loses ground.
- :class:`AxelssonGroundClassifier` starts from a few sure ground points and adds those that fit the surface through
  them. It loses less on steep hills, needs the whole cloud, and is slower.
- :class:`ZhangGroundClassifier` is the first with a single window: fast, for fairly flat terrain.

All of them trust the lowest points, so remove or label noise below the ground first; see
:mod:`pointclouds.ops.outliers`.

Each is a :class:`GroundClassifier`; :meth:`GroundClassifier.parse` picks the class for a method name, and
:func:`classify_ground` is the same as a function. NumPy and SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from pointclouds.classify.base import Classifier
from pointclouds.geometry import GridGeometry
from pointclouds.ops.base import Operation, Scope, require_positive
from pointclouds.records import PointRecords

if TYPE_CHECKING:
    from scipy.spatial import Delaunay

    from pointclouds.points import PointCloud

__all__ = [
    "AxelssonGroundClassifier",
    "GroundClassifier",
    "PmfGroundClassifier",
    "ZhangGroundClassifier",
    "classify_ground",
]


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
        """Return `2` for the points on the opened surface and `1` for those above it.

        Args:
            records: the points.

        Returns:
            `(N,)` uint8 array of ASPRS class codes.

        Raises:
            ValueError: when a point has an x or y that is not finite. One without a height is not ground.
        """
        from scipy.ndimage import grey_opening

        if not len(records):
            return np.empty(0, dtype=np.uint8)
        records.require_finite(("x", "y"))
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


@dataclass(frozen=True)
class PmfGroundClassifier(GroundClassifier, kind="classify.ground.pmf", scope=Scope.LOCAL):
    """The progressive morphological filter (Zhang and others 2003), with windows of growing size.

    The cloud is reduced to the lowest point of each cell, and that grid is opened with one window after another, each
    wider than the last. A small window removes a car and leaves a hall standing; a later one removes the hall. A
    point stays ground while it is no more than a threshold above the opened grid. The threshold allows for what sloping
    ground rises within a cell, and grows with the window by as much as it rises across it.

    Along the uphill edge of a cloud, and of a gap in it, there is no ground beyond to hold the opened grid up, and
    sloping ground is lost in a strip up to half of `max_window` wide. Cut the cloud that much wider than the area of
    interest.

    The cells are counted from the origin of the coordinate system and an empty cell stays empty, so a point is judged
    by what lies within :attr:`halo` of it and nothing else.

    Attributes:
        cell_size: the cell's edge length, in CRS units.
        max_window: the width of the largest window, in CRS units. It has to exceed the narrowest side of the largest
            building.
        slope: the steepest terrain to keep, as rise over run.
        initial_distance: how far above the opened grid a point may be on level ground, in the units of z: the roughness
            of the ground.
        max_distance: the most the threshold grows to, in the units of z: less than the height of the lowest building.
            On terrain so steep that a cell alone rises more than this, take smaller cells.

    Examples:
        - A slope with a block on it:
            ```python
            >>> import numpy as np
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(30.0), np.arange(30.0)))
            >>> block = (abs(gx - 15) < 5) & (abs(gy - 15) < 5)
            >>> records = PointRecords(gx, gy, 0.2 * gx + 6.0 * block)
            >>> codes = PmfGroundClassifier(max_window=15).classify(records)
            >>> bool((codes[block] == 1).all()), bool((codes[~block] == 2).all())
            (True, True)

            ```
    """

    cell_size: float = 1.0
    max_window: float = 33.0
    slope: float = 0.3
    initial_distance: float = 0.3
    max_distance: float = 2.5

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when a length is not positive, or `slope` is negative.
        """
        for name in ("cell_size", "max_window", "initial_distance", "max_distance"):
            object.__setattr__(self, name, require_positive(name, getattr(self, name)))
        if np.isnan(self.slope) or self.slope < 0:
            raise ValueError(f"slope must be non-negative; got {self.slope!r}")

    @property
    def windows(self) -> tuple[int, ...]:
        """The window sides in cells: 3, 5, 9, 17 and so on, ending with the widest that `max_window` allows.

        A side is an odd number of cells, and there is always a first one of 3.

        Examples:
            - Up to 30 units with cells of 1:
                ```python
                >>> PmfGroundClassifier(max_window=30).windows
                (3, 5, 9, 17, 29)

                ```
        """
        widest = int(self.max_window / self.cell_size + 1e-9)
        widest = max(3, widest if widest % 2 else widest - 1)
        sides = [3]
        while sides[-1] < widest:
            sides.append(min(2 * sides[-1] - 1, widest))
        return tuple(sides)

    @property
    def halo(self) -> float:
        """How far a point's class can depend on others: the reach of every window in turn, and one cell."""
        return (sum(side - 1 for side in self.windows) + 1) * self.cell_size

    def classify(self, records: PointRecords) -> np.ndarray:
        """Return `2` for the points that stay close to the opened grid at every window, and `1` for the rest.

        Args:
            records: the points.

        Returns:
            `(N,)` uint8 array of ASPRS class codes.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        from scipy.ndimage import maximum_filter, minimum_filter

        if not len(records):
            return np.empty(0, dtype=np.uint8)
        records.require_finite()
        cell = np.floor(records.stack(("y", "x")) / self.cell_size).astype(np.int64)
        row, col = (cell - cell.min(axis=0)).T
        surface = np.full((row.max() + 1, col.max() + 1), np.inf)
        np.minimum.at(surface, (row, col), records.z)
        empty = np.isinf(surface)

        ground = np.ones(len(records), dtype=bool)
        # Sloping ground rises within a cell too, above the lowest point the grid holds for it: most from one corner
        # to the opposite one.
        threshold = self.initial_distance + self.slope * self.cell_size * np.sqrt(2)
        previous = self.windows[0]
        for side in self.windows:
            threshold = min(threshold + self.slope * (side - previous) * self.cell_size, self.max_distance)
            previous = side
            # Empty cells, and those beyond the grid, are infinite: they never win the minimum. A window around one must
            # not win the maximum either. If it could, the class of a point would depend on how far the grid happens to
            # reach, and a window beside the survey could hold nothing but a roof.
            eroded = minimum_filter(surface, size=side, mode="constant", cval=np.inf)
            eroded[empty] = -np.inf
            surface = maximum_filter(eroded, size=side, mode="constant", cval=-np.inf)
            surface[empty] = np.inf
            ground &= records.z - surface[row, col] <= threshold
        return self._codes(ground)


@dataclass(frozen=True)
class AxelssonGroundClassifier(GroundClassifier, kind="classify.ground.axelsson"):
    """Progressive densification of a triangulated surface (after Axelsson 2000).

    The lowest point of each large cell is taken for ground, and the surface through those is triangulated. Where the
    edge of the cloud cuts a cell off, all that is left of it can be a roof; a lowest point there that stands out above
    the others around it is not taken. Then the lowest points of cells half as large are compared with the surface, and
    those that fit join it: a point fits when it is close to the triangle over or under it and is seen from the
    triangle's corners at a low angle. A point level with a corner may fit by its mirror image about that corner, which
    is how the ground is followed to the edge of a cliff. The cells are halved again until they reach `resolution`, and
    at the end every point that fits the surface is ground.

    Two things to know about terrain that bends. On hills steeper than `max_angle` ground is lost at the crests; a
    larger angle, 20 for slopes of 30 degrees, brings part of it back. And a roof exactly as high as the top of a cliff
    beside it cannot be told from it.

    Going from large cells to small ones is what tells a low wall from the ground. From the far corners of a large
    triangle it is seen at a low angle as well, but then the lowest point nearby is one beside it. It is judged when the
    cells are as narrow as the wall, and by then so are the triangles.

    A point joins on the strength of points that joined before it, so its class can depend on points far away.

    Attributes:
        seed_size: the edge length of the first cells, in CRS units. It has to exceed the largest building, or a roof
            is taken for ground.
        resolution: the edge length to stop halving at, in CRS units: about the point spacing. Finer follows the
            terrain more closely and takes longer.
        max_distance: the farthest from the surface a point may be to join it, in CRS units.
        max_angle: the steepest angle to the corners of its triangle, in degrees.
        tolerance: a point no farther than this from the surface is ground at any angle, in CRS units: the roughness of
            the ground and the noise of the instrument.

    Examples:
        - A slope with a block on it:
            ```python
            >>> import numpy as np
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(30.0), np.arange(30.0)))
            >>> block = (abs(gx - 15) < 5) & (abs(gy - 15) < 5)
            >>> records = PointRecords(gx, gy, 0.2 * gx + 6.0 * block)
            >>> codes = AxelssonGroundClassifier(seed_size=15).classify(records)
            >>> bool((codes[block] == 1).all()), bool((codes[~block] == 2).all())
            (True, True)

            ```
    """

    seed_size: float = 20.0
    resolution: float = 1.0
    max_distance: float = 1.5
    max_angle: float = 10.0
    tolerance: float = 0.2

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: when a length is not positive, or `max_angle` is not between 0 and 90.
        """
        for name in ("seed_size", "resolution", "max_distance", "tolerance"):
            object.__setattr__(self, name, require_positive(name, getattr(self, name)))
        if not 0 < self.max_angle < 90:
            raise ValueError(f"max_angle must be between 0 and 90 degrees; got {self.max_angle!r}")

    def classify(self, records: PointRecords) -> np.ndarray:
        """Return `2` for the points that joined the surface, and `1` for the rest.

        Args:
            records: the points.

        Returns:
            `(N,)` uint8 array of ASPRS class codes.

        Raises:
            ValueError: when a point has a coordinate that is not finite.
        """
        if not len(records):
            return np.empty(0, dtype=np.uint8)
        records.require_finite()
        xyz = records.stack() - [records.x.min(), records.y.min(), 0.0]
        ground = self._seeds(records, xyz)
        frame = self._frame(xyz, ground)
        size = self.seed_size / 2
        while size >= self.resolution:
            joining = np.flatnonzero(self._lowest(records, size) & ~ground)
            ground[joining] = self._fits(np.vstack([frame, xyz[ground]]), xyz[joining])
            size /= 2
        rest = np.flatnonzero(~ground)
        ground[rest] = self._fits(np.vstack([frame, xyz[ground]]), xyz[rest])
        return self._codes(ground)

    def _seeds(self, records: PointRecords, xyz: np.ndarray) -> np.ndarray:
        """Return the mask of the first ground points: the lowest of each large cell, without those on an object.

        A cell at the edge of the cloud can be cut so small that a house fills it, and its lowest point is on the roof.
        Such a point is well above the plane through the first points around it, and well above most of them too. On a
        slope only the second is true, and beside a roof only the first. On a hill top both are, so only the cells that
        the edge cuts off are looked at.

        Args:
            records: the points.
            xyz: the same points as `(N, 3)`, counted from the lower left corner of the cloud.

        Returns:
            `(N,)` boolean array.
        """
        from pointclouds.index import SpatialIndex

        seeds = self._lowest(records, self.seed_size)
        first = np.flatnonzero(seeds)
        if len(first) > 3:
            _, around = SpatialIndex(xyz[first, :2]).neighbours(min(8, len(first) - 1))
            height, heights = xyz[first, 2], xyz[first, 2][around]
            apart = xyz[first[around], :2] - xyz[first, None, :2]
            # The plane is written as z = c + a * dx + b * dy from the point in question, so c is its height there.
            plane = np.linalg.pinv(np.dstack([np.ones(around.shape), apart])) @ heights[:, :, None]
            above_plane = height - plane[:, 0, 0] > self.max_distance
            above_most = np.median(height[:, None] - heights, axis=1) > self.max_distance
            seeds[first[above_plane & above_most & self._cut_off(xyz, records)[first]]] = False
        return seeds

    def _cut_off(self, xyz: np.ndarray, records: PointRecords) -> np.ndarray:
        """Find the points in a first cell that the cloud covers only in part.

        Args:
            xyz: the points as `(N, 3)`, counted from the lower left corner of the cloud.
            records: the same points; the cells are counted from the origin of their coordinates.

        Returns:
            `(N,)` boolean array: `True` where the points of the cell span less than 95 percent of its area.
        """
        col, row = (np.floor(axis / self.seed_size).astype(np.int64) for axis in (records.x, records.y))
        cell = (row - np.min(row)) * (np.ptp(col) + 1) + col - np.min(col)
        covered = np.ones(int(np.max(cell)) + 1)
        for axis in (xyz[:, 0], xyz[:, 1]):
            low, high = np.full(len(covered), np.inf), np.full(len(covered), -np.inf)
            np.minimum.at(low, cell, axis)
            np.maximum.at(high, cell, axis)
            covered *= high - low
        return covered[cell] < 0.95 * self.seed_size**2

    @staticmethod
    def _lowest(records: PointRecords, size: float) -> np.ndarray:
        """Return the mask of the lowest point in each cell of a grid counted from the origin of the coordinates.

        Of equally low points it is the first by position, so that the order of the points plays no part.
        """
        x, y, z = records.x, records.y, records.z
        col, row = np.floor(x / size), np.floor(y / size)
        order = np.lexsort((y, x, z, row, col))
        first = np.append(True, (np.diff(row[order]) != 0) | (np.diff(col[order]) != 0))
        lowest = np.zeros(len(records), dtype=bool)
        lowest[order[first]] = True
        return lowest

    def _frame(self, xyz: np.ndarray, seeds: np.ndarray) -> np.ndarray:
        """Return points around the cloud, so that every point has a triangle under it.

        The lowest points do not reach the edge of the cloud. The surface is carried on outwards from them along the
        plane that fits them best, moved up or down to meet the nearest one.

        Args:
            xyz: `(N, 3)` points, counted from the lower left corner of the cloud.
            seeds: the mask of the first ground points.

        Returns:
            `(8, 3)` array: the corners and the middles of the sides of a box one cell wider than the cloud.
        """
        from pointclouds.index import SpatialIndex

        known = xyz[seeds]
        width, height = xyz[:, :2].max(axis=0)
        margin = self.seed_size
        xs, ys = (-margin, width / 2, width + margin), (-margin, height / 2, height + margin)
        around = np.array([(x, y) for x in xs for y in ys if (x, y) != (xs[1], ys[1])])
        flat = np.column_stack([known[:, :2], np.ones(len(known))])
        plane, *_ = np.linalg.lstsq(flat, known[:, 2], rcond=None)
        _, nearest = SpatialIndex(known[:, :2]).nearest(around)
        z = np.column_stack([around, np.ones(8)]) @ plane + (known[:, 2] - flat @ plane)[nearest]
        return np.column_stack([around, z])

    def _fits(self, ground: np.ndarray, others: np.ndarray) -> np.ndarray:
        """Decide which points fit the surface through the ground.

        A point that does not fit is given a second chance when it is level with a corner of its triangle. Beside a
        cliff the triangles run from its foot to its top, and the ground between their corners and the edge is far
        above or below them, but as high as the corner it belongs to. Such a point is mirrored about that corner, which
        from the edge of a cliff lands on the ground behind it.

        A point that is not level gets no such chance. Where the ground bends, the mirror image of a roof can land on
        ground that is not its own.

        Args:
            ground: `(M, 3)` points of the surface.
            others: `(K, 3)` points to judge.

        Returns:
            `(K,)` boolean array.
        """
        from scipy.spatial import Delaunay

        surface = Delaunay(ground[:, :2])
        fits, level = self._compare(surface, ground, others)
        doubtful = np.flatnonzero(~fits & (np.abs(others[:, 2] - level[:, 2]) <= self.tolerance))
        fits[doubtful], _ = self._compare(surface, ground, 2 * level[doubtful] - others[doubtful])
        return fits

    def _compare(self, surface: Delaunay, ground: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compare points with the triangle over or under each.

        Args:
            surface: the triangles joining the ground.
            ground: `(M, 3)` points of the surface.
            others: `(K, 3)` points to judge.

        Returns:
            `(fits, level)`: whether each point fits, `(K,)`, and the corner of its triangle nearest to its own level,
            `(K, 3)`: the highest for a point above the triangle, the lowest for one below. A point beside the surface
            does not fit.
        """
        triangle = surface.find_simplex(others[:, :2])
        corners = ground[surface.simplices[triangle]]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) * np.sign(normal[:, 2:])
        height = ((others - corners[:, 0]) * normal).sum(axis=1)
        distance = np.abs(height)
        reach = np.linalg.norm(others[:, None, :] - corners, axis=2).min(axis=1)
        angle = np.degrees(np.arcsin(np.clip(distance / np.maximum(reach, 1e-12), 0.0, 1.0)))
        fits = (distance <= self.tolerance) | ((distance <= self.max_distance) & (angle <= self.max_angle))
        z = corners[:, :, 2]
        level = np.where(height > 0, z.argmax(axis=1), z.argmin(axis=1))
        return fits & (triangle >= 0), corners[np.arange(len(others)), level]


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
        method: `"zhang"`, `"pmf"` or `"axelsson"`, or a classifier built with settings of its own, for which the
            arguments below are ignored. Only those can change the settings the arguments below do not cover.
        cell_size: the edge length, in CRS units, of the lowest-point grid. Smaller cells capture finer ground detail.
            Zhang and PMF.
        window_cells: the side, in cells, of the window. Zhang only.
        slope_threshold: how far, in the units of z, a point may be above the opened grid and still be ground.
            Zhang only.

    Returns:
        An `(N,)` uint8 array of ASPRS class codes parallel to the cloud's points: `2` (ground) or `1` (non-ground).

    Raises:
        ValueError: when the method is not known or a setting is out of range.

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
